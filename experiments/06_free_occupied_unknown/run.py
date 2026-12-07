"""Experiment 06: which space do the cameras actually observe? Free, occupied and unknown cells.

The rig's depth maps are turned into a voxel grid in which every cell is free (a camera ray crossed it and hit
nothing), occupied (a measured surface lies in it) or unknown (no camera says anything about it); see
lossysplat/occupancy.py. This is the three-state occupancy used for driving scenes, at the scale of a person.

Parts:
    rig        for 2, 3, 4, 6 and 8 cameras: how much of the true surface is observed as occupied, how much of the
               true empty space is observed as free, how much is unknown, and how often a cell is labelled
               wrongly (true surface called free, true empty space called occupied)
    generated  during the camera outages of experiment 05, where does the content made up by the receiver lie?
               Each generated Gaussian (from a lost camera, copied or concealed) is checked against what the two
               received cameras observed: in space they saw as free (it contradicts a measurement), on a surface
               they measured, or in space they could not see (unknown)
    figures    a horizontal slice of the grid at chest height for 2, 4 and 8 cameras, seen from above, and the
               occupied / unknown cells as splat files

Usage: python experiments/06_free_occupied_unknown/run.py --part rig generated figures
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from lossysplat import pipeline  # noqa: E402
from lossysplat.cameras import RigConfig, capture_rig, eval_rig  # noqa: E402
from lossysplat.data import Sequence, store_dir  # noqa: E402
from lossysplat.data_split import TEST  # noqa: E402
from lossysplat.export import write_ply  # noqa: E402
from lossysplat.occupancy import (FREE, OCCUPIED, UNKNOWN, classify, dilate, make_grid,  # noqa: E402
                                  solid_cells, surface_cells)
from lossysplat.protocol import load_test_tokens  # noqa: E402
from lossysplat.receiver import Receiver  # noqa: E402
from lossysplat.streaming import blank_tokens, receive  # noqa: E402
from lossysplat.views import unpack  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "02_token_codec"))
from extract_tokens import load_tokenizer  # noqa: E402

_spec = importlib.util.spec_from_file_location("exp05", os.path.join(HERE, "..", "05_camera_dropout", "run.py"))
exp05 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp05)

RUNS = os.path.join(store_dir(), "runs")
CELL = 8.0          # voxels of the dataset per grid cell (about 3 cm on a person 1.8 m tall)
CAM_COUNTS = (2, 3, 4, 6, 8)


def sequence_grid(seq, cell, device):
    lo, hi = seq.bounds()
    lo, hi = lo - 2 * cell, hi + 2 * cell
    centres, shape = make_grid(lo, hi, cell, device)
    return lo, centres, shape


def truth(xyz, lo, cell, shape):
    """True surface cells, true empty cells (away from the body by more than one cell) and the solid body."""
    surf = surface_cells(xyz, lo, cell, shape)
    solid = solid_cells(surf)
    empty = ~dilate(solid, 1)
    return surf, empty, solid


@torch.no_grad()
def part_rig(args, device, log):
    cfg = RigConfig()
    rows = {n: [] for n in CAM_COUNTS}
    for name in args.seqs:
        seq = Sequence(name)
        lo, centres, shape = sequence_grid(seq, CELL, device)
        center = seq.center_xz()
        rigs = {n: [c.to(device) for c in capture_rig(center, cfg, n)] for n in CAM_COUNTS}
        for f in range(0, len(seq), args.frame_step):
            xyz, rgb = seq.frame(f, device)
            surf, empty, _ = truth(xyz, lo, CELL, shape)
            for n, cams in rigs.items():
                _, depths, alphas = pipeline.capture(xyz, rgb, cams)
                lab = classify(centres, cams, depths, alphas, margin=CELL).reshape(shape)
                s, e = lab[surf], lab[empty]
                rows[n].append({
                    "surface_occupied": float((s == OCCUPIED).float().mean()),
                    "surface_unknown": float((s == UNKNOWN).float().mean()),
                    "surface_free_wrong": float((s == FREE).float().mean()),
                    "empty_free": float((e == FREE).float().mean()),
                    "empty_unknown": float((e == UNKNOWN).float().mean()),
                    "empty_occupied_wrong": float((e == OCCUPIED).float().mean()),
                    "unknown_cells": int((lab == UNKNOWN).sum()),
                })
        log(f"rig {name} done")
    out = {n: {k: float(np.mean([r[k] for r in rr])) for k in rr[0]} for n, rr in rows.items()}
    for n, s in out.items():
        log(f"{n} cameras: surface seen {100 * s['surface_occupied']:.1f} %, surface unknown "
            f"{100 * s['surface_unknown']:.1f} %, empty seen free {100 * s['empty_free']:.1f} %, empty unknown "
            f"{100 * s['empty_unknown']:.1f} %, wrong {100 * s['surface_free_wrong']:.2f} / "
            f"{100 * s['empty_occupied_wrong']:.2f} %")
    return {"cell_voxels": CELL, "frame_step": args.frame_step, "cameras": out}


@torch.no_grad()
def part_generated(args, device, log):
    """Classify the Gaussians that come from lost cameras against the two received cameras' observations."""
    cfg = RigConfig()
    tokenizer = load_tokenizer(args.tokenizer, device)
    model, _, trained_step = exp05.load_concealer(args.concealer, device)
    blank = blank_tokens(tokenizer, cfg, device)
    meths = {m: k for m, k in exp05.methods(model, 8).items() if m != "hole"}
    acc = {p: {m: {t: [] for t in exp05.REPORT_AT} for m in meths} for p in exp05.PAIRS}
    n_frames = max(args.starts) + exp05.OUTAGE
    for name in args.seqs:
        seq = Sequence(name)
        lo, _, shape = sequence_grid(seq, CELL, device)
        center = seq.center_xz()
        cams = [c.to(device) for c in capture_rig(center, cfg, 4)]
        rx = Receiver(tokenizer, cfg, cams, [c.to(device) for c in eval_rig(center, cfg)])
        tokens = load_test_tokens(args.tokens, name, n_frames, device)
        _, n_views, _, h, w = tokens.shape
        for pname, lost_cams in exp05.PAIRS.items():
            kept = [k for k in range(n_views) if k not in lost_cams]
            for start in args.starts:
                stream = tokens[:start + exp05.OUTAGE]
                lost = exp05.outage_mask(stream.shape[0], n_views, h, w, start, lost_cams, device)
                for mname, kwargs in meths.items():
                    shown, dropped, _, _ = receive(stream, lost, blank=blank, **kwargs)
                    for t in exp05.REPORT_AT:
                        f = start + t - 1
                        views = rx.decode(shown[f])
                        g = rx.gaussians(views, dropped[f])
                        _, depth, alpha = unpack(views, cfg)  # what the receiver has: decoded views
                        sel = torch.zeros(len(g), dtype=torch.bool, device=device)
                        for v in lost_cams:
                            sel |= g.view == v
                        pts, wts = g.means[sel], g.opacities[sel]
                        lab = classify(pts, [cams[k] for k in kept], depth[kept], alpha[kept], margin=CELL)
                        xyz, _ = seq.frame(f, device)
                        near_truth = dilate(surface_cells(xyz, lo, CELL, shape), 1)
                        idx = torch.floor((pts - torch.as_tensor(lo, device=device)) / CELL).long()
                        idx = torch.minimum(idx.clamp(min=0), torch.tensor(shape, device=device) - 1)
                        on_truth = near_truth[idx[:, 0], idx[:, 1], idx[:, 2]]
                        wsum = wts.sum().clamp(min=1e-6)
                        acc[pname][mname][t].append({
                            "in_free_space": float(wts[lab == FREE].sum() / wsum),
                            "on_measured_surface": float(wts[lab == OCCUPIED].sum() / wsum),
                            "in_unknown_space": float(wts[lab == UNKNOWN].sum() / wsum),
                            "within_one_cell_of_true_surface": float(wts[on_truth].sum() / wsum),
                        })
        log(f"generated {name} done")
    out = {p: {m: {f"frame_{t}": {k: float(np.mean([r[k] for r in rr])) for k in rr[0]}
                   for t, rr in per_t.items()} for m, per_t in per_m.items()} for p, per_m in acc.items()}
    for p, per_m in out.items():
        for m, per_t in per_m.items():
            s = per_t[f"frame_{exp05.REPORT_AT[-1]}"]
            log(f"{p} {m} at {exp05.REPORT_AT[-1]} frames: free {100 * s['in_free_space']:.1f} %, measured "
                f"surface {100 * s['on_measured_surface']:.1f} %, unknown {100 * s['in_unknown_space']:.1f} %, "
                f"near true surface {100 * s['within_one_cell_of_true_surface']:.1f} %")
    return {"cell_voxels": CELL, "starts": args.starts, "concealer_trained_step": trained_step, "pairs": out}


@torch.no_grad()
def part_figures(args, device, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    cfg = RigConfig()
    seq = Sequence(args.figure_seq)
    lo, centres, shape = sequence_grid(seq, CELL, device)
    center = seq.center_xz()
    xyz, rgb = seq.frame(args.figure_frame, device)
    surf, _, solid = truth(xyz, lo, CELL, shape)
    cmap = ListedColormap(["#ffffff", "#202020", "#b0b0b0"])  # free, occupied, unknown
    j = int((cfg.center_y + 60.0 - float(lo[1])) / CELL)        # grid row at chest height (y is up)
    counts = (2, 4, 8)
    fig, axes = plt.subplots(1, len(counts) + 1, figsize=(4 * (len(counts) + 1), 4.4))
    gt = torch.full(solid.shape, FREE, dtype=torch.long, device=device)
    gt[solid] = OCCUPIED
    labels = {}
    for ax, n in zip(axes, counts):
        cams = [c.to(device) for c in capture_rig(center, cfg, n)]
        _, depths, alphas = pipeline.capture(xyz, rgb, cams)
        lab = classify(centres, cams, depths, alphas, margin=CELL).reshape(shape)
        labels[n] = lab
        m = lab[:, j, :].cpu().numpy()
        ax.imshow(m.T, cmap=cmap, vmin=0, vmax=2, origin="lower", interpolation="nearest")
        span = np.array([shape[0], shape[2]]) * CELL
        for c in cams:
            p = c.position.cpu().numpy()
            d = np.array([p[0] - center[0], p[2] - center[1]])
            d = d / np.linalg.norm(d)
            e = (np.array([center[0], center[1]]) - np.array([lo[0], lo[2]])) / CELL + d * 0.47 * span / CELL
            ax.plot(e[0], e[1], marker="^", color="black", markersize=9)
            ax.annotate("", xy=e - d * 4, xytext=e, arrowprops=dict(arrowstyle="->", color="black"))
        ax.set_title(f"{n} cameras")
        ax.set_xticks([])
        ax.set_yticks([])
    gt_slice = torch.full(solid.shape, FREE, dtype=torch.long, device=device)
    gt_slice[solid] = UNKNOWN   # inside the body: no camera can ever observe it
    gt_slice[surf] = OCCUPIED
    axes[-1].imshow(gt_slice[:, j, :].cpu().numpy().T, cmap=cmap, vmin=0, vmax=2, origin="lower",
                    interpolation="nearest")
    axes[-1].set_title("full scan: surface black, inside grey")
    axes[-1].set_xticks([])
    axes[-1].set_yticks([])
    fig.suptitle(f"Slice at chest height, seen from above: white = observed free, black = observed occupied, "
                 f"grey = unknown ({seq.name}, frame {args.figure_frame}; triangles = cameras)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "chest_slice.png"), dpi=150)
    plt.close(fig)

    # Splat files: occupied cells opaque and coloured by the scan, unknown cells as a faint grey haze.
    splats = os.path.join(out_dir, "splats")
    os.makedirs(splats, exist_ok=True)
    c3 = torch.tensor([center[0], cfg.center_y, center[1]], device=device)
    idx = torch.floor((xyz - torch.as_tensor(lo, device=device)) / CELL).long()
    flat = (idx[:, 0] * shape[1] + idx[:, 1]) * shape[2] + idx[:, 2]
    colour = torch.zeros(centres.shape[0], 3, device=device).index_add_(0, flat, rgb)
    count = torch.zeros(centres.shape[0], device=device).index_add_(0, flat, torch.ones_like(flat, dtype=torch.float))
    colour = torch.where(count[:, None] > 0, colour / count.clamp(min=1)[:, None], torch.full_like(colour, 0.3))
    for n in (2, 4):
        lab = labels[n].reshape(-1)
        occ, unk = lab == OCCUPIED, lab == UNKNOWN
        pts = torch.cat([centres[occ], centres[unk]])
        col = torch.cat([colour[occ], torch.full((int(unk.sum()), 3), 0.6, device=device)])
        op = torch.cat([torch.full((int(occ.sum()),), 0.95, device=device),
                        torch.full((int(unk.sum()),), 0.06, device=device)])
        sc = torch.full((len(pts), 3), CELL * 0.45, device=device)
        q = torch.zeros(len(pts), 4, device=device)
        q[:, 0] = 1
        write_ply(os.path.join(splats, f"occupancy_{n}_cameras.ply"), (pts - c3) / 256.0, sc / 256.0, q, col, op)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="*", default=["rig", "generated", "figures"])
    ap.add_argument("--tokenizer", default=os.path.join(RUNS, "02_token_codec", "tokenizer", "tokenizer.pt"))
    ap.add_argument("--tokens", default=os.path.join(RUNS, "02_token_codec", "tokens"))
    ap.add_argument("--concealer", default=os.path.join(RUNS, "04_diffusion_concealment", "full", "concealer.pt"))
    ap.add_argument("--seqs", nargs="*", default=TEST)
    ap.add_argument("--frame-step", type=int, default=25)
    ap.add_argument("--starts", type=int, nargs="*", default=[20, 50, 80])
    ap.add_argument("--figure-seq", default="BlueSpin")
    ap.add_argument("--figure-frame", type=int, default=43)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "results", "06_free_occupied_unknown"))
    args = ap.parse_args()
    os.environ.setdefault("TORCH_HOME", os.path.join(store_dir(), "cache", "torch"))
    os.makedirs(args.out, exist_ok=True)
    device = "cuda"
    t0 = time.time()

    def log(m):
        print(f"{time.time() - t0:6.0f} s  {m}", flush=True)

    if "rig" in args.part:
        with open(os.path.join(args.out, "rig.json"), "w") as fh:
            json.dump({"sequences": args.seqs, **part_rig(args, device, log)}, fh, indent=1)
    if "generated" in args.part:
        with open(os.path.join(args.out, "generated.json"), "w") as fh:
            json.dump({"sequences": args.seqs, **part_generated(args, device, log)}, fh, indent=1)
    if "figures" in args.part:
        part_figures(args, device, args.out)
        log("figures done")


if __name__ == "__main__":
    main()
