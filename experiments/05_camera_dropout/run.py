"""Experiment 05: two of the four cameras stop sending for one second.

A camera can drop out of a call: a USB reset, a stalled encoder, a lost Wi-Fi link. Here two cameras of the
four-camera rig deliver nothing for 25 frames (1 s at 25 frames per second). Two layouts of the lost pair:
    adjacent   cameras 0 and 1 (90 degrees apart): one side of the person loses both of its views
    opposite   cameras 0 and 2 (front and back): the two remaining cameras see the sides only. This is not the
               two-camera rig of experiment 01, which keeps front and back and leaves more of the body uncovered
Receivers, all fed the same token stream:
    hole                the lost cameras contribute nothing; the remaining two cover what they can
    copy                the lost cameras' last received views are shown again (frozen)
    concealer           the masked diffusion model regenerates the lost views from the two received views
                        and its own previous frame
    concealer_no_prev   the same model with no previous frame: the views must come from the two received
                        cameras alone (a camera that was never seen)
    *_carved            copy or concealer, then every generated Gaussian that lies in space the two received
                        cameras observed as empty (lossysplat/occupancy.py, experiment 06) is deleted before
                        rendering: made-up content may fill unknown space but must not contradict a measurement

The receivers are causal, so the first d frames of a 25-frame outage are exactly a d-frame outage: results
are reported against the time since the outage began (1 frame = 40 ms, 5 frames = 200 ms, 25 frames = 1 s).
Scores at the six held-out viewpoints: PSNR (full and person region), LPIPS, share of the person left
uncovered, and share of the rendered person that comes from generated (not received) views.

Usage: python experiments/05_camera_dropout/run.py [--starts 20 50 80]
"""
import argparse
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
from lossysplat.metrics import Lpips, foreground_region, psnr  # noqa: E402
from lossysplat.occupancy import FREE, classify  # noqa: E402
from lossysplat.protocol import load_test_tokens  # noqa: E402
from lossysplat.receiver import Receiver  # noqa: E402
from lossysplat.streaming import blank_tokens, receive  # noqa: E402
from lossysplat.views import unpack  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "02_token_codec"))
from extract_tokens import load_tokenizer  # noqa: E402

RUNS = os.path.join(store_dir(), "runs")
PAIRS = {"adjacent": (0, 1), "opposite": (0, 2)}
OUTAGE = 25
REPORT_AT = (1, 5, 25)
CARVED = {"copy_carved": "copy", "concealer_carved": "concealer"}
CARVE_MARGIN = 8.0  # dataset voxels, the cell size of experiment 06


def load_concealer(path, device="cuda"):
    """The trained concealer of experiment 04 and its training arguments."""
    from lossysplat.concealer import Concealer
    ckpt = torch.load(path, map_location=device)
    a = ckpt["args"]
    model = Concealer(dim=a["dim"], depth=a["depth"], heads=a["heads"], view_local=a["single_view"]).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), a, ckpt.get("step")


def methods(model, steps):
    return {
        "hole": {"method": "hole"},
        "copy": {"method": "copy"},
        "concealer": {"method": "concealer", "model": model, "steps": steps},
        "concealer_no_prev": {"method": "concealer", "model": model, "steps": steps, "use_previous": False},
    }


def outage_mask(n_frames, n_views, h, w, start, cams, device):
    lost = torch.zeros(n_frames, n_views, h, w, dtype=torch.bool, device=device)
    lost[start:start + OUTAGE, list(cams)] = True
    return lost


def carve(g, views, generated_views, cams, cfg):
    """Delete the Gaussians of `generated_views` that lie in space the other (received) views observed as free."""
    kept = [k for k in range(len(cams)) if k not in generated_views]
    gen = torch.zeros(len(g), dtype=torch.bool, device=g.means.device)
    for v in generated_views:
        gen |= g.view == v
    _, depth, alpha = unpack(views, cfg)
    lab = classify(g.means[gen], [cams[k] for k in kept], depth[kept], alpha[kept], margin=CARVE_MARGIN)
    drop = torch.zeros_like(gen)
    drop[gen] = lab == FREE
    return g.select(~drop)


@torch.no_grad()
def render_scored(rx, shown, dropped, generated_views, ref, ref_alpha, lpips=None, carved=False):
    """Render one shown frame at the evaluation views and score it, with coverage and provenance.

    `generated_views`: indices of capture views whose content was not received this frame (copied or
    concealed). Their Gaussians carry 1 in an extra channel, so the composited channel is the share of each
    rendered pixel that comes from generated content.
    `carved`: apply `carve` to the generated views first.
    Returns the score dict and the images (V, H, W, 3), alphas (V, H, W), provenance (V, H, W).
    """
    views = rx.decode(shown)
    g = rx.gaussians(views, dropped)
    if carved and generated_views:
        g = carve(g, views, generated_views, rx.capture_cams, rx.cfg)
    gen = torch.zeros(len(g), 1, device=g.means.device)
    for v in generated_views:
        gen[g.view == v] = 1.0
    imgs, alphas, provs, rows = [], [], [], []
    for cam, r, ra in zip(rx.eval_cams, ref, ref_alpha):
        img, alpha, _, prov = pipeline.render_gaussians(g.means, g.covs, g.colors, g.opacities, cam, extra=gen)
        img = img.clamp(0, 1)
        person = ra > 0.5
        n_person = person.sum().clamp(min=1)
        row = {
            "psnr": psnr(img, r),
            "psnr_fg": psnr(img, r, foreground_region(ra, ra)),
            "uncovered": float(((alpha < 0.5) & person).sum() / n_person),
            "generated": float((prov[..., 0] * person).sum() / n_person),
        }
        if lpips is not None:
            row["lpips"] = lpips(img, r)
        rows.append(row)
        imgs.append(img)
        alphas.append(alpha)
        provs.append(prov[..., 0])
    return pipeline.mean_scores(rows), torch.stack(imgs), torch.stack(alphas), torch.stack(provs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=os.path.join(RUNS, "02_token_codec", "tokenizer", "tokenizer.pt"))
    ap.add_argument("--tokens", default=os.path.join(RUNS, "02_token_codec", "tokens"))
    ap.add_argument("--concealer", default=os.path.join(RUNS, "04_diffusion_concealment", "full", "concealer.pt"))
    ap.add_argument("--steps", type=int, default=8, help="sampling rounds of the concealer")
    ap.add_argument("--starts", type=int, nargs="*", default=[20, 50, 80], help="first frame of each outage")
    ap.add_argument("--seqs", nargs="*", default=TEST)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "results", "05_camera_dropout"))
    args = ap.parse_args()
    os.environ.setdefault("TORCH_HOME", os.path.join(store_dir(), "cache", "torch"))
    device = "cuda"
    t0 = time.time()
    cfg = RigConfig()
    tokenizer = load_tokenizer(args.tokenizer, device)
    model, _, trained_step = load_concealer(args.concealer, device)
    lpips = Lpips(device)
    blank = blank_tokens(tokenizer, cfg, device)
    meths = methods(model, args.steps)

    # rows[pair][method]: per-frame dicts, "t" = frames since the outage began (1-based)
    rows = {p: {m: [] for m in list(meths) + list(CARVED)} for p in PAIRS}
    n_frames = max(args.starts) + OUTAGE
    for name in args.seqs:
        seq = Sequence(name)
        center = seq.center_xz()
        rx = Receiver(tokenizer, cfg, [c.to(device) for c in capture_rig(center, cfg, 4)],
                      [c.to(device) for c in eval_rig(center, cfg)], lpips)
        tokens = load_test_tokens(args.tokens, name, n_frames, device)
        _, n_views, _, h, w = tokens.shape
        refs = {f: rx.reference(*seq.frame(f, device))
                for start in args.starts for f in range(start, start + OUTAGE)}
        for pname, cams in PAIRS.items():
            for start in args.starts:
                stream = tokens[:start + OUTAGE]
                lost = outage_mask(stream.shape[0], n_views, h, w, start, cams, device)
                for mname, kwargs in meths.items():
                    shown, dropped, _, secs = receive(stream, lost, blank=blank, **kwargs)
                    generated = [] if mname == "hole" else list(cams)
                    variants = [(mname, False)] + [(c, True) for c, base in CARVED.items() if base == mname]
                    for vname, carved in variants:
                        for f in range(start, start + OUTAGE):
                            row, *_ = render_scored(rx, shown[f], dropped[f], generated, *refs[f], lpips, carved)
                            row.update(seq=name, start=start, t=f - start + 1, ms=1e3 * float(secs[f]))
                            rows[pname][vname].append(row)
            print(f"{time.time() - t0:6.0f} s  {name} {pname} done", flush=True)

    keys = ("psnr", "psnr_fg", "lpips", "uncovered", "generated", "ms")
    summary = {}
    for pname, per_method in rows.items():
        for mname, rr in per_method.items():
            curve = {t: {k: float(np.mean([r[k] for r in rr if r["t"] == t])) for k in keys}
                     for t in range(1, OUTAGE + 1)}
            within = {}
            for d in REPORT_AT:
                sel = [r for r in rr if r["t"] <= d]
                s = {k: float(np.mean([r[k] for r in sel])) for k in keys}
                s["psnr_std_over_sequences"] = float(np.std(
                    [np.mean([r["psnr"] for r in sel if r["seq"] == q]) for q in args.seqs]))
                within[f"first_{d}_frames"] = s
            summary.setdefault(pname, {})[mname] = {"by_outage_length": within, "by_frame": curve}

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump({"sequences": args.seqs, "starts": args.starts, "outage_frames": OUTAGE, "pairs": PAIRS,
                   "concealer": {"checkpoint": os.path.relpath(args.concealer, store_dir()),
                                 "trained_step": trained_step, "sampling_steps": args.steps},
                   "results": summary}, fh, indent=1)
    for pname in PAIRS:
        print(f"== {pname} pair lost (mean over the first d frames of the outage)")
        for mname in rows[pname]:
            cells = []
            for d in REPORT_AT:
                s = summary[pname][mname]["by_outage_length"][f"first_{d}_frames"]
                cells.append(f"d={d:2d}: {s['psnr']:.2f} dB, uncovered {100 * s['uncovered']:.1f} %")
            print(f"  {mname:18s} " + " | ".join(cells))


if __name__ == "__main__":
    main()
