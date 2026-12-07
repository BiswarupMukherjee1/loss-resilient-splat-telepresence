"""Experiment 04, evaluation of the masked discrete diffusion concealer.

Parts (each writes its own file in results/04_diffusion_concealment):
    sampler      steps x order x temperature, on the validation sequence; picks the default sampler
    main         default sampler on every loss setting of experiment 03, same loss patterns and seeds
    ablation     models trained without the previous frame / with single-view attention, on a subset of settings
    calibration  is the model's confidence a usable signal of where it is wrong?
    latency      concealment time per frame against sampling steps

Usage: python experiments/04_diffusion_concealment/run.py --part main
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from lossysplat import protocol  # noqa: E402
from lossysplat.cameras import RigConfig  # noqa: E402
from lossysplat.channel import lost_positions, packet_map  # noqa: E402
from lossysplat.concealer import Concealer  # noqa: E402
from lossysplat.data import store_dir  # noqa: E402
from lossysplat.data_split import TEST, VAL  # noqa: E402
from lossysplat.metrics import Lpips  # noqa: E402
from lossysplat.streaming import blank_tokens, receive  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "02_token_codec"))
from extract_tokens import load_tokenizer  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(store_dir(), "runs")
ABLATION_SETTINGS = [("iid", 0.10, 1), ("iid", 0.30, 1), ("burst", 0.10, 4), ("burst", 0.10, 16)]
SAMPLER_SETTINGS = [("iid", 0.10, 1), ("burst", 0.10, 4)]
DEFAULT_SAMPLER = os.path.join(HERE, "..", "..", "results", "04_diffusion_concealment", "sampler.json")


def load_concealer(path, device="cuda"):
    ckpt = torch.load(path, map_location=device)
    a = ckpt["args"]
    model = Concealer(dim=a["dim"], depth=a["depth"], heads=a["heads"], view_local=a["single_view"]).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), a


def default_sampler():
    with open(DEFAULT_SAMPLER) as fh:
        return json.load(fh)["chosen"]


def method(model, sampler, use_previous=True):
    return {"method": "concealer", "model": model, "use_previous": use_previous, **sampler}


def part_sampler(args, tok, cfg, lpips, log):
    model, _ = load_concealer(args.full)
    grid = [{"steps": s, "order": o, "temperature": t}
            for s in (1, 2, 4, 8, 16) for o, t in (("confidence", 0.0), ("random", 0.0), ("random", 1.0))]
    methods = {f"steps {g['steps']}, {g['order']}, T={g['temperature']:g}": method(model, g) for g in grid}
    res = protocol.run(methods, VAL, args.tokens, tok, cfg, lpips, args.frames, [0], SAMPLER_SETTINGS, log=log)
    score = {m: float(np.mean([res[s][m]["mean"]["psnr_affected"] for s in res])) for m in methods}
    best = max(score, key=score.get)
    chosen = grid[list(methods).index(best)]
    return {"sequences": VAL, "mean_psnr_affected": score, "chosen": chosen, "chosen_name": best,
            "results": res}


def part_main(args, tok, cfg, lpips, log):
    model, _ = load_concealer(args.full)
    methods = {"concealer": method(model, default_sampler())}
    return {"sampler": default_sampler(),
            "results": protocol.run(methods, TEST, args.tokens, tok, cfg, lpips, args.frames, args.seeds, log=log)}


def part_ablation(args, tok, cfg, lpips, log):
    full, _ = load_concealer(args.full)
    no_prev, _ = load_concealer(args.no_previous)
    single, _ = load_concealer(args.single_view)
    s = default_sampler()
    methods = {"concealer": method(full, s),
               "full model, previous frame withheld": method(full, s, use_previous=False),
               "trained without previous frame": method(no_prev, s, use_previous=False),
               "single-view attention": method(single, s)}
    return {"sampler": s, "results": protocol.run(methods, TEST, args.tokens, tok, cfg, lpips, args.frames,
                                                  args.seeds, ABLATION_SETTINGS, log=log)}


@torch.no_grad()
def part_calibration(args, tok, cfg, lpips, log):
    """Per concealed position: confidence (log-probability of the chosen token) against the error of the
    decoded block (mean absolute colour error on white, plus depth error in voxels where both are solid)."""
    model, _ = load_concealer(args.full)
    s = default_sampler()
    blank = blank_tokens(tok, cfg, "cuda")
    conf_all, err_all, depth_all = [], [], []
    for name in TEST:
        tokens = protocol.load_test_tokens(args.tokens, name, args.frames, "cuda")
        _, n_views, _, h, w = tokens.shape
        for layout in ("block", "interleaved"):
            pmap = packet_map(n_views, h, w, layout).to("cuda")
            for kind, rate, burst in ABLATION_SETTINGS:
                lost = lost_positions(protocol.lost_packets(kind, rate, burst, 0, name, tokens.shape[0]).cuda(),
                                      pmap)
                shown, _, conf, _ = receive(tokens, lost, "concealer", blank, model=model, **s)
                for f in torch.nonzero(lost.flatten(1).any(1))[:, 0].tolist():
                    a, b = tok.decode(shown[f]), tok.decode(tokens[f])
                    col = F.avg_pool2d((a[:, :3] - b[:, :3]).abs().mean(1, keepdim=True), 8)[:, 0]
                    solid = ((a[:, 3] > 0.5) & (b[:, 3] > 0.5)).float()[:, None]
                    dep = (F.avg_pool2d((a[:, 4:5] - b[:, 4:5]).abs() * solid, 8)
                           / F.avg_pool2d(solid, 8).clamp(min=1e-6))[:, 0] * cfg.depth_range
                    m = lost[f]
                    conf_all.append(conf[f][m].cpu())
                    err_all.append(col[m].cpu())
                    depth_all.append(dep[m].cpu())
        log(f"{name} calibration done")
    conf, err, dep = torch.cat(conf_all), torch.cat(err_all), torch.cat(depth_all)
    bad = err > err.median()
    order = (-conf).argsort()
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(len(order))
    n_pos, n_neg = int(bad.sum()), int((~bad).sum())
    # ranks: 0 = most confident, so a larger rank means lower confidence; AUROC = P(a worse-half position has
    # lower confidence than a better-half one)
    auroc = float((ranks[bad].double().sum() - n_pos * (n_pos - 1) / 2) / (n_pos * n_neg))

    def spearman(x, y):
        rx, ry = x.argsort().argsort().float(), y.argsort().argsort().float()
        return float(torch.corrcoef(torch.stack([rx, ry]))[0, 1])

    bins = torch.quantile(conf, torch.linspace(0, 1, 11))
    idx = torch.bucketize(conf, bins[1:-1])
    deciles = [{"confidence_from": float(bins[i]), "confidence_to": float(bins[i + 1]),
                "colour_error": float(err[idx == i].mean()), "depth_error_voxels": float(dep[idx == i].mean())}
               for i in range(10)]
    return {"sampler": s, "positions": len(conf), "auroc_low_confidence_flags_worse_half": auroc,
            "spearman_confidence_vs_colour_error": spearman(conf, err),
            "spearman_confidence_vs_depth_error": spearman(conf, dep), "deciles": deciles}


@torch.no_grad()
def part_latency(args, tok, cfg, lpips, log):
    """Median concealment time per frame (batch of one frame) for each number of steps and loss level."""
    model, _ = load_concealer(args.full)
    blank = blank_tokens(tok, cfg, "cuda")
    tokens = protocol.load_test_tokens(args.tokens, TEST[0], args.frames, "cuda")
    _, n_views, _, h, w = tokens.shape
    pmap = packet_map(n_views, h, w, "block").cuda()
    out = {}
    for rate in (0.1, 0.3):
        lost = lost_positions(protocol.lost_packets("iid", rate, 1, 0, TEST[0], tokens.shape[0]).cuda(), pmap)
        for steps in (1, 2, 4, 8, 16):
            receive(tokens[:5], lost[:5], "concealer", blank, model=model, steps=steps)
            _, _, _, secs = receive(tokens, lost, "concealer", blank, model=model, steps=steps)
            hit = secs[secs > 0]
            out[f"iid {rate:.0%}, {steps} steps"] = {"median_ms": 1e3 * float(hit.median()),
                                                    "p90_ms": 1e3 * float(hit.quantile(0.9))}
    rx_t = []
    from lossysplat.cameras import capture_rig, eval_rig
    from lossysplat.data import Sequence
    from lossysplat.receiver import Receiver
    seq = Sequence(TEST[0])
    rx = Receiver(tok, cfg, [c.to("cuda") for c in capture_rig(seq.center_xz(), cfg, 4)],
                  [c.to("cuda") for c in eval_rig(seq.center_xz(), cfg)][:1])
    for f in range(20):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rx.frame_images(tokens[f])
        torch.cuda.synchronize()
        rx_t.append(time.perf_counter() - t0)
    out["decode, lift and render one view, ms"] = 1e3 * float(np.median(rx_t[5:]))
    out["gpu"] = torch.cuda.get_device_name(0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["sampler", "main", "ablation", "calibration", "latency"])
    ap.add_argument("--tokenizer", default=os.path.join(RUNS, "02_token_codec", "tokenizer", "tokenizer.pt"))
    ap.add_argument("--tokens", default=os.path.join(RUNS, "02_token_codec", "tokens"))
    ap.add_argument("--full", default=os.path.join(RUNS, "04_diffusion_concealment", "full", "concealer.pt"))
    ap.add_argument("--no-previous",
                    default=os.path.join(RUNS, "04_diffusion_concealment", "no_previous", "concealer.pt"))
    ap.add_argument("--single-view",
                    default=os.path.join(RUNS, "04_diffusion_concealment", "single_view", "concealer.pt"))
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "results", "04_diffusion_concealment"))
    args = ap.parse_args()
    os.environ.setdefault("TORCH_HOME", os.path.join(store_dir(), "cache", "torch"))
    t0 = time.time()

    def log(m):
        print(f"{time.time() - t0:6.0f} s  {m}", flush=True)

    tok = load_tokenizer(args.tokenizer, "cuda")
    part = {"sampler": part_sampler, "main": part_main, "ablation": part_ablation,
            "calibration": part_calibration, "latency": part_latency}[args.part]
    result = part(args, tok, RigConfig(), Lpips("cuda"), log)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"{args.part}.json"), "w") as fh:
        json.dump({"frames": args.frames, "seeds": args.seeds, **result}, fh, indent=1)
    log("written")


if __name__ == "__main__":
    main()
