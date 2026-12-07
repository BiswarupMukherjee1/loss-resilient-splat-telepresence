"""Experiment 02, evaluation: what the token codec costs in quality, and how many bits it needs.

On the test sequences (every 5th frame) three chains are compared at the six held-out viewpoints:
    uncompressed  the captured views are lifted directly (the 4-camera reference of experiment 01)
    codec         the views are encoded to tokens and decoded before lifting
Also reported: view-level errors of the codec (colour PSNR, alpha and depth error), raw and entropy-coded bit
counts, and encoder and decoder time per frame.

Usage: python experiments/02_token_codec/evaluate.py
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from lossysplat import pipeline  # noqa: E402
from lossysplat.cameras import RigConfig, capture_rig, eval_rig  # noqa: E402
from lossysplat.data import Sequence, store_dir  # noqa: E402
from lossysplat.data_split import TEST, TRAIN  # noqa: E402
from lossysplat.metrics import Lpips  # noqa: E402
from lossysplat.receiver import Receiver  # noqa: E402
from lossysplat.views import pack  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_tokens import load_tokenizer  # noqa: E402


def entropy_bits(tokens):
    """Empirical (unigram) entropy in bits of a flat integer array."""
    _, counts = np.unique(tokens, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    runs = os.path.join(store_dir(), "runs", "02_token_codec")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=os.path.join(runs, "tokenizer", "tokenizer.pt"))
    ap.add_argument("--tokens", default=os.path.join(runs, "tokens"))
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(here, "..", "..", "results", "02_token_codec"))
    args = ap.parse_args()
    os.environ.setdefault("TORCH_HOME", os.path.join(store_dir(), "cache", "torch"))
    device = "cuda"
    cfg = RigConfig()
    model = load_tokenizer(args.tokenizer, device)
    lpips = Lpips(device)

    per_seq, view_err, enc_t, dec_t = {}, [], [], []
    for name in TEST:
        seq = Sequence(name)
        center = seq.center_xz()
        cams = [c.to(device) for c in capture_rig(center, cfg, 4)]
        rx = Receiver(model, cfg, cams, [c.to(device) for c in eval_rig(center, cfg)], lpips)
        rows = {"uncompressed": [], "codec": []}
        for f in range(0, len(seq), args.step):
            xyz, rgb = seq.frame(f, device)
            captured = pipeline.capture(xyz, rgb, cams)
            ref, ref_alpha = rx.reference(xyz, rgb)
            rows["uncompressed"].append(rx.score(rx.render(pipeline.reconstruct(*captured, cams)), ref, ref_alpha))
            views = pack(*captured, cfg)
            tokens, te = timed(lambda: model.encode(views))
            decoded, td = timed(lambda: rx.decode(tokens))
            enc_t.append(te)
            dec_t.append(td)
            rows["codec"].append(rx.score(rx.render(rx.gaussians(decoded)), ref, ref_alpha))
            solid = (views[:, 3] > 0.5) & (decoded[:, 3] > 0.5)
            mse = ((decoded[:, :3].clamp(0, 1) - views[:, :3]) ** 2).mean()
            view_err.append({"rgb_psnr": float(-10 * torch.log10(mse)),
                             "alpha_mae": float((decoded[:, 3] - views[:, 3]).abs().mean()),
                             "depth_mae_voxels": float((decoded[:, 4] - views[:, 4]).abs()[solid].mean()
                                                       * cfg.depth_range)})
        per_seq[name] = {k: pipeline.mean_scores(v) for k, v in rows.items()}
        print(name, json.dumps(per_seq[name]), flush=True)

    train_tokens = np.concatenate([np.load(os.path.join(args.tokens, f"{n}.npz"))["tokens"] for n in TRAIN])
    positions_per_frame = int(np.prod(train_tokens.shape[2:])) // 2
    raw_bits_token = math.log2(model.codebook_size)
    ent = [entropy_bits(train_tokens[:, :, :, j].ravel()) for j in range(2)]
    raw_frame = 2 * positions_per_frame * raw_bits_token
    ent_frame = positions_per_frame * sum(ent)
    summary = {
        "frames_step": args.step, "sequences": TEST,
        "uncompressed": pipeline.mean_scores([v["uncompressed"] for v in per_seq.values()]),
        "codec": pipeline.mean_scores([v["codec"] for v in per_seq.values()]),
        "views": pipeline.mean_scores(view_err),
        "bits": {"tokens_per_frame": 2 * positions_per_frame, "raw_bits_per_token": raw_bits_token,
                 "entropy_bits_per_token": {"appearance": ent[0], "geometry": ent[1]},
                 "raw_kbit_per_frame": raw_frame / 1e3, "raw_mbit_per_s_at_25fps": raw_frame * 25 / 1e6,
                 "entropy_kbit_per_frame": ent_frame / 1e3,
                 "entropy_mbit_per_s_at_25fps": ent_frame * 25 / 1e6},
        "time_ms_per_frame": {"encode_4_views": 1e3 * float(np.median(enc_t)),
                              "decode_4_views": 1e3 * float(np.median(dec_t))},
        "per_sequence": per_seq,
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "codec.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps({k: summary[k] for k in ("uncompressed", "codec", "views", "bits", "time_ms_per_frame")},
                     indent=1))


if __name__ == "__main__":
    main()
