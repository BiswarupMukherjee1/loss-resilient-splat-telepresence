"""Experiment 02: encode every sequence into tokens with the trained tokeniser.

Training sequences are filmed by several rigs with random ring rotations (more data for the concealer);
validation and test sequences by the standard rig (rotation 0), as in experiment 01.
Output, one file per sequence: tokens uint16 (frames, rigs, views, 2, 32, 24) and the rig rotations.

Usage: python experiments/02_token_codec/extract_tokens.py [--train-rigs 8]
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from lossysplat import pipeline  # noqa: E402
from lossysplat.cameras import RigConfig, capture_rig  # noqa: E402
from lossysplat.data import Sequence, store_dir  # noqa: E402
from lossysplat.data_split import ALL, TRAIN  # noqa: E402
from lossysplat.tokenizer import ViewTokenizer  # noqa: E402
from lossysplat.views import pack  # noqa: E402


def load_tokenizer(path, device):
    model = ViewTokenizer().to(device).eval()
    model.load_state_dict(torch.load(path, map_location=device)["model"])
    return model


def main():
    runs = os.path.join(store_dir(), "runs", "02_token_codec")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=os.path.join(runs, "tokenizer", "tokenizer.pt"))
    ap.add_argument("--out", default=os.path.join(runs, "tokens"))
    ap.add_argument("--train-rigs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seqs", nargs="*", default=ALL)
    ap.add_argument("--frames", type=int, default=None, help="encode only the first frames (for quick checks)")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = RigConfig()
    model = load_tokenizer(args.tokenizer, device)
    gen = torch.Generator().manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    for name in args.seqs:
        seq = Sequence(name)
        if name in TRAIN:
            n = args.train_rigs
            offsets = ((torch.arange(n) + torch.rand(n, generator=gen)) * (90.0 / n)).tolist()
        else:
            offsets = [0.0]
        rigs = [[c.to(device) for c in capture_rig(seq.center_xz(), cfg, 4, o)] for o in offsets]
        frames = []
        for f in range(min(len(seq), args.frames or len(seq))):
            xyz, rgb = seq.frame(f, device)
            per_rig = []
            for rig in rigs:
                views = pack(*pipeline.capture(xyz, rgb, rig), cfg)
                per_rig.append(model.encode(views))
            frames.append(torch.stack(per_rig).cpu().numpy().astype(np.uint16))
        np.savez_compressed(os.path.join(args.out, f"{name}.npz"), tokens=np.stack(frames),
                            rig_offsets=np.asarray(offsets, dtype=np.float32))
        print(f"{name}: {len(frames)} frames x {len(offsets)} rigs", flush=True)


if __name__ == "__main__":
    main()
