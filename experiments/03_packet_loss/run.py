"""Experiment 03: quality at novel viewpoints under packet loss, with the simple receivers used today.

Receivers: 'hole' (lost blocks dropped; the other cameras cover what they can) and 'copy' (lost tokens
replaced by the last received ones). Loss settings, packet layouts and seeds are those of lossysplat.protocol;
experiment 04 runs the concealer on exactly the same loss patterns.

Usage: python experiments/03_packet_loss/run.py [--frames 100] [--seeds 0 1 2]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from lossysplat import protocol  # noqa: E402
from lossysplat.cameras import RigConfig  # noqa: E402
from lossysplat.data import store_dir  # noqa: E402
from lossysplat.data_split import TEST  # noqa: E402
from lossysplat.metrics import Lpips  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "02_token_codec"))
from extract_tokens import load_tokenizer  # noqa: E402

METHODS = {"hole": {"method": "hole"}, "copy": {"method": "copy"}}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    runs = os.path.join(store_dir(), "runs", "02_token_codec")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=os.path.join(runs, "tokenizer", "tokenizer.pt"))
    ap.add_argument("--tokens", default=os.path.join(runs, "tokens"))
    ap.add_argument("--frames", type=int, default=100, help="first frames of each test sequence")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--seqs", nargs="*", default=TEST)
    ap.add_argument("--out", default=os.path.join(here, "..", "..", "results", "03_packet_loss"))
    args = ap.parse_args()
    os.environ.setdefault("TORCH_HOME", os.path.join(store_dir(), "cache", "torch"))
    t0 = time.time()
    tokenizer = load_tokenizer(args.tokenizer, "cuda")
    results = protocol.run(METHODS, args.seqs, args.tokens, tokenizer, RigConfig(), Lpips("cuda"), args.frames,
                           args.seeds, log=lambda m: print(f"{time.time() - t0:6.0f} s  {m}", flush=True))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump({"frames": args.frames, "seeds": args.seeds, "sequences": args.seqs, "results": results}, fh,
                  indent=1)
    for sname, per_method in results.items():
        line = "  ".join(f"{m} {v['mean']['psnr']:.2f}/{v['mean']['psnr_affected']:.2f}"
                         for m, v in per_method.items() if "psnr_affected" in v["mean"])
        print(f"{sname:32s} {line}")


if __name__ == "__main__":
    main()
