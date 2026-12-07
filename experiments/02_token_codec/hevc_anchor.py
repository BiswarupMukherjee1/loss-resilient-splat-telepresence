"""Experiment 02, anchor: the same four RGB-D views coded with HEVC (x265), in the style of video-based
point-cloud coding.

    colour     the four views tiled 2 x 2 into one 8-bit 4:2:0 frame
    depth      the four depth maps tiled into one 10-bit grey frame; background pixels are filled from their
               neighbours so that silhouettes cost few bits
    occupancy  the alpha > 0.5 mask, sent losslessly (bits counted as zlib of the bit-packed mask)

Two coding structures: all-intra (every frame independent, like the token codec) and x265's default
(inter prediction). A grid of colour and depth quantisers traces a rate-quality curve. The token codec and the
uncompressed views are scored on the same frames.

Usage: python experiments/02_token_codec/hevc_anchor.py [--frames 100] [--score-every 5]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import zlib

import imageio_ffmpeg
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from lossysplat import pipeline  # noqa: E402
from lossysplat.cameras import RigConfig, capture_rig, eval_rig  # noqa: E402
from lossysplat.data import Sequence, store_dir  # noqa: E402
from lossysplat.data_split import TEST  # noqa: E402
from lossysplat.metrics import Lpips  # noqa: E402
from lossysplat.receiver import Receiver  # noqa: E402
from lossysplat.views import pack  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_tokens import load_tokenizer  # noqa: E402

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
COLOUR_QP = (22, 27, 32, 37)
DEPTH_QP = (12, 20, 28)
STRUCTURES = {"all-intra": "keyint=1", "inter": "keyint=250"}
DEPTH_LO, DEPTH_HI = 64, 1023


def tile(x):
    """(4, ..., H, W) -> (..., 2H, 2W) with views [0 1; 2 3]."""
    top, bottom = torch.cat([x[0], x[1]], -1), torch.cat([x[2], x[3]], -1)
    return torch.cat([top, bottom], -2)


def untile(x, h, w):
    return torch.stack([x[..., :h, :w], x[..., :h, w:], x[..., h:, :w], x[..., h:, w:]])


def fill_background(depth, valid, iterations=16):
    """Replace background depth by the average of valid neighbours, grown outwards."""
    d, v = depth[None, None].clone(), valid[None, None].float()
    for _ in range(iterations):
        s = F.avg_pool2d(d * v, 3, 1, 1)
        c = F.avg_pool2d(v, 3, 1, 1)
        grow = (v == 0) & (c > 0)
        d = torch.where(grow, s / c.clamp(min=1e-6), d)
        v = torch.maximum(v, grow.float())
    mean = (depth[valid].mean() if valid.any() else torch.zeros((), device=depth.device))
    return torch.where(v[0, 0] > 0, d[0, 0], mean)


def code(raw, pix_fmt, size, qp, structure, workdir):
    """Encode raw frames with x265 at a fixed QP and decode them back. Returns (decoded bytes, bits)."""
    path = os.path.join(workdir, "stream.mp4")
    params = f"qp={qp}:{STRUCTURES[structure]}:log-level=error"
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", pix_fmt,
                    "-s", f"{size[1]}x{size[0]}", "-r", "25", "-i", "-", "-c:v", "libx265", "-x265-params",
                    params, "-pix_fmt", pix_fmt, "-y", path], input=raw, check=True)
    bits = os.path.getsize(path) * 8
    out = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-i", path, "-f", "rawvideo",
                          "-pix_fmt", pix_fmt, "-"], capture_output=True, check=True).stdout
    return out, bits


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    runs = os.path.join(store_dir(), "runs", "02_token_codec")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=os.path.join(runs, "tokenizer", "tokenizer.pt"))
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--score-every", type=int, default=5)
    ap.add_argument("--seqs", nargs="*", default=TEST)
    ap.add_argument("--out", default=os.path.join(here, "..", "..", "results", "02_token_codec"))
    args = ap.parse_args()
    os.environ.setdefault("TORCH_HOME", os.path.join(store_dir(), "cache", "torch"))
    device = "cuda"
    cfg = RigConfig()
    h, w = cfg.height, cfg.width
    tok = load_tokenizer(args.tokenizer, device)
    lpips = Lpips(device)
    scored = list(range(0, args.frames, args.score_every))
    rows = {}
    with tempfile.TemporaryDirectory(dir=os.path.join(store_dir(), "runs")) as workdir:
        for name in args.seqs:
            seq = Sequence(name)
            center = seq.center_xz()
            cams = [c.to(device) for c in capture_rig(center, cfg, 4)]
            rx = Receiver(tok, cfg, cams, [c.to(device) for c in eval_rig(center, cfg)], lpips)
            colour, depth, occ, refs = [], [], [], {}
            for f in range(args.frames):
                xyz, rgb = seq.frame(f, device)
                views = pack(*pipeline.capture(xyz, rgb, cams), cfg)
                valid = views[:, 3] > 0.5
                colour.append((tile(views[:, :3]).permute(1, 2, 0) * 255).round().byte().cpu().numpy())
                d = tile(torch.stack([fill_background(views[k, 4], valid[k]) for k in range(4)]))
                q = (DEPTH_LO + (d.clamp(-1, 1) + 1) / 2 * (DEPTH_HI - DEPTH_LO)).round()
                depth.append(q.cpu().numpy().astype("<u2"))
                occ.append(tile(valid).cpu().numpy())
                if f in scored:
                    ref = rx.reference(xyz, rgb)
                    refs[f] = ref
                    rows.setdefault("uncompressed", []).append(
                        rx.score(rx.render(rx.gaussians(views)), *ref))
                    tokens = tok.encode(views)
                    rows.setdefault("token codec", []).append(rx.score(rx.frame_images(tokens), *ref))
            occ_bits = sum(len(zlib.compress(np.packbits(o).tobytes(), 9)) * 8 for o in occ) / args.frames
            colour_raw, depth_raw = np.stack(colour).tobytes(), np.stack(depth).tobytes()
            for structure in STRUCTURES:
                colour_dec = {}
                for cqp in COLOUR_QP:
                    out, bits = code(colour_raw, "rgb24", (2 * h, 2 * w), cqp, structure, workdir)
                    colour_dec[cqp] = (np.frombuffer(out, np.uint8).reshape(args.frames, 2 * h, 2 * w, 3),
                                       bits / args.frames)
                for dqp in DEPTH_QP:
                    out, bits = code(depth_raw, "gray10le", (2 * h, 2 * w), dqp, structure, workdir)
                    depth_dec = np.frombuffer(out, "<u2").reshape(args.frames, 2 * h, 2 * w)
                    depth_bits = bits / args.frames
                    for cqp, (col, col_bits) in colour_dec.items():
                        key = f"HEVC {structure}, colour QP {cqp}, depth QP {dqp}"
                        for f in scored:
                            c = untile(torch.from_numpy(col[f].copy()).to(device).permute(2, 0, 1).float() / 255,
                                       h, w)
                            d = untile(torch.from_numpy(depth_dec[f].astype(np.float32)).to(device), h, w)
                            a = untile(torch.from_numpy(occ[f]).to(device).float(), h, w)
                            rel = (d - DEPTH_LO) / (DEPTH_HI - DEPTH_LO) * 2 - 1
                            views = torch.cat([c, a[:, None], (rel * a)[:, None]], 1)
                            rows.setdefault(key, []).append(
                                rx.score(rx.render(rx.gaussians(views)), *refs[f]))
                        rows.setdefault(key + " bits", []).append(
                            {"colour": col_bits, "depth": depth_bits, "occupancy": occ_bits})
            print(f"{name} done", flush=True)

    result = {"frames": args.frames, "score_every": args.score_every, "sequences": args.seqs, "points": {}}
    for key, vals in rows.items():
        if key.endswith(" bits"):
            continue
        entry = pipeline.mean_scores(vals)
        if key + " bits" in rows:
            b = pipeline.mean_scores(rows[key + " bits"])
            entry["kbit_per_frame"] = {k: v / 1e3 for k, v in b.items()}
            entry["kbit_per_frame"]["total"] = sum(b.values()) / 1e3
        result["points"][key] = entry
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "hevc_anchor.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    for key, e in result["points"].items():
        kb = e.get("kbit_per_frame", {}).get("total", float("nan"))
        print(f"{key:48s} {kb:8.1f} kbit/frame  psnr {e['psnr']:.2f}  lpips {e['lpips']:.4f}")


if __name__ == "__main__":
    main()
