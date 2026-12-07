"""Experiment 05, pictures and videos for showing the result.

Writes into results/05_camera_dropout/:
    outage.mp4            an orbiting viewpoint during a 1 s loss of cameras 0 and 1: reference, hole, copy of the
                          last frame, diffusion concealment, diffusion with generated pixels tinted, and diffusion
                          after the free-space check (generated Gaussians in observed-empty space deleted)
    diffusion_steps.png   the sampling rounds of the concealer for one frame: the four camera views (two received,
    diffusion_steps.mp4   two being regenerated, still-masked tokens grey) and a held-out view after each round
    turntable.mp4         a full turn around one frame: reference, 4 cameras, 2 cameras, 2 cameras + diffusion
    splats/*.ply          the same frame as 3D Gaussian splats, for a splat viewer
    curves.png            PSNR and uncovered share against time since the outage began (needs results.json)

Usage: python experiments/05_camera_dropout/visualise.py [--seq BlueSpin --start 40]
"""
import argparse
import json
import os
import sys

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from lossysplat import pipeline  # noqa: E402
from lossysplat.cameras import RigConfig, capture_rig, eval_rig, orbit_camera  # noqa: E402
from lossysplat.concealer import fill, to_digits, to_tokens  # noqa: E402
from lossysplat.data import Sequence, store_dir  # noqa: E402
from lossysplat.export import gaussians_to_ply  # noqa: E402
from lossysplat.protocol import load_test_tokens  # noqa: E402
from lossysplat.receiver import PATCH, Receiver  # noqa: E402
from lossysplat.streaming import _flat, _unflat, blank_tokens, receive  # noqa: E402
from lossysplat.zbuffer import composite, render_points  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "02_token_codec"))
from extract_tokens import load_tokenizer  # noqa: E402
from run import OUTAGE, RUNS, carve, load_concealer, methods, outage_mask  # noqa: E402

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
TINT = torch.tensor([1.0, 0.0, 1.0])  # magenta marks generated content
LOST = (0, 1)


def to_u8(img):
    return (img.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)


def label(img_u8, text, size=14, band=22):
    """Image with a white band and a caption on top."""
    h, w = img_u8.shape[:2]
    canvas = Image.new("RGB", (w, h + band), "white")
    canvas.paste(Image.fromarray(img_u8), (0, band))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(FONT, size)
    tw = draw.textlength(text, font=font)
    draw.text(((w - tw) / 2, 3), text, fill="black", font=font)
    return np.asarray(canvas)


def banner(row_u8, text, size=16, band=28):
    h, w = row_u8.shape[:2]
    canvas = Image.new("RGB", (w, h + band), "white")
    canvas.paste(Image.fromarray(row_u8), (0, band))
    ImageDraw.Draw(canvas).text((8, 5), text, fill="black", font=ImageFont.truetype(FONT, size))
    return np.asarray(canvas)


def even(img):
    h, w = img.shape[:2]
    return img[: h - h % 2, : w - w % 2]


def write_video(path, frames, fps):
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=1) as wr:
        for f in frames:
            wr.append_data(even(f))


def render_cam(g, cam, extra=None):
    out = pipeline.render_gaussians(g.means, g.covs, g.colors, g.opacities, cam, extra=extra)
    return out[0].clamp(0, 1), out[1], (out[3][..., 0] if extra is not None else None)


def tinted(img, prov):
    t = TINT.to(img.device)
    return img * (1 - 0.6 * prov[..., None]) + 0.6 * prov[..., None] * t


def reference(xyz, rgb, cam):
    c, _, a = render_points(xyz, rgb, cam)
    return composite(c, a)


def generated_mask(g, views):
    m = torch.zeros(len(g), 1, device=g.means.device)
    for v in views:
        m[g.view == v] = 1.0
    return m


def big_cam(center, cfg, az, el=8.0, scale=2):
    c = (center[0], cfg.center_y, center[1])
    return orbit_camera(c, cfg.radius, az, el, cfg.half_extent, cfg.height * scale, cfg.width * scale)


@torch.no_grad()
def outage_video(args, rx, seq, tokens, meths, blank, cfg, center, out):
    start, pad = args.start, 8
    stream = tokens[:start + OUTAGE + pad]
    n_views, h, w = stream.shape[1], stream.shape[3], stream.shape[4]
    lost = outage_mask(stream.shape[0], n_views, h, w, start, LOST, stream.device)
    shown = {m: receive(stream, lost, blank=blank, **meths[m])[:2] for m in ("hole", "copy", "concealer")}
    frames = []
    first = start - pad
    for f in range(first, stream.shape[0]):
        az = 20.0 + 160.0 * (f - first) / (stream.shape[0] - 1 - first)
        cam = big_cam(center, cfg, az).to(stream.device)
        xyz, rgb = seq.frame(f, stream.device)
        tiles = [label(to_u8(reference(xyz, rgb, cam)), "reference (full scan)")]
        during = start <= f < start + OUTAGE
        for m, title in (("hole", "leave the hole"), ("copy", "copy last frame"), ("concealer", "diffusion fill")):
            s, d = shown[m]
            g = rx.gaussians(rx.decode(s[f]), d[f])
            gen = generated_mask(g, LOST if (during and m != "hole") else [])
            img, _, prov = render_cam(g, cam, gen)
            tiles.append(label(to_u8(img), title))
            if m == "concealer":
                tiles.append(label(to_u8(tinted(img, prov)), "diffusion, generated = magenta"))
                if during:
                    g = carve(g, rx.decode(s[f]), list(LOST), rx.capture_cams, cfg)
                    gen = generated_mask(g, LOST)
                img, _, prov = render_cam(g, cam, gen)
                tiles.append(label(to_u8(tinted(img, prov)), "+ free-space check"))
        row = np.concatenate(tiles, axis=1)
        if during:
            text = (f"Cameras 0 and 1 lost: frame {f - start + 1}/{OUTAGE} of the outage "
                    f"({(f - start + 1) * 40} ms)")
        else:
            text = "All four cameras received" + (" (after the outage)" if f >= start + OUTAGE else "")
        frames.append(banner(row, f"{seq.name}, frame {f}.  {text}"))
    write_video(os.path.join(out, "outage.mp4"), frames, fps=6)
    imageio.imwrite(os.path.join(out, "outage_frame.png"), frames[pad + 12])


@torch.no_grad()
def diffusion_steps(args, rx, tokens, model, meths, blank, cfg, center, out, steps=8):
    """Trace the sampling rounds of the concealer at one frame of the outage."""
    f = args.start + 3
    stream = tokens[:f + 1]
    n_views, h, w = stream.shape[1], stream.shape[3], stream.shape[4]
    lost = outage_mask(stream.shape[0], n_views, h, w, args.start, LOST, stream.device)
    shown, _, _, _ = receive(stream[:f], lost[:f], blank=blank, **meths["concealer"])
    prev = shown[f - 1]
    miss = lost[f]
    cur = torch.where(miss[:, None], blank[None].expand(n_views, -1, -1, -1), stream[f])
    digits = to_digits(_flat(cur), model.levels)
    mask = miss.reshape(1, -1)
    prev_digits, prev_mask = to_digits(_flat(prev), model.levels), torch.zeros_like(mask)
    trace = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        fill(model, digits, mask, prev_digits, prev_mask, steps=steps, trace=trace)
    cam = big_cam(center, cfg, 45.0, 10.0, scale=1).to(stream.device)
    rows = []
    states = [(digits, mask, None)] + trace
    for k, (dg, remaining, pred) in enumerate(states):
        show = dg if pred is None else torch.where(remaining[..., None], pred, dg)  # best guess everywhere
        tok = _unflat(to_tokens(show, model.levels), cur.shape)
        rem = remaining.reshape(miss.shape)
        views = rx.decode(tok)
        dark = torch.nn.functional.interpolate(rem[:, None].float(), scale_factor=PATCH, mode="nearest")[:, 0]
        tiles = []
        for v in range(n_views):
            img = views[v, :3].permute(1, 2, 0).clamp(0, 1)
            if pred is None and v in LOST:
                img = torch.full_like(img, 0.35)  # nothing received yet
            else:
                img = torch.where(dark[v][..., None] > 0, torch.full_like(img, 0.6), img)  # still masked
            name = f"camera {v}" + (" (lost)" if v in LOST else " (received)")
            tiles.append(label(to_u8(img), name, size=12))
        # Held-out view from what is fixed so far: still-masked token blocks carry no pixels.
        fixed_tok = _unflat(to_tokens(dg, model.levels), cur.shape)
        g = rx.gaussians(rx.decode(fixed_tok), rem)
        gen = generated_mask(g, LOST)
        img, _, prov = render_cam(g, cam, gen)
        tiles.append(label(to_u8(tinted(img, prov)), "new view", size=12))
        done = 100 * (1 - float(rem[list(LOST)].float().mean()))
        title = ("start: cameras 0 and 1 missing (grey = token not yet filled)" if k == 0 else
                 f"round {k}/{steps}: {done:.0f} % of lost tokens filled   (new view: magenta = generated)")
        rows.append(banner(np.concatenate(tiles, axis=1), title, size=15))
    imageio.imwrite(os.path.join(out, "diffusion_steps.png"),
                    np.concatenate([rows[i] for i in (0, 2, 4, 5, 6, 7, 8)], axis=0))
    write_video(os.path.join(out, "diffusion_steps.mp4"), [r for r in rows for _ in range(4)] + [rows[-1]] * 8,
                fps=4)


@torch.no_grad()
def turntable_and_splats(args, rx, seq, tokens, meths, blank, cfg, center, out):
    f = args.start + 3
    stream = tokens[:f + 1]
    n_views, h, w = stream.shape[1], stream.shape[3], stream.shape[4]
    lost = outage_mask(stream.shape[0], n_views, h, w, args.start, LOST, stream.device)
    full = rx.gaussians(rx.decode(stream[f]))
    s, d = receive(stream, lost, blank=blank, **meths["hole"])[:2]
    hole = rx.gaussians(rx.decode(s[f]), d[f])
    s, d = receive(stream, lost, blank=blank, **meths["concealer"])[:2]
    conc = rx.gaussians(rx.decode(s[f]), d[f])
    gen = generated_mask(conc, LOST)
    xyz, rgb = seq.frame(f, stream.device)

    splats = os.path.join(out, "splats")
    os.makedirs(splats, exist_ok=True)
    c3 = (center[0], cfg.center_y, center[1])
    gaussians_to_ply(os.path.join(splats, "four_cameras.ply"), full, c3)
    gaussians_to_ply(os.path.join(splats, "two_cameras_hole.ply"), hole, c3)
    gaussians_to_ply(os.path.join(splats, "two_cameras_diffusion.ply"), conc, c3)
    tint = conc.colors * (1 - 0.6 * gen) + 0.6 * gen * TINT.to(gen.device)
    gaussians_to_ply(os.path.join(splats, "two_cameras_diffusion_generated_magenta.ply"), conc, c3, colors=tint)

    frames = []
    for i in range(72):
        cam = big_cam(center, cfg, 5.0 * i, 10.0).to(stream.device)
        tiles = [label(to_u8(reference(xyz, rgb, cam)), "reference (full scan)"),
                 label(to_u8(render_cam(full, cam)[0]), "4 cameras received"),
                 label(to_u8(render_cam(hole, cam)[0]), "2 cameras: hole")]
        img, _, prov = render_cam(conc, cam, gen)
        tiles.append(label(to_u8(tinted(img, prov)), "2 cameras + diffusion (magenta)"))
        frames.append(banner(np.concatenate(tiles, axis=1),
                             f"{seq.name}, frame {f}: cameras 0 and 1 lost for {(f - args.start + 1) * 40} ms"))
    write_video(os.path.join(out, "turntable.mp4"), frames, fps=12)


def curves(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path = os.path.join(out, "results.json")
    if not os.path.exists(path):
        print("no results.json yet, skipping curves")
        return
    res = json.load(open(path))["results"]
    names = {"hole": "leave the hole", "copy": "copy last frame", "concealer": "diffusion fill",
             "concealer_no_prev": "diffusion, no previous frame",
             "concealer_carved": "diffusion + free-space check"}
    styles = {"hole": "k:", "copy": "k--", "concealer": "k-", "concealer_no_prev": "k-.",
              "concealer_carved": "0.55"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True)
    for col, pair in enumerate(("adjacent", "opposite")):
        for m, st in styles.items():
            by = res[pair][m]["by_frame"]
            t = np.array(sorted(int(k) for k in by)) * 40
            kw = {"color": st, "lw": 2.5} if st[0].isdigit() else {"fmt": st}
            fmt = (kw.pop("fmt"),) if "fmt" in kw else ()
            axes[0, col].plot(t, [by[str(k // 40)]["psnr"] for k in t], *fmt, label=names[m], **kw)
            axes[1, col].plot(t, [100 * by[str(k // 40)]["uncovered"] for k in t], *fmt, label=names[m], **kw)
        axes[0, col].set_title(f"{pair} pair of cameras lost")
        axes[1, col].set_xlabel("time since the outage began (ms)")
    axes[0, 0].set_ylabel("PSNR at held-out views (dB)")
    axes[1, 0].set_ylabel("person left uncovered (%)")
    axes[0, 1].legend(frameon=False, fontsize=8)
    for a in axes.flat:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "curves.png"), dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=os.path.join(RUNS, "02_token_codec", "tokenizer", "tokenizer.pt"))
    ap.add_argument("--tokens", default=os.path.join(RUNS, "02_token_codec", "tokens"))
    ap.add_argument("--concealer", default=os.path.join(RUNS, "04_diffusion_concealment", "full", "concealer.pt"))
    ap.add_argument("--seq", default="BlueSpin")
    ap.add_argument("--start", type=int, default=40)
    ap.add_argument("--parts", nargs="*", default=["outage", "steps", "turntable", "curves"])
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "results", "05_camera_dropout"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda"
    cfg = RigConfig()
    if "curves" in args.parts:
        curves(args.out)
    parts = [p for p in args.parts if p != "curves"]
    if not parts:
        return
    tokenizer = load_tokenizer(args.tokenizer, device)
    model, _, _ = load_concealer(args.concealer, device)
    meths = methods(model, 8)
    blank = blank_tokens(tokenizer, cfg, device)
    seq = Sequence(args.seq)
    center = seq.center_xz()
    rx = Receiver(tokenizer, cfg, [c.to(device) for c in capture_rig(center, cfg, 4)],
                  [c.to(device) for c in eval_rig(center, cfg)])
    tokens = load_test_tokens(args.tokens, args.seq, args.start + OUTAGE + 8, device)
    if "outage" in parts:
        outage_video(args, rx, seq, tokens, meths, blank, cfg, center, args.out)
    if "steps" in parts:
        diffusion_steps(args, rx, tokens, model, meths, blank, cfg, center, args.out)
    if "turntable" in parts:
        turntable_and_splats(args, rx, seq, tokens, meths, blank, cfg, center, args.out)


if __name__ == "__main__":
    main()
