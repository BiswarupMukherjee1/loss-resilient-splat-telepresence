"""Reconstruct one frame with one capture setting changed, and compare it with the full scan.

The chain is the one of experiment 01 (virtual cameras -> pixel-aligned Gaussians -> held-out views), for a
single frame, so the effect of a setting can be seen in a few seconds. The figure shows three of the six
held-out viewpoints: the reference render of the full point cloud, the splat reconstruction, and the pixels of
the person the reconstruction leaves uncovered. The printed scores are means over all six held-out viewpoints.

Examples:
    python scripts/reconstruct_frame.py                   # reference rig: 4 perfect cameras
    python scripts/reconstruct_frame.py --cams 2          # two cameras: the sides of the body are missing
    python scripts/reconstruct_frame.py --drop 0 1        # two neighbouring cameras of four lost
    python scripts/reconstruct_frame.py --lag 2           # cameras 1 and 3 deliver a frame 80 ms late
    python scripts/reconstruct_frame.py --calib-px 2      # every camera's orientation off by about 2 pixels
    python scripts/reconstruct_frame.py --depth-noise 2   # depth noise of 2 voxels per pixel
    python scripts/reconstruct_frame.py --exposure 0.2    # neighbouring cameras 20 % brighter / darker
    python scripts/reconstruct_frame.py --sigma 1.0       # splats twice as wide
    python scripts/reconstruct_frame.py --grid            # one row: the same view under each of these settings
"""
import argparse
import math
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lossysplat import pipeline  # noqa: E402
from lossysplat.cameras import EVAL_VIEWS, RigConfig, capture_rig, eval_rig, perturb_camera  # noqa: E402
from lossysplat.data import Sequence  # noqa: E402
from lossysplat.zbuffer import composite, render_points  # noqa: E402

SHOWN = (0, 1, 4)  # held-out viewpoints in the figure (indices into EVAL_VIEWS)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def labelled(img, text):
    """Image with its caption above it; a caption may have several lines (separated by newlines)."""
    im = Image.fromarray((img.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
    lines = text.split("\n")
    band = 4 + 16 * len(lines)
    canvas = Image.new("RGB", (im.width, im.height + band), "white")
    canvas.paste(im, (0, band))
    draw, font = ImageDraw.Draw(canvas), ImageFont.truetype(FONT, 12)
    for i, line in enumerate(lines):
        draw.text(((im.width - draw.textlength(line, font=font)) / 2, 3 + 16 * i), line, fill="black", font=font)
    return np.asarray(canvas)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", default="BlueSpin")
    ap.add_argument("--frame", type=int, default=40)
    ap.add_argument("--cams", type=int, default=4, help="cameras evenly spaced on the ring")
    ap.add_argument("--drop", type=int, nargs="*", default=[], help="indices of cameras that send nothing")
    ap.add_argument("--lag", type=int, default=0, help="frames of delay of the odd-numbered cameras (1 = 40 ms)")
    ap.add_argument("--calib-px", type=float, default=0.0, help="orientation error of every camera, in pixels")
    ap.add_argument("--exposure", type=float, default=0.0, help="gain error, alternating + and - between cameras")
    ap.add_argument("--depth-noise", type=float, default=0.0, help="Gaussian depth noise per pixel, in voxels")
    ap.add_argument("--sigma", type=float, default=0.5, help="splat width in pixel footprints (default 0.5)")
    ap.add_argument("--opacity", type=float, default=0.95, help="splat opacity (default 0.95)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid", action="store_true", help="one row: the same held-out view under several settings")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                                  "reconstruct_frame.png"))
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = RigConfig()
    seq = Sequence(args.seq)
    center = seq.center_xz()
    eval_cams = [c.to(dev) for c in eval_rig(center, cfg)]
    xyz, rgb = seq.frame(args.frame, dev)
    if args.grid:
        return grid(args, seq, center, cfg, eval_cams, xyz, rgb, dev)
    g = reconstruct(args, seq, center, cfg, xyz, rgb, dev)
    scores = pipeline.mean_scores(pipeline.score(g, xyz, rgb, eval_cams))
    setting = f"{args.seq} frame {args.frame}: " + describe(args)
    print(setting)
    print(f"mean over 6 held-out views: PSNR {scores['psnr']:.2f} dB, person region {scores['psnr_fg']:.2f} dB, "
          f"SSIM {scores['ssim']:.3f}, person uncovered {100 * scores['hole']:.1f} %")
    figure(args, g, xyz, rgb, eval_cams, setting, dev)


def describe(args):
    return (f"{args.cams} cameras" + (f", lost {args.drop}" if args.drop else "")
            + (f", lag {args.lag} frames" if args.lag else "")
            + (f", calibration {args.calib_px:g} px" if args.calib_px else "")
            + (f", exposure +-{args.exposure:.0%}" if args.exposure else "")
            + (f", depth noise {args.depth_noise:g} voxels" if args.depth_noise else "")
            + (f", splat sigma {args.sigma:g}" if args.sigma != 0.5 else ""))


def reconstruct(args, seq, center, cfg, xyz, rgb, dev):
    """Gaussians of one frame captured with the settings in `args`."""
    gen = torch.Generator().manual_seed(args.seed)
    cams = [c.to(dev) for c in capture_rig(center, cfg, args.cams)]
    rgbs, depths, alphas = pipeline.capture(xyz, rgb, cams)
    if args.lag:
        late_xyz, late_rgb = seq.frame(args.frame + args.lag, dev)
        odd = list(range(1, args.cams, 2))
        late = pipeline.capture(late_xyz, late_rgb, [cams[k] for k in odd])
        for dst, src in zip((rgbs, depths, alphas), late):
            dst[odd] = src
    if args.exposure:
        gains = torch.tensor([1 + args.exposure * (-1) ** k for k in range(args.cams)], device=dev)
        rgbs = (rgbs * gains[:, None, None, None]).clamp(0, 1)
    if args.depth_noise:
        noise = torch.randn(depths.shape, generator=gen).to(dev) * args.depth_noise
        depths = torch.where(alphas > 0, depths + noise, depths)
    lift_cams = cams
    if args.calib_px:
        rot = math.degrees(math.atan(args.calib_px / float(cams[0].K[0, 0])))
        lift_cams = [perturb_camera(c, rot_deg=rot, generator=gen) for c in cams]
    kept = [k for k in range(args.cams) if k not in args.drop]
    return pipeline.reconstruct(rgbs[kept], depths[kept], alphas[kept], [lift_cams[k] for k in kept],
                                sigma=args.sigma, opacity=args.opacity)


GRID = [("4 cameras", {}), ("2 cameras", {"cams": 2}), ("2 of 4 cameras lost", {"drop": [0, 1]}),
        ("80 ms sync lag", {"lag": 2}), ("calibration off 2 px", {"calib_px": 2.0}),
        ("depth noise 2 voxels", {"depth_noise": 2.0}), ("8 cameras", {"cams": 8})]


def grid(args, seq, center, cfg, eval_cams, xyz, rgb, dev, view=1):
    """One held-out view of the same frame under each setting of GRID, with its PSNR."""
    cam = eval_cams[view]
    ref_rgb, _, ref_alpha = render_points(xyz, rgb, cam)
    ref = composite(ref_rgb, ref_alpha)
    tiles = [labelled(ref, "full scan\n(reference)")]
    for name, change in GRID:
        a = argparse.Namespace(**{**vars(args), **change})
        img = pipeline.render(reconstruct(a, seq, center, cfg, xyz, rgb, dev), cam)[0].clamp(0, 1)
        tiles.append(labelled(img, f"{name}\n{pipeline.psnr(img, ref):.1f} dB"))
        print(f"{name:28s} {pipeline.psnr(img, ref):.2f} dB at this view")
    row = np.concatenate(tiles, 1)
    Image.fromarray(row).save(args.out)
    print("figure:", os.path.abspath(args.out))


def figure(args, g, xyz, rgb, eval_cams, setting, dev):
    columns = []
    for v in SHOWN:
        cam = eval_cams[v]
        ref_rgb, _, ref_alpha = render_points(xyz, rgb, cam)
        ref = composite(ref_rgb, ref_alpha)
        img, alpha, _ = pipeline.render(g, cam)
        hole = (alpha < 0.5) & (ref_alpha > 0.5)
        holes = torch.where(hole[..., None], torch.tensor([0.85, 0.1, 0.1], device=dev), ref * 0.25 + 0.75)
        az, el = EVAL_VIEWS[v]
        p = pipeline.psnr(img.clamp(0, 1), ref)
        uncovered = float(hole.sum() / (ref_alpha > 0.5).sum())
        columns.append(np.concatenate([labelled(ref, f"reference, view {az:.0f} deg"),
                                       labelled(img, f"reconstruction {p:.1f} dB"),
                                       labelled(holes, f"uncovered (red) {100 * uncovered:.1f} %")], 0))
    grid = np.concatenate(columns, 1)
    canvas = Image.new("RGB", (grid.shape[1], grid.shape[0] + 24), "white")
    canvas.paste(Image.fromarray(grid), (0, 24))
    ImageDraw.Draw(canvas).text((4, 4), setting, fill="black", font=ImageFont.truetype(FONT, 13))
    canvas.save(args.out)
    print("figure:", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
