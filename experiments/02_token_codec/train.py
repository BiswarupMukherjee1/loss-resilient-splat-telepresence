"""Experiment 02, training: fit the view tokeniser on rendered views of the training sequences.

The appearance branch is trained with L1 and LPIPS on the image, the geometry branch with L1 on alpha
and on depth inside the person. The two branches share nothing, so their losses are simply added.

Usage: python experiments/02_token_codec/train.py [--steps 50000] [--out RUN_DIR]
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from lossysplat.cameras import RigConfig  # noqa: E402
from lossysplat import training  # noqa: E402
from lossysplat.data import store_dir  # noqa: E402
from lossysplat.data_split import TRAIN, VAL  # noqa: E402
from lossysplat.tokenizer import ViewTokenizer  # noqa: E402
from lossysplat.views import ViewPool  # noqa: E402


def augment(views, generator):
    """Mirror, permute colour channels and change brightness, each on a random part of the batch."""
    b = views.shape[0]
    flip = torch.rand(b, generator=generator) < 0.5
    views = torch.where(flip.to(views.device)[:, None, None, None], views.flip(-1), views)
    rgb = views[:, :3]
    for i in range(b):
        if torch.rand(1, generator=generator) < 0.3:
            rgb[i] = rgb[i][torch.randperm(3, generator=generator).to(views.device)]
        if torch.rand(1, generator=generator) < 0.3:
            gamma = float(torch.empty(1).uniform_(0.7, 1.4, generator=generator))
            rgb[i] = rgb[i].clamp(min=1e-4) ** gamma
    return views


def losses(recon, target, lpips_net, depth_weight):
    alpha = target[:, 3:4]
    rgb_l1 = F.l1_loss(recon[:, :3], target[:, :3])
    perceptual = lpips_net(recon[:, :3] * 2 - 1, target[:, :3] * 2 - 1).mean()
    alpha_l1 = F.l1_loss(recon[:, 3:4], alpha)
    depth_l1 = ((recon[:, 4:5] - target[:, 4:5]).abs() * alpha).sum() / alpha.sum().clamp(min=1)
    total = rgb_l1 + 0.5 * perceptual + alpha_l1 + depth_weight * depth_l1
    return total, {"rgb_l1": rgb_l1, "lpips": perceptual, "alpha_l1": alpha_l1, "depth_l1": depth_l1}


@torch.no_grad()
def validate(model, pool, cfg, device):
    """Reconstruction quality on every view of the validation pool."""
    model.eval()
    mse, alpha_err, depth_err, used = [], [], [], [set(), set()]
    for f in range(pool.n_frames(0)):
        views = pool.get(0, f, 0, device)
        recon, tokens = model(views)
        mse.append(F.mse_loss(recon[:, :3].clamp(0, 1), views[:, :3]))
        alpha_err.append((recon[:, 3] - views[:, 3]).abs().mean())
        solid = views[:, 3] > 0.5
        depth_err.append((recon[:, 4] - views[:, 4]).abs()[solid].mean() * cfg.depth_range)
        for j in range(2):
            used[j].update(tokens[:, j].unique().tolist())
    model.train()
    return {"rgb_psnr": float(-10 * torch.log10(torch.stack(mse).mean())),
            "alpha_mae": float(torch.stack(alpha_err).mean()),
            "depth_mae_voxels": float(torch.stack(depth_err).mean()),
            "appearance_codes_used": len(used[0]), "geometry_codes_used": len(used[1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--depth-weight", type=float, default=10.0)
    ap.add_argument("--rigs", type=int, default=3, help="ring rotations rendered per training frame")
    ap.add_argument("--frame-step", type=int, default=1)
    ap.add_argument("--val-every", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from the checkpoint in --out")
    ap.add_argument("--out", default=os.path.join(store_dir(), "runs", "02_token_codec", "tokenizer"))
    args = ap.parse_args()
    os.environ.setdefault("TORCH_HOME", os.path.join(store_dir(), "cache", "torch"))
    import lpips

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    gen = torch.Generator().manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = RigConfig()
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    train_pool = ViewPool(TRAIN, cfg, n_rigs=args.rigs, frame_step=args.frame_step, device=device, seed=args.seed)
    val_pool = ViewPool(VAL, cfg, n_rigs=1, frame_step=10, device=device, seed=args.seed + 1)
    print(f"pools rendered in {time.time() - t0:.0f} s", flush=True)

    model = ViewTokenizer().to(device)
    lpips_net = lpips.LPIPS(net="alex", verbose=False).to(device).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    ckpt_path = os.path.join(args.out, "tokenizer.pt")
    start, rewarm_from = training.resume(ckpt_path, model, opt, device) if args.resume else (0, 0)
    sched = training.cosine_schedule(opt, args.steps, start=start, rewarm_from=rewarm_from)
    gen.manual_seed(args.seed + start)

    log = open(os.path.join(args.out, "log.jsonl"), "a")
    t0 = time.time()
    if start:
        print(f"resumed at step {start}", flush=True)
    for step in range(start + 1, args.steps + 1):
        views = augment(train_pool.sample_views(args.batch, device, gen), gen)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            recon, _ = model(views)
            total, parts = losses(recon.float(), views, lpips_net, args.depth_weight)
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            row = {"step": step, "time": round(time.time() - t0), "loss": total.item(),
                   **{k: v.item() for k, v in parts.items()}}
            log.write(json.dumps(row) + "\n")
            log.flush()
        if step % args.val_every == 0 or step == args.steps:
            row = {"step": step, "time": round(time.time() - t0), "val": validate(model, val_pool, cfg, device)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
            training.save(ckpt_path, model, opt, step, vars(args))


if __name__ == "__main__":
    main()
