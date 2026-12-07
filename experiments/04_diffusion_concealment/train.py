"""Experiment 04, training: the masked discrete diffusion concealer.

Training data are the tokens of the training sequences, each filmed by several rotated rigs (experiment 02).
A sample is one frame (4 views) with the previous frame of the same rig. The four views are cyclically
shifted at random, which is the same rig rotated by a multiple of 90 degrees.

Masks are drawn from a mixture:
    40 %  random positions with a ratio t ~ U(0, 1)                    (plain masked diffusion)
    40 %  packet losses: each of the 8 packets lost with prob. q ~ U(0.05, 0.6), block or interleaved layout
    10 %  one to three whole views
    10 %  the whole frame
The previous frame is withheld in 10 % of samples; in half of the others a random 0-20 % of its positions are
replaced by those of the frame before, to imitate a receiver whose history was itself concealed.

`--no-previous` trains without the previous frame; `--single-view` restricts attention to each view (ablations).

Usage: python experiments/04_diffusion_concealment/train.py [--steps 40000] [--out RUN_DIR]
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
from lossysplat.channel import LAYOUTS, packet_map  # noqa: E402
from lossysplat.concealer import Concealer, masked_loss, to_digits  # noqa: E402
from lossysplat import training  # noqa: E402
from lossysplat.data import store_dir  # noqa: E402
from lossysplat.data_split import TRAIN, VAL  # noqa: E402

LEVELS = (8, 8, 8, 5, 5, 5)


def load_tokens(folder, names, device):
    """Per sequence: tokens (F, R, K, 2, h, w) as int32 on `device`."""
    return [torch.from_numpy(np.load(os.path.join(folder, f"{n}.npz"))["tokens"].astype(np.int32)).to(device)
            for n in names]


def flat_digits(tokens):
    """(B, K, 2, h, w) -> digits (B, K*h*w, 12)."""
    b = tokens.shape[0]
    return to_digits(tokens.permute(0, 1, 3, 4, 2).reshape(b, -1, 2), LEVELS)


class MaskSampler:
    def __init__(self, n_views, h, w, device):
        self.n_views, self.h, self.w, self.device = n_views, h, w, device
        self.pmaps = [packet_map(n_views, h, w, layout).reshape(-1).to(device) for layout in LAYOUTS]
        self.view_of = torch.arange(n_views, device=device).repeat_interleave(h * w)

    def __call__(self, b, gen):
        p = self.n_views * self.h * self.w
        dev = self.device
        kind = torch.rand(b, generator=gen, device=dev)
        masks = torch.zeros(b, p, dtype=torch.bool, device=dev)
        rand_ratio = torch.rand(b, 1, generator=gen, device=dev)
        masks = torch.where((kind < 0.4)[:, None], torch.rand(b, p, generator=gen, device=dev) < rand_ratio, masks)
        n_pk = 2 * self.n_views
        q = 0.05 + 0.55 * torch.rand(b, 1, generator=gen, device=dev)
        lost_pk = torch.rand(b, n_pk, generator=gen, device=dev) < q
        forced = torch.randint(n_pk, (b,), generator=gen, device=dev)
        lost_pk[torch.arange(b, device=dev), forced] = True
        layout = torch.randint(len(self.pmaps), (b,), generator=gen, device=dev)
        pk_mask = torch.stack([lost_pk[i, self.pmaps[int(layout[i])]] for i in range(b)])
        masks = torch.where(((kind >= 0.4) & (kind < 0.8))[:, None], pk_mask, masks)
        n_views_lost = torch.randint(1, self.n_views, (b,), generator=gen, device=dev)
        order = torch.rand(b, self.n_views, generator=gen, device=dev).argsort(1).argsort(1)
        view_lost = order < n_views_lost[:, None]
        masks = torch.where(((kind >= 0.8) & (kind < 0.9))[:, None], view_lost[:, self.view_of], masks)
        masks = torch.where((kind >= 0.9)[:, None], torch.ones_like(masks), masks)
        empty = ~masks.any(1)
        masks[empty, 0] = True
        return masks


def sample_batch(data, b, gen, device, n_views):
    cur, prev, prev_missing = [], [], torch.zeros(b, dtype=torch.bool, device=device)
    for i in range(b):
        s = int(torch.randint(len(data), (1,), generator=gen))
        n_f, n_r = data[s].shape[0], data[s].shape[1]
        f = int(torch.randint(1, n_f, (1,), generator=gen))
        r = int(torch.randint(n_r, (1,), generator=gen))
        shift = int(torch.randint(n_views, (1,), generator=gen))
        c = data[s][f, r].roll(shift, 0)
        pv = data[s][f - 1, r].roll(shift, 0)
        u = float(torch.rand(1, generator=gen))
        if u < 0.1:
            prev_missing[i] = True
        elif u < 0.55 and f >= 2:
            older = data[s][f - 2, r].roll(shift, 0)
            ratio = 0.2 * float(torch.rand(1, generator=gen))
            pick = (torch.rand(pv.shape[0], 1, *pv.shape[2:], generator=gen) < ratio).to(device)
            pv = torch.where(pick, older, pv)
        cur.append(c)
        prev.append(pv)
    return torch.stack(cur), torch.stack(prev), prev_missing


@torch.no_grad()
def validate(model, val, sampler, device, generator, use_previous, n=64):
    model.eval()
    tokens = val[0][:, 0]
    frames = torch.linspace(1, tokens.shape[0] - 1, n).long()
    cur, prev = tokens[frames], tokens[frames - 1]
    masks = sampler(n, generator)
    digits, prev_digits = flat_digits(cur), flat_digits(prev)
    prev_mask = torch.full(masks.shape, not use_previous, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(digits, masks, prev_digits, prev_mask)
    loss = float(masked_loss(model, logits, digits, masks))
    pred = torch.stack([p.argmax(-1) for p in model.split(logits.float())], -1)
    exact = float((pred == digits).all(-1)[masks].float().mean())
    digit_acc = float((pred == digits)[masks].float().mean())
    copy_exact = float((prev_digits == digits).all(-1)[masks].float().mean())
    model.train()
    return {"nats_per_position": loss, "bits_per_position": loss / math.log(2), "token_exact": exact,
            "digit_accuracy": digit_acc, "copy_previous_token_exact": copy_exact}


def main():
    runs = store_dir()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default=os.path.join(runs, "runs", "02_token_codec", "tokens"))
    ap.add_argument("--out", default=os.path.join(runs, "runs", "04_diffusion_concealment", "full"))
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--no-previous", action="store_true")
    ap.add_argument("--single-view", action="store_true")
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from the checkpoint in --out")
    ap.add_argument("--seqs", nargs="*", default=TRAIN)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda"
    gen = torch.Generator().manual_seed(args.seed)
    gen_dev = torch.Generator(device=device).manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    data = load_tokens(args.tokens, args.seqs, device)
    val = load_tokens(args.tokens, VAL, device)
    n_views, h, w = data[0].shape[2], data[0].shape[4], data[0].shape[5]
    model = Concealer(LEVELS, n_views, h, w, args.dim, args.depth, args.heads, view_local=args.single_view).to(device)
    sampler = MaskSampler(n_views, h, w, device)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and "embed" not in n]
    other = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and "embed" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": other, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.98))
    ckpt_path = os.path.join(args.out, "concealer.pt")
    start, rewarm_from = training.resume(ckpt_path, model, opt, device) if args.resume else (0, 0)
    sched = training.cosine_schedule(opt, args.steps, start=start, rewarm_from=rewarm_from)
    gen.manual_seed(args.seed + start)
    print(json.dumps({"params_million": sum(p.numel() for p in model.parameters()) / 1e6, **vars(args)}),
          flush=True)

    log = open(os.path.join(args.out, "log.jsonl"), "a")
    t0 = time.time()
    if start:
        print(f"resumed at step {start}", flush=True)
    for step in range(start + 1, args.steps + 1):
        cur, prev, prev_missing = sample_batch(data, args.batch, gen, device, n_views)
        masks = sampler(args.batch, gen_dev)
        digits, prev_digits = flat_digits(cur), flat_digits(prev)
        prev_mask = (prev_missing[:, None] | args.no_previous).expand_as(masks)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(digits, masks, prev_digits, prev_mask)
        loss = masked_loss(model, logits, digits, masks)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            log.write(json.dumps({"step": step, "time": round(time.time() - t0), "loss": loss.item()}) + "\n")
            log.flush()
        if step % args.val_every == 0 or step == args.steps:
            v = validate(model, val, sampler, device, torch.Generator(device=device).manual_seed(123),
                         not args.no_previous)
            row = {"step": step, "time": round(time.time() - t0), "val": v}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
            training.save(ckpt_path, model, opt, step, vars(args))


if __name__ == "__main__":
    main()
