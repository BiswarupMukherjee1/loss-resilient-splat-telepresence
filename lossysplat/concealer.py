"""Masked discrete diffusion model that fills lost tokens of a multi-view frame.

A frame is n_views x h x w positions; each position holds an appearance and a geometry token. A token is the
mixed-radix index of its FSQ digits, so a position is described by 2 x len(levels) small digits. The model
reads, at every position, the current token (or a MASK embedding where it was lost) plus the token of the
previous frame at the same position, and attends over all positions of all views. It predicts each digit of
the masked positions with its own softmax (a factorised categorical).

Training uses absorbing-state (masked) diffusion: a mask is drawn, the masked positions are replaced by MASK
and the model is trained with cross-entropy on them. The loss averaged over masked positions equals, for a
random mask of ratio t, the MDLM / MD4 ELBO term of the linear schedule (weight 1/t), up to the random count.
Sampling unmasks the lost positions over a few steps, keeping the received tokens fixed.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

STREAMS = 2


def to_digits(tokens, levels):
    """Tokens (..., 2) -> digits (..., 2 * len(levels)), appearance digits first."""
    lv = torch.tensor(levels, device=tokens.device)
    basis = torch.cumprod(torch.cat([torch.ones(1, dtype=torch.long, device=tokens.device), lv[:-1]]), 0)
    d = (tokens.long()[..., None] // basis) % lv
    return d.flatten(-2)


def to_tokens(digits, levels):
    """Inverse of `to_digits`."""
    lv = torch.tensor(levels, device=digits.device)
    basis = torch.cumprod(torch.cat([torch.ones(1, dtype=torch.long, device=digits.device), lv[:-1]]), 0)
    d = digits.reshape(*digits.shape[:-1], STREAMS, len(levels))
    return (d * basis).sum(-1)


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.qkv, self.proj = nn.LayerNorm(dim), nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, attn_mask=None):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.proj(a.transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(self.norm2(x))


class Concealer(nn.Module):
    def __init__(self, levels=(8, 8, 8, 5, 5, 5), n_views=4, h=32, w=24, dim=512, depth=8, heads=8,
                 view_local=False):
        """`view_local`: every position attends only to positions of its own view (ablation)."""
        super().__init__()
        self.levels, self.n_views, self.h, self.w = tuple(levels), n_views, h, w
        self.sizes = list(levels) * STREAMS
        offsets = torch.tensor([0] + self.sizes[:-1]).cumsum(0)
        self.register_buffer("offsets", offsets, persistent=False)
        total = sum(self.sizes)
        self.cur_embed, self.prev_embed = nn.Embedding(total, dim), nn.Embedding(total, dim)
        self.mask_embed = nn.Parameter(torch.zeros(dim))
        self.prev_missing = nn.Parameter(torch.zeros(dim))
        self.view_embed = nn.Parameter(torch.randn(n_views, 1, 1, dim) * 0.02)
        self.row_embed = nn.Parameter(torch.randn(1, h, 1, dim) * 0.02)
        self.col_embed = nn.Parameter(torch.randn(1, 1, w, dim) * 0.02)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm, self.head = nn.LayerNorm(dim), nn.Linear(dim, total)
        view = torch.arange(n_views).repeat_interleave(h * w)
        self.register_buffer("attn_mask", (view[:, None] == view[None, :]) if view_local else None,
                             persistent=False)

    @property
    def n_positions(self):
        return self.n_views * self.h * self.w

    def forward(self, digits, mask, prev_digits, prev_mask):
        """digits, prev_digits (B, P, 12) long; mask, prev_mask (B, P) bool (True = unknown).
        Returns logits (B, P, sum(levels) * 2)."""
        x = self.cur_embed(digits + self.offsets).sum(2)
        x = torch.where(mask[..., None], self.mask_embed.to(x.dtype), x)
        p = self.prev_embed(prev_digits + self.offsets).sum(2)
        x = x + torch.where(prev_mask[..., None], self.prev_missing.to(p.dtype), p)
        pos = (self.view_embed + self.row_embed + self.col_embed).reshape(1, self.n_positions, -1)
        x = x + pos
        for block in self.blocks:
            x = block(x, self.attn_mask)
        return self.head(self.norm(x))

    def split(self, logits):
        return logits.split(self.sizes, dim=-1)


def masked_loss(model, logits, target, mask):
    """Cross-entropy summed over the 12 digits and averaged over masked positions, in nats per position."""
    parts = model.split(logits[mask].float())
    tgt = target[mask]
    return sum(F.cross_entropy(part, tgt[:, j]) for j, part in enumerate(parts))


@torch.no_grad()
def fill(model, digits, mask, prev_digits, prev_mask, steps=8, order="confidence", temperature=0.0,
         generator=None, trace=None):
    """Fill the masked positions of `digits` in `steps` rounds.

    In each round the model predicts every still-masked position; a share of them (equal per round) is fixed.
    `order` 'confidence' fixes the most probable predictions first; 'random' fixes a random subset, which with
    temperature 1 is ancestral sampling of the masked diffusion. `temperature` 0 takes the most probable digit.

    Returns the filled digits and, for every filled position, the log-probability of its chosen token at the
    round it was fixed (0 elsewhere). If `trace` is a list, the state after every round is appended to it as
    (digits, still-masked positions, most probable prediction for every position).
    """
    digits, remaining = digits.clone(), mask.clone()
    confidence = torch.zeros(mask.shape, device=digits.device)
    n_lost = mask.sum(1)
    for k in range(steps):
        logits = model(digits, remaining, prev_digits, prev_mask).float()
        preds, logps = [], []
        for part in model.split(logits):
            logp = F.log_softmax(part, dim=-1)
            if temperature > 0:
                u = torch.rand(part.shape, device=part.device, generator=generator).clamp(1e-9, 1 - 1e-9)
                choice = (logp / temperature - torch.log(-torch.log(u))).argmax(-1)
            else:
                choice = logp.argmax(-1)
            preds.append(choice)
            logps.append(logp.gather(-1, choice[..., None])[..., 0])
        pred, score = torch.stack(preds, -1), torch.stack(logps, -1).sum(-1)
        keep = torch.floor(n_lost * (1.0 - (k + 1) / steps)).long()
        if order == "confidence":
            rank_by = score
        elif order == "random":
            rank_by = torch.rand(score.shape, device=score.device, generator=generator)
        else:
            raise ValueError(f"unknown order {order}")
        rank_by = torch.where(remaining, rank_by, torch.full_like(rank_by, math.inf))
        ranks = rank_by.argsort(1).argsort(1)
        stay = remaining & (ranks < keep[:, None])
        newly = remaining & ~stay
        digits[newly] = pred[newly]
        confidence[newly] = score[newly]
        remaining = stay
        if trace is not None:
            trace.append((digits.clone(), remaining.clone(), pred.clone()))
    return digits, confidence
