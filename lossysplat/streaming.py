"""Simulate a received token stream under packet loss and score what the receiver shows.

Receivers ('methods'):
    hole       lost blocks carry no data: their tokens are replaced by the empty-block token and their pixels
               are removed, so the other cameras alone cover that part of the person
    copy       lost tokens are replaced by the last received token at the same position (frame copy); a position
               never received yet is treated as a hole
    concealer  lost tokens are filled by the masked diffusion model from the received tokens of all views and
               the receiver's own previous frame

The codec is intra-only, so a loss affects later frames only through the receiver's own history.
"""
import time

import torch

from .concealer import fill, to_digits, to_tokens


def blank_tokens(tokenizer, cfg, device):
    """Tokens (2, h, w) of an empty view: white, no coverage, no depth."""
    views = torch.zeros(1, 5, cfg.height, cfg.width, device=device)
    views[:, :3] = 1.0
    return tokenizer.encode(views)[0]


def _flat(tokens):
    """(K, 2, h, w) -> (1, K*h*w, 2), positions ordered view, row, column."""
    return tokens.permute(0, 2, 3, 1).reshape(1, -1, 2)


def _unflat(flat, shape):
    k, _, h, w = shape
    return flat.reshape(k, h, w, 2).permute(0, 3, 1, 2)


@torch.no_grad()
def receive(tokens, lost, method, blank, model=None, steps=8, order="confidence", temperature=0.0,
            use_previous=True, generator=None):
    """Run a receiver over a token stream.

    tokens (F, K, 2, h, w) long, lost (F, K, h, w) bool, blank (2, h, w) long.
    Returns shown tokens (F, K, 2, h, w), dropped blocks (F, K, h, w) bool, confidence (F, K, h, w) (log-prob of
    concealed tokens, 0 elsewhere) and the concealment time per frame in seconds (0 for frames without loss).
    """
    n_frames = tokens.shape[0]
    shown = tokens.clone()
    dropped = torch.zeros_like(lost)
    confidence = torch.zeros(lost.shape, device=tokens.device)
    seconds = torch.zeros(n_frames)
    prev, prev_known = None, torch.zeros_like(lost[0])
    blank_k = blank[None].expand(tokens.shape[1], -1, -1, -1)
    for f in range(n_frames):
        miss = lost[f]
        cur = torch.where(miss[:, None], blank_k, tokens[f])
        if miss.any():
            t0 = time.perf_counter()
            if method == "hole":
                dropped[f] = miss
            elif method == "copy":
                if prev is not None:
                    cur = torch.where((miss & prev_known)[:, None], prev, cur)
                dropped[f] = miss & ~prev_known
            elif method == "concealer":
                digits = to_digits(_flat(cur), model.levels)
                mask = miss.reshape(1, -1)
                if prev is not None and use_previous:
                    prev_digits, prev_mask = to_digits(_flat(prev), model.levels), ~prev_known.reshape(1, -1)
                else:
                    prev_digits, prev_mask = torch.zeros_like(digits), torch.ones_like(mask)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tokens.is_cuda):
                    filled, conf = fill(model, digits, mask, prev_digits, prev_mask, steps=steps, order=order,
                                        temperature=temperature, generator=generator)
                cur = _unflat(to_tokens(filled, model.levels), cur.shape)
                confidence[f] = conf.reshape(miss.shape)
            else:
                raise ValueError(f"unknown method {method}")
            if tokens.is_cuda:
                torch.cuda.synchronize()
            seconds[f] = time.perf_counter() - t0
        shown[f] = cur
        prev = cur
        # Positions of `prev` that hold real content: received at some point, or concealed.
        if method == "concealer":
            prev_known = torch.ones_like(prev_known)
        else:
            prev_known = prev_known | ~miss
    return shown, dropped, confidence, seconds


class StreamScorer:
    """Scores the frames a receiver shows at the evaluation views, against the point-cloud reference.

    The reference images and the no-loss images are rendered once per sequence; frames whose shown tokens
    equal the transmitted ones reuse the no-loss scores.
    """

    def __init__(self, receiver, seq, frames, tokens):
        self.receiver, self.frames, self.tokens = receiver, frames, tokens
        self.refs, self.ref_alpha, self.clean, self.clean_scores = [], [], [], []
        for i, f in enumerate(frames):
            ref, alpha = receiver.reference(*seq.frame(f, tokens.device))
            img = receiver.frame_images(tokens[i])
            self.refs.append(ref.half())
            self.ref_alpha.append(alpha.half())
            self.clean.append(img.half())
            self.clean_scores.append(receiver.score(img, ref, alpha))

    @staticmethod
    def flicker(img, prev_img, ref, prev_ref):
        """Excess temporal change: mean |(I_t - I_t-1) - (R_t - R_t-1)|, in grey levels (0-255)."""
        return float(((img - prev_img) - (ref - prev_ref)).abs().mean() * 255)

    def run(self, shown, dropped):
        """Per-frame scores of a shown stream, plus flags of the frames that differ from the no-loss stream."""
        rows, prev_img = [], None
        for i in range(len(self.frames)):
            changed = bool(dropped[i].any()) or not torch.equal(shown[i], self.tokens[i])
            if changed:
                img = self.receiver.render(self.receiver.gaussians(self.receiver.decode(shown[i]), dropped[i]))
                row = self.receiver.score(img, self.refs[i].float(), self.ref_alpha[i].float())
                img = img.half()
            else:
                img, row = self.clean[i], dict(self.clean_scores[i])
            row["affected"] = changed
            row["flicker"] = (self.flicker(img.float(), prev_img.float(), self.refs[i].float(),
                                           self.refs[i - 1].float()) if prev_img is not None else float("nan"))
            rows.append(row)
            prev_img = img
        return rows


def summarise(rows):
    """Means over all frames and over affected frames, worst-10 % PSNR, share of affected frames."""
    keys = [k for k in rows[0] if k != "affected"]
    out = {}
    for k in keys:
        vals = torch.tensor([r[k] for r in rows], dtype=torch.float64)
        vals = vals[~vals.isnan()]
        out[k] = float(vals.mean())
    hit = [r for r in rows if r["affected"]]
    out["affected_share"] = len(hit) / len(rows)
    for k in ("psnr", "psnr_fg", "lpips"):
        if hit and k in hit[0]:
            out[f"{k}_affected"] = sum(r[k] for r in hit) / len(hit)
    p = torch.tensor([r["psnr"] for r in rows])
    n = max(1, len(p) // 10)
    out["psnr_worst10"] = float(p.sort().values[:n].mean())
    return out
