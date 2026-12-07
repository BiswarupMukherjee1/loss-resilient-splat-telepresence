"""Learning-rate schedule and resumable checkpoints shared by the training scripts."""
import math
import os

import torch


def cosine_schedule(opt, total, warmup=1000, start=0, rewarm_from=0, floor=0.05):
    """Linear warm-up then cosine decay to `floor` x the base rate, over absolute steps 0..total.

    `start`: step the run resumes at. `rewarm_from`: step from which the warm-up counts (set to `start` when
    the optimizer state could not be restored)."""
    def factor(s):
        step = s + start
        warm = min(1.0, (step - rewarm_from + 1) / warmup)
        return warm * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total))))
    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


def save(path, model, opt, step, args):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "args": args}, tmp)
    os.replace(tmp, path)


def resume(path, model, opt, device):
    """Load a checkpoint if it exists. Returns (start step, step from which to warm up again)."""
    if not os.path.exists(path):
        return 0, 0
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    if "opt" in ckpt:
        opt.load_state_dict(ckpt["opt"])
        return ckpt["step"], 0
    return ckpt["step"], ckpt["step"]
