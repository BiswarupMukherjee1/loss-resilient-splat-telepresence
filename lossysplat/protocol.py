"""The packet-loss evaluation protocol shared by experiments 03 and 04.

Every receiver is run on the same loss patterns: for a given loss setting, seed and sequence the lost packets
are identical, whatever the receiver and whatever the packet layout, so differences are paired.
"""
import os
import zlib

import numpy as np
import torch

from .cameras import capture_rig, eval_rig
from .channel import LAYOUTS, loss_pattern, lost_positions, packet_map
from .data import Sequence
from .receiver import Receiver
from .streaming import StreamScorer, blank_tokens, receive, summarise

# (kind, mean loss rate, mean burst length in packets)
LOSS_SETTINGS = [("iid", 0.02, 1), ("iid", 0.05, 1), ("iid", 0.10, 1), ("iid", 0.20, 1), ("iid", 0.30, 1),
                 ("burst", 0.05, 4), ("burst", 0.10, 4), ("burst", 0.05, 16), ("burst", 0.10, 16)]
N_PACKETS = 8


def setting_name(kind, rate, burst, layout):
    loss = f"iid {rate:.0%}" if kind == "iid" else f"burst {rate:.0%}, {burst} pkts"
    return f"{loss} / {layout}"


def lost_packets(kind, rate, burst, seed, seq_name, n_frames):
    key = zlib.crc32(f"{kind}|{rate}|{burst}|{seed}|{seq_name}".encode())
    return loss_pattern(kind, n_frames, N_PACKETS, torch.Generator().manual_seed(key), rate=rate, burst=burst)


def load_test_tokens(folder, name, n_frames, device):
    tokens = np.load(os.path.join(folder, f"{name}.npz"))["tokens"][:n_frames, 0]
    return torch.from_numpy(tokens.astype(np.int64)).to(device)


def run(methods, sequences, token_dir, tokenizer, cfg, lpips, n_frames, seeds, settings=LOSS_SETTINGS,
        layouts=LAYOUTS, device="cuda", log=print):
    """`methods`: {name: keyword arguments of streaming.receive}. Returns, per setting and method, the
    summary of every seed (all sequences' frames pooled) and per-sequence means of the first seed."""
    out = {}
    blank = blank_tokens(tokenizer, cfg, device)
    for name in sequences:
        seq = Sequence(name)
        center = seq.center_xz()
        rx = Receiver(tokenizer, cfg, [c.to(device) for c in capture_rig(center, cfg, 4)],
                      [c.to(device) for c in eval_rig(center, cfg)], lpips)
        tokens = load_test_tokens(token_dir, name, n_frames, device)
        scorer = StreamScorer(rx, seq, list(range(tokens.shape[0])), tokens)
        _, n_views, _, h, w = tokens.shape
        for layout in layouts:
            pmap = packet_map(n_views, h, w, layout).to(device)
            for kind, rate, burst in settings:
                sname = setting_name(kind, rate, burst, layout)
                for seed in seeds:
                    lost = lost_positions(lost_packets(kind, rate, burst, seed, name, tokens.shape[0]).to(device),
                                          pmap)
                    for mname, kwargs in methods.items():
                        shown, dropped, conf, secs = receive(tokens, lost, blank=blank, **kwargs)
                        rows = scorer.run(shown, dropped)
                        for r, s in zip(rows, secs.tolist()):
                            r["conceal_ms"] = 1e3 * s
                        slot = out.setdefault(sname, {}).setdefault(mname, {})
                        slot.setdefault(seed, []).extend(rows)
                        if seed == seeds[0]:
                            slot.setdefault("per_sequence", {})[name] = summarise(rows)
                log(f"{name} {sname} done")
    return finalise(out, seeds)


def finalise(out, seeds):
    result = {}
    for sname, per_method in out.items():
        for mname, slot in per_method.items():
            per_seed = [summarise(slot[s]) for s in seeds]
            keys = per_seed[0].keys()
            result.setdefault(sname, {})[mname] = {
                "mean": {k: float(np.mean([p[k] for p in per_seed])) for k in keys},
                "std_over_seeds": {k: float(np.std([p[k] for p in per_seed])) for k in keys},
                "per_seed": per_seed,
                "per_sequence": slot["per_sequence"],
            }
    return result
