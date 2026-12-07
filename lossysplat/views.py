"""Camera views as network inputs: (5, H, W) tensors and pools of rendered training views.

Channels: RGB composited over white (3), alpha (1), depth (1). Depth is expressed relative to the rig
centre and divided by the rig's depth range, so the person lies in [-1, 1]; it is 0 where alpha is 0.
"""
import torch

from .cameras import capture_rig
from .data import Sequence
from .zbuffer import composite, render_points

ALPHA_FLOOR = 0.1  # pixels with less coverage carry no usable colour or depth


def pack(rgbs, depths, alphas, cfg):
    """Capture output (K, H, W, 3), (K, H, W), (K, H, W) -> views (K, 5, H, W)."""
    white = composite(rgbs, alphas).permute(0, 3, 1, 2)
    rel = torch.where(alphas > 0, (depths - cfg.radius) / cfg.depth_range, torch.zeros_like(depths))
    return torch.cat([white, alphas[:, None], rel[:, None]], dim=1)


def unpack(views, cfg):
    """Inverse of `pack`: foreground colour (K, H, W, 3), depth (K, H, W), alpha (K, H, W)."""
    white, alpha, rel = views[:, :3], views[:, 3].clamp(0, 1), views[:, 4]
    a = alpha.clamp(min=ALPHA_FLOOR)[:, None]
    fg = ((white - (1.0 - a)) / a).clamp(0, 1).permute(0, 2, 3, 1)
    solid = alpha > ALPHA_FLOOR
    depth = torch.where(solid, rel * cfg.depth_range + cfg.radius, torch.zeros_like(rel))
    return fg * solid[..., None], depth, alpha * solid


class ViewPool:
    """Rendered views of several sequences, kept in memory in compact form.

    Every frame is filmed by `n_rigs` rigs of `n_cams` cameras with different ring rotations. Entry
    [s][f, r] holds the views of sequence s, frame f, rig r as (n_cams, 5, H, W).
    """

    def __init__(self, names, cfg, n_rigs, n_cams=4, frame_step=1, device="cuda", seed=0):
        gen = torch.Generator().manual_seed(seed)
        self.cfg, self.names = cfg, list(names)
        self.color, self.alpha, self.depth = [], [], []
        for name in self.names:
            seq = Sequence(name)
            center = seq.center_xz()
            offsets = (torch.arange(n_rigs) + torch.rand(n_rigs, generator=gen)) * (360.0 / n_cams / n_rigs)
            rigs = [[c.to(device) for c in capture_rig(center, cfg, n_cams, float(o))] for o in offsets]
            col, alp, dep = [], [], []
            for f in range(0, len(seq), frame_step):
                xyz, rgb = seq.frame(f, device)
                v = torch.stack([pack(*self._capture(xyz, rgb, rig), cfg) for rig in rigs])
                col.append((v[:, :, :3] * 255).round().to(torch.uint8).cpu())
                alp.append((v[:, :, 3] * 255).round().to(torch.uint8).cpu())
                dep.append(v[:, :, 4].to(torch.float16).cpu())
            self.color.append(torch.stack(col))
            self.alpha.append(torch.stack(alp))
            self.depth.append(torch.stack(dep))

    @staticmethod
    def _capture(xyz, rgb, rig):
        views = [render_points(xyz, rgb, cam) for cam in rig]
        return tuple(torch.stack([v[i] for v in views]) for i in range(3))

    def n_frames(self, s):
        return self.color[s].shape[0]

    def n_rigs(self):
        return self.color[0].shape[1]

    def get(self, s, f, r, device):
        """Views (n_cams, 5, H, W) of sequence s, frame f, rig r."""
        return torch.cat([self.color[s][f, r].to(device).float() / 255.0,
                          self.alpha[s][f, r].to(device).float()[:, None] / 255.0,
                          self.depth[s][f, r].to(device).float()[:, None]], dim=1)

    def sample_views(self, batch, device, generator):
        """`batch` single views drawn uniformly over sequences, frames, rigs and cameras."""
        out = []
        for _ in range(batch):
            s = int(torch.randint(len(self.names), (1,), generator=generator))
            f = int(torch.randint(self.n_frames(s), (1,), generator=generator))
            r = int(torch.randint(self.n_rigs(), (1,), generator=generator))
            k = int(torch.randint(self.color[s].shape[2], (1,), generator=generator))
            out.append(self.get(s, f, r, device)[k])
        return torch.stack(out)
