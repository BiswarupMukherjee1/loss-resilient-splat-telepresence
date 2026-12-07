"""Free / occupied / unknown space from calibrated depth cameras (space carving on a voxel grid).

For every cell centre and every camera:
    the cell projects outside the image, or behind the camera      -> the camera says nothing
    the pixel it projects to has no surface (alpha < 0.5)           -> free: the ray crossed it and hit nothing
    the cell is in front of the measured depth by more than margin  -> free: the ray crossed it before the surface
    the cell is within margin of the measured depth                 -> occupied: the surface is here
    the cell is behind the measured depth by more than margin       -> the camera says nothing (hidden)
The votes of all cameras are fused with priority to surface hits, as in occupancy mapping, where a hit weighs
more than a pass: a cell any camera measured a surface in is occupied (a ray can pass the centre of a cell that
holds only a corner of the surface, so free votes must not cancel a hit), a cell only crossed by rays is free,
and a cell no camera says anything about is unknown. Unknown is not an error:
it is space that was not observed (the inside of the body, the far side of a limb, a side no camera faces).
"""
import torch
import torch.nn.functional as F

FREE, OCCUPIED, UNKNOWN = 0, 1, 2
NAMES = {FREE: "free", OCCUPIED: "occupied", UNKNOWN: "unknown"}


def make_grid(lo, hi, cell, device="cpu"):
    """Cell centres (N, 3) of a regular grid covering [lo, hi], and its shape (nx, ny, nz)."""
    lo = torch.as_tensor(lo, dtype=torch.float32)
    hi = torch.as_tensor(hi, dtype=torch.float32)
    shape = tuple(int(n) for n in torch.ceil((hi - lo) / cell).long().clamp(min=1))
    axes = [lo[i] + cell * (torch.arange(shape[i]) + 0.5) for i in range(3)]
    centres = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return centres.to(device), shape


def votes(centres, cams, depths, alphas, margin):
    """Free and occupied vote counts (N,) of every cell centre over the cameras."""
    n_free = torch.zeros(len(centres), device=centres.device)
    n_occ = torch.zeros(len(centres), device=centres.device)
    for cam, depth, alpha in zip(cams, depths, alphas):
        uv, z = cam.project(centres)
        u, v = torch.floor(uv[:, 0]).long(), torch.floor(uv[:, 1]).long()
        inside = (z > 1e-3) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
        ui, vi = u.clamp(0, cam.width - 1), v.clamp(0, cam.height - 1)
        hit = alpha[vi, ui] > 0.5
        d = depth[vi, ui]
        free = inside & (~hit | (z < d - margin))
        occ = inside & hit & ((z - d).abs() <= margin)
        n_free += free.float()
        n_occ += occ.float()
    return n_free, n_occ


def classify(centres, cams, depths, alphas, margin):
    """Label (N,) in {FREE, OCCUPIED, UNKNOWN} of every cell centre."""
    n_free, n_occ = votes(centres, cams, depths, alphas, margin)
    label = torch.full((len(centres),), UNKNOWN, dtype=torch.long, device=centres.device)
    label[n_free > 0] = FREE
    label[n_occ > 0] = OCCUPIED
    return label


def surface_cells(xyz, lo, cell, shape):
    """Boolean grid (nx, ny, nz): cells that contain at least one point of the scan."""
    idx = torch.floor((xyz - torch.as_tensor(lo, device=xyz.device)) / cell).long()
    s = torch.tensor(shape, device=xyz.device)
    ok = ((idx >= 0) & (idx < s)).all(1)
    idx = idx[ok]
    grid = torch.zeros(shape, dtype=torch.bool, device=xyz.device)
    grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return grid


def solid_cells(surface):
    """Surface cells plus the cells enclosed by them (the inside of the body)."""
    from scipy.ndimage import binary_closing, binary_fill_holes
    s = surface.cpu().numpy()
    closed = binary_closing(s, iterations=1)
    return torch.from_numpy(binary_fill_holes(closed) | s).to(surface.device)


def bev(label_grid, up_axis=1):
    """Collapse a label grid (nx, ny, nz) along the vertical axis into a top-down map: occupied if any cell of
    the column is occupied, else unknown if any is unknown, else free."""
    occ = (label_grid == OCCUPIED).any(up_axis)
    unk = (label_grid == UNKNOWN).any(up_axis)
    out = torch.full(occ.shape, FREE, dtype=torch.long, device=label_grid.device)
    out[unk] = UNKNOWN
    out[occ] = OCCUPIED
    return out


def dilate(grid, cells=1):
    x = grid.float()[None, None]
    return F.max_pool3d(x, 2 * cells + 1, stride=1, padding=cells)[0, 0] > 0
