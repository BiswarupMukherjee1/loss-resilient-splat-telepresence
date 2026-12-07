"""Export Gaussians to the PLY layout of 3D Gaussian Splatting (Kerbl et al. 2023).

The file opens in standard splat viewers (for example SuperSplat, https://superspl.at/editor). Each Gaussian is
stored as position, log-scales and rotation quaternion (from the eigen-decomposition of its covariance),
degree-0 spherical-harmonic colour and logit opacity. Higher-order SH coefficients are written as zeros.
"""
import numpy as np
import torch

SH_C0 = 0.28209479177387814


def covariance_to_scale_rotation(covs):
    """(N, 3, 3) covariances -> scales (N, 3) and unit quaternions (N, 4) in (w, x, y, z) order."""
    evals, evecs = torch.linalg.eigh(covs.detach().double().cpu())  # batched eigh is memory-hungry on GPU
    flip = torch.det(evecs) < 0
    evecs[flip, :, 0] = -evecs[flip, :, 0]
    scales = evals.clamp(min=1e-12).sqrt()
    R = evecs
    # Robust conversion: pick the largest of w, x, y, z as the pivot.
    tr = torch.stack([1 + R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2], 1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2],
                      1 - R[:, 0, 0] + R[:, 1, 1] - R[:, 2, 2], 1 - R[:, 0, 0] - R[:, 1, 1] + R[:, 2, 2]], 1)
    k = tr.argmax(1)
    q = torch.zeros(len(R), 4, dtype=R.dtype, device=R.device)
    s = torch.sqrt(tr.gather(1, k[:, None])[:, 0].clamp(min=1e-12)) * 2.0
    m = k == 0
    q[m] = torch.stack([s[m] / 4, (R[m, 2, 1] - R[m, 1, 2]) / s[m], (R[m, 0, 2] - R[m, 2, 0]) / s[m],
                        (R[m, 1, 0] - R[m, 0, 1]) / s[m]], 1)
    m = k == 1
    q[m] = torch.stack([(R[m, 2, 1] - R[m, 1, 2]) / s[m], s[m] / 4, (R[m, 0, 1] + R[m, 1, 0]) / s[m],
                        (R[m, 0, 2] + R[m, 2, 0]) / s[m]], 1)
    m = k == 2
    q[m] = torch.stack([(R[m, 0, 2] - R[m, 2, 0]) / s[m], (R[m, 0, 1] + R[m, 1, 0]) / s[m], s[m] / 4,
                        (R[m, 1, 2] + R[m, 2, 1]) / s[m]], 1)
    m = k == 3
    q[m] = torch.stack([(R[m, 1, 0] - R[m, 0, 1]) / s[m], (R[m, 0, 2] + R[m, 2, 0]) / s[m],
                        (R[m, 1, 2] + R[m, 2, 1]) / s[m], s[m] / 4], 1)
    return scales.float(), torch.nn.functional.normalize(q, dim=1).float()


def quaternion_to_matrix(q):
    """(N, 4) (w, x, y, z) -> (N, 3, 3)."""
    w, x, y, z = torch.nn.functional.normalize(q, dim=1).unbind(1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def write_ply(path, means, scales, quats, colors, opacities):
    """Write a 3DGS PLY. means (N, 3), scales (N, 3) linear, quats (N, 4) wxyz, colors (N, 3) in [0, 1],
    opacities (N,) in (0, 1)."""
    from plyfile import PlyData, PlyElement
    n = means.shape[0]
    f = lambda t: t.detach().float().cpu().numpy()  # noqa: E731
    fields = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    fields += [f"f_rest_{i}" for i in range(45)]
    fields += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    arr = np.zeros(n, dtype=[(k, "f4") for k in fields])
    xyz = f(means)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    dc = (f(colors) - 0.5) / SH_C0
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = dc[:, 0], dc[:, 1], dc[:, 2]
    o = np.clip(f(opacities), 1e-4, 1 - 1e-4)
    arr["opacity"] = np.log(o / (1 - o))
    ls = np.log(np.clip(f(scales), 1e-9, None))
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = ls[:, 0], ls[:, 1], ls[:, 2]
    qq = f(quats)
    for i in range(4):
        arr[f"rot_{i}"] = qq[:, i]
    PlyData([PlyElement.describe(arr, "vertex")]).write(path)


def gaussians_to_ply(path, g, center, unit=256.0, colors=None):
    """Write `lift.Gaussians` (voxel units, +y up) centred on `center` and divided by `unit`, so a standing
    person is about two units tall. `colors` (N, 3) overrides the Gaussians' colours (e.g. a provenance tint)."""
    scales, quats = covariance_to_scale_rotation(g.covs)
    c = torch.as_tensor(center, dtype=g.means.dtype, device=g.means.device)
    write_ply(path, (g.means - c) / unit, scales / unit, quats, g.colors if colors is None else colors,
              g.opacities)
