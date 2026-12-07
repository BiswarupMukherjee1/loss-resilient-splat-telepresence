import torch

from lossysplat.export import covariance_to_scale_rotation, quaternion_to_matrix, write_ply


def test_scale_rotation_reproduces_covariance():
    g = torch.Generator().manual_seed(0)
    A = torch.randn(500, 3, 3, generator=g)
    covs = A @ A.transpose(1, 2) + 1e-3 * torch.eye(3)
    s, q = covariance_to_scale_rotation(covs)
    R = quaternion_to_matrix(q)
    rebuilt = R @ torch.diag_embed(s**2) @ R.transpose(1, 2)
    assert torch.allclose(rebuilt, covs, rtol=1e-3, atol=1e-4)


def test_write_ply_roundtrip(tmp_path):
    from plyfile import PlyData
    n = 10
    write_ply(tmp_path / "g.ply", torch.randn(n, 3), torch.rand(n, 3) + 0.1, torch.randn(n, 4),
              torch.rand(n, 3), torch.rand(n) * 0.9 + 0.05)
    v = PlyData.read(tmp_path / "g.ply")["vertex"]
    assert len(v) == n and "rot_3" in v.data.dtype.names and "f_rest_44" in v.data.dtype.names
