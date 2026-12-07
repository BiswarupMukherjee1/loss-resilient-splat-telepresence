import math

import torch

from lossysplat.cameras import orbit_camera
from lossysplat.occupancy import FREE, OCCUPIED, UNKNOWN, classify, solid_cells, surface_cells
from lossysplat.zbuffer import render_points


def sphere(radius=60.0, n=40000):
    g = torch.Generator().manual_seed(0)
    p = torch.nn.functional.normalize(torch.randn(n, 3, generator=g), dim=1) * radius
    return p, torch.full((n, 3), 0.5)


def test_one_camera_free_occupied_unknown():
    xyz, rgb = sphere()
    cam = orbit_camera((0.0, 0.0, 0.0), 600.0, 0.0, 0.0, 128.0, 128, 128)  # on +z, looking at the centre
    _, depth, alpha = render_points(xyz, rgb, cam)
    cells = torch.tensor([[0.0, 0.0, 120.0],   # between camera and sphere
                          [0.0, 0.0, 60.0],    # front surface
                          [0.0, 0.0, 0.0],     # centre, hidden
                          [0.0, 0.0, -60.0],   # back surface, hidden
                          [100.0, 0.0, 0.0]])  # beside the sphere, in view: ray hits nothing
    label = classify(cells, [cam], [depth], [alpha], margin=6.0)
    assert label.tolist() == [FREE, OCCUPIED, UNKNOWN, UNKNOWN, FREE]


def test_two_opposite_cameras_see_both_sides():
    xyz, rgb = sphere()
    cams = [orbit_camera((0.0, 0.0, 0.0), 600.0, az, 0.0, 128.0, 128, 128) for az in (0.0, 180.0)]
    views = [render_points(xyz, rgb, c) for c in cams]
    cells = torch.tensor([[0.0, 0.0, -60.0], [0.0, 0.0, 0.0]])
    label = classify(cells, cams, [v[1] for v in views], [v[2] for v in views], margin=6.0)
    assert label.tolist() == [OCCUPIED, UNKNOWN]


def test_solid_fills_the_inside():
    xyz, _ = sphere()
    lo, cell, shape = (-80.0, -80.0, -80.0), 8.0, (20, 20, 20)
    surf = surface_cells(xyz, lo, cell, shape)
    solid = solid_cells(surf)
    assert solid[10, 10, 10] and not surf[10, 10, 10] and not solid[0, 0, 0]
    assert abs(solid.sum().item() / (4 / 3 * math.pi * (60 / 8) ** 3) - 1) < 0.35
