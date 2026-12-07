"""Packet maps must partition each view, loss models must hit their target rate, and filling must keep
received tokens unchanged."""
import torch

from lossysplat.channel import gilbert_elliott, iid_loss, lost_positions, packet_map
from lossysplat.concealer import Concealer, fill, to_digits, to_tokens


def test_packet_maps_partition_every_view_evenly():
    for layout in ("block", "interleaved"):
        pmap = packet_map(4, 32, 24, layout)
        counts = torch.bincount(pmap.flatten())
        assert len(counts) == 8 and bool((counts == 384).all())
        for v in range(4):
            assert set(pmap[v].unique().tolist()) == {v, v + 4}


def test_interleaved_loss_keeps_a_received_neighbour():
    pmap = packet_map(4, 32, 24, "interleaved")
    lost = torch.zeros(8, dtype=torch.bool)
    lost[0] = True
    pos = lost_positions(lost, pmap)[0]
    assert pos.sum() == 384
    assert not bool((pos[:, :-1] & pos[:, 1:]).any())


def test_loss_rates():
    g = torch.Generator().manual_seed(0)
    assert abs(float(iid_loss(4000, 8, 0.1, g).float().mean()) - 0.1) < 0.01
    lost = gilbert_elliott(4000, 8, 0.1, 4.0, g).flatten()
    assert abs(float(lost.float().mean()) - 0.1) < 0.015
    starts = (lost[1:] & ~lost[:-1]).sum()
    assert abs(float(lost.sum() / starts) - 4.0) < 0.5


def test_digits_round_trip():
    levels = (8, 8, 8, 5, 5, 5)
    tokens = torch.randint(0, 64000, (3, 7, 2))
    assert torch.equal(to_tokens(to_digits(tokens, levels), levels), tokens)


def test_fill_keeps_received_tokens_and_fills_all_lost():
    torch.manual_seed(0)
    model = Concealer(n_views=2, h=4, w=3, dim=32, depth=1, heads=2).eval()
    digits = to_digits(torch.randint(0, 64000, (2, 24, 2)), model.levels)
    mask = torch.rand(2, 24) < 0.5
    prev_mask = torch.ones(2, 24, dtype=torch.bool)
    for order, temp in (("confidence", 0.0), ("random", 1.0)):
        out, conf = fill(model, digits, mask, digits, prev_mask, steps=3, order=order, temperature=temp)
        assert torch.equal(out[~mask], digits[~mask])
        assert bool((conf[mask] < 0).all()) and bool((conf[~mask] == 0).all())
