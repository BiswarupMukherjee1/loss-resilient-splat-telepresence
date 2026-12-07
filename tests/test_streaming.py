"""Receivers must never show a token that was lost, except by copying it from an earlier received frame."""
import torch

from lossysplat.concealer import Concealer
from lossysplat.streaming import receive


def _stream(n_frames=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(1, 64000, (n_frames, 2, 2, 4, 3), generator=g)
    lost = torch.rand(n_frames, 2, 4, 3, generator=g) < 0.4
    lost[0, 0] = True
    return tokens, lost, torch.zeros(2, 4, 3, dtype=torch.long)


def test_hole_shows_blank_where_lost():
    tokens, lost, blank = _stream()
    shown, dropped, _, _ = receive(tokens, lost, "hole", blank)
    assert torch.equal(dropped, lost)
    assert bool((shown.permute(0, 1, 3, 4, 2)[lost] == 0).all())
    assert torch.equal(shown.permute(0, 1, 3, 4, 2)[~lost], tokens.permute(0, 1, 3, 4, 2)[~lost])


def test_copy_uses_only_the_last_received_token():
    tokens, lost, blank = _stream()
    shown, dropped, _, _ = receive(tokens, lost, "copy", blank)
    last = torch.zeros_like(tokens[0])
    known = torch.zeros_like(lost[0])
    for f in range(tokens.shape[0]):
        expect = torch.where(lost[f][:, None], torch.where(known[:, None], last, blank[None]), tokens[f])
        assert torch.equal(shown[f], expect)
        assert torch.equal(dropped[f], lost[f] & ~known)
        last = torch.where(lost[f][:, None], last, tokens[f])
        known = known | ~lost[f]


def test_concealer_keeps_received_tokens():
    torch.manual_seed(0)
    model = Concealer(n_views=2, h=4, w=3, dim=32, depth=1, heads=2).eval()
    tokens, lost, blank = _stream()
    shown, dropped, conf, _ = receive(tokens, lost, "concealer", blank, model=model, steps=2)
    assert not dropped.any()
    keep = (~lost)[:, :, None].expand_as(tokens)
    assert torch.equal(shown[keep], tokens[keep])
    assert bool((conf[lost] < 0).all())
