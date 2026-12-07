"""Token indices must map back to the quantised latent, and encode/decode must agree with forward."""
import torch

from lossysplat.cameras import RigConfig
from lossysplat.tokenizer import FSQ, ViewTokenizer
from lossysplat.views import pack, unpack


def test_fsq_tokens_round_trip():
    fsq = FSQ((8, 8, 8, 5, 5, 5))
    q, tokens = fsq(torch.randn(2, 6, 4, 3, generator=torch.Generator().manual_seed(0)) * 3)
    assert int(tokens.min()) >= 0 and int(tokens.max()) < fsq.codebook_size
    assert torch.allclose(fsq.lookup(tokens), q, atol=1e-6)


def test_fsq_reaches_every_level():
    fsq = FSQ((8, 5))
    z = torch.linspace(-6, 6, 400).reshape(1, 1, 400, 1).repeat(1, 2, 1, 1)
    _, tokens = fsq(z)
    digits = (tokens[..., None] // fsq.basis) % fsq.levels
    assert len(digits[..., 0].unique()) == 8 and len(digits[..., 1].unique()) == 5


def test_encode_decode_matches_forward():
    model = ViewTokenizer().eval()
    views = torch.rand(2, 5, 64, 48, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        recon, tokens = model(views)
    assert tokens.shape == (2, 2, 8, 6)
    assert torch.equal(model.encode(views), tokens)
    assert torch.allclose(model.decode(tokens), recon, atol=1e-5)


def test_pack_unpack_round_trip():
    cfg = RigConfig()
    g = torch.Generator().manual_seed(0)
    alpha = (torch.rand(1, 8, 6, generator=g) > 0.4).float()
    rgb = torch.rand(1, 8, 6, 3, generator=g) * alpha[..., None]
    depth = (cfg.radius + 200 * (torch.rand(1, 8, 6, generator=g) - 0.5)) * alpha
    back_rgb, back_depth, back_alpha = unpack(pack(rgb, depth, alpha, cfg), cfg)
    assert torch.allclose(back_rgb, rgb, atol=1e-5)
    assert torch.allclose(back_depth, depth, atol=1e-2)
    assert torch.equal(back_alpha, alpha)
