"""View tokeniser: a convolutional autoencoder with finite scalar quantisation (FSQ).

A view is coded by two independent branches so that appearance and geometry travel as separate tokens:
    appearance  RGB over white (3 channels)   -> one token per 8 x 8 pixel block
    geometry    alpha and depth (2 channels)  -> one token per 8 x 8 pixel block
A 256 x 192 view becomes 2 x 32 x 24 tokens. With the default levels a token takes one of 64,000 values
(about 16 bits).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FSQ(nn.Module):
    """Finite scalar quantisation (Mentzer et al., 2023): each latent channel is bounded and rounded to
    a fixed number of levels; the token is the mixed-radix index of the rounded channels."""

    def __init__(self, levels=(8, 8, 8, 5, 5, 5)):
        super().__init__()
        lv = torch.tensor(levels)
        self.register_buffer("levels", lv, persistent=False)
        self.register_buffer("basis", torch.cumprod(torch.cat([torch.ones(1, dtype=torch.long), lv[:-1]]), 0),
                             persistent=False)
        self.dim, self.codebook_size = len(levels), int(math.prod(levels))

    def _bound(self, z):
        half = (self.levels - 1) * (1 - 1e-3) / 2
        offset = torch.where(self.levels % 2 == 0, 0.5, 0.0)
        shift = torch.atanh(offset / half)
        return torch.tanh(z + shift) * half - offset

    def forward(self, z):
        """z (B, dim, h, w) -> quantised latent in [-1, 1] (straight-through) and tokens (B, h, w)."""
        z = z.permute(0, 2, 3, 1)
        bounded = self._bound(z)
        rounded = bounded + (torch.round(bounded) - bounded).detach()
        half_width = self.levels // 2
        tokens = ((rounded + half_width).round().long() * self.basis).sum(-1)
        return (rounded / half_width).permute(0, 3, 1, 2), tokens

    def lookup(self, tokens):
        """Tokens (B, h, w) -> quantised latent (B, dim, h, w)."""
        digits = (tokens[..., None] // self.basis) % self.levels
        half_width = self.levels // 2
        return ((digits - half_width).float() / half_width).permute(0, 3, 1, 2)


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2, self.conv2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return self.skip(x) + h


class Encoder(nn.Module):
    """Pixel-unshuffle by 2, then residual stages at 1/2, 1/4 and 1/8 resolution."""

    def __init__(self, cin, cout, widths=(64, 128, 256), blocks=(1, 2, 2)):
        super().__init__()
        layers, c = [nn.PixelUnshuffle(2), nn.Conv2d(4 * cin, widths[0], 3, padding=1)], widths[0]
        for i, (w, n) in enumerate(zip(widths, blocks)):
            layers += [ResBlock(c if b == 0 else w, w) for b in range(n)]
            c = w
            if i < len(widths) - 1:
                layers.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
        layers += [nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, cout, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    """Mirror of the encoder; the last stage works at 1/2 resolution and a pixel shuffle restores full size."""

    def __init__(self, cin, cout, widths=(256, 128, 64), blocks=(2, 2, 1)):
        super().__init__()
        layers, c = [nn.Conv2d(cin, widths[0], 3, padding=1)], widths[0]
        for i, (w, n) in enumerate(zip(widths, blocks)):
            layers += [ResBlock(c if b == 0 else w, w) for b in range(n)]
            c = w
            if i < len(widths) - 1:
                layers += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c, c, 3, padding=1)]
        layers += [nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 4 * 16, 3, padding=1), nn.PixelShuffle(2),
                   nn.SiLU(), nn.Conv2d(16, cout, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class Branch(nn.Module):
    """Encoder, quantiser and decoder for one group of channels."""

    def __init__(self, channels, levels):
        super().__init__()
        self.fsq = FSQ(levels)
        self.encoder, self.decoder = Encoder(channels, self.fsq.dim), Decoder(self.fsq.dim, channels)

    def forward(self, x):
        q, tokens = self.fsq(self.encoder(x))
        return self.decoder(q), tokens

    def decode(self, tokens):
        return self.decoder(self.fsq.lookup(tokens))


class ViewTokenizer(nn.Module):
    """Views (B, 5, H, W) <-> tokens (B, 2, H / 8, W / 8); index 0 is appearance, index 1 geometry."""

    def __init__(self, levels=(8, 8, 8, 5, 5, 5)):
        super().__init__()
        self.appearance, self.geometry = Branch(3, levels), Branch(2, levels)
        self.codebook_size = self.appearance.fsq.codebook_size

    def forward(self, views):
        """Reconstruction (B, 5, H, W) and tokens, for training."""
        rgb, ta = self.appearance(views[:, :3] * 2 - 1)
        geo, tg = self.geometry(self._geometry_in(views))
        return self._assemble(rgb, geo), torch.stack([ta, tg], dim=1)

    @staticmethod
    def _geometry_in(views):
        return torch.cat([views[:, 3:4] * 2 - 1, views[:, 4:5]], dim=1)

    @staticmethod
    def _assemble(rgb, geo):
        return torch.cat([(rgb + 1) / 2, (geo[:, :1] + 1) / 2, geo[:, 1:]], dim=1)

    @torch.no_grad()
    def encode(self, views):
        _, ta = self.appearance.fsq(self.appearance.encoder(views[:, :3] * 2 - 1))
        _, tg = self.geometry.fsq(self.geometry.encoder(self._geometry_in(views)))
        return torch.stack([ta, tg], dim=1)

    @torch.no_grad()
    def decode(self, tokens):
        return self._assemble(self.appearance.decode(tokens[:, 0]), self.geometry.decode(tokens[:, 1]))
