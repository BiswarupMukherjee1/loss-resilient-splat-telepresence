"""The receiving end: tokens -> views -> Gaussians -> images at the evaluation viewpoints, and their scores."""
import torch
import torch.nn.functional as F

from . import pipeline
from .metrics import foreground_region, psnr, ssim
from .views import unpack
from .zbuffer import composite, render_points

PATCH = 8  # pixels per token side


class Receiver:
    def __init__(self, tokenizer, cfg, capture_cams, eval_cams, lpips=None):
        self.tokenizer, self.cfg = tokenizer, cfg
        self.capture_cams, self.eval_cams, self.lpips = capture_cams, eval_cams, lpips

    @torch.no_grad()
    def decode(self, tokens):
        """Tokens (K, 2, h, w) -> views (K, 5, H, W)."""
        views = self.tokenizer.decode(tokens.long())
        views[:, 3] = views[:, 3].clamp(0, 1)
        return views

    def gaussians(self, views, dropped=None):
        """Lift decoded views to Gaussians. `dropped` (K, h, w) bool: blocks whose pixels carry no data."""
        rgb, depth, alpha = unpack(views, self.cfg)
        if dropped is not None:
            keep = 1.0 - F.interpolate(dropped[:, None].float(), scale_factor=PATCH, mode="nearest")[:, 0]
            alpha = alpha * keep
        return pipeline.reconstruct(rgb, depth, alpha, self.capture_cams)

    def render(self, gaussians, extra=None):
        """Images (V, H, W, 3) at the evaluation cameras, and the composited `extra` channel if given."""
        imgs, extras = [], []
        for cam in self.eval_cams:
            out = pipeline.render_gaussians(gaussians.means, gaussians.covs, gaussians.colors,
                                            gaussians.opacities, cam, extra=extra)
            imgs.append(out[0].clamp(0, 1))
            if extra is not None:
                extras.append(out[3])
        return (torch.stack(imgs), torch.stack(extras)) if extra is not None else torch.stack(imgs)

    def frame_images(self, tokens, dropped=None):
        return self.render(self.gaussians(self.decode(tokens), dropped))

    def reference(self, xyz, rgb):
        """Renders of the full point cloud at the evaluation cameras: images (V, H, W, 3), alpha (V, H, W)."""
        imgs, alphas = [], []
        for cam in self.eval_cams:
            c, _, a = render_points(xyz, rgb, cam)
            imgs.append(composite(c, a))
            alphas.append(a)
        return torch.stack(imgs), torch.stack(alphas)

    def score(self, imgs, ref_imgs, ref_alpha, with_lpips=True):
        """Mean over evaluation views of PSNR, person-region PSNR, SSIM and LPIPS."""
        rows = []
        for img, ref, ra in zip(imgs, ref_imgs, ref_alpha):
            row = {"psnr": psnr(img, ref), "psnr_fg": psnr(img, ref, foreground_region(ra, ra)),
                   "ssim": ssim(img, ref)}
            if with_lpips and self.lpips is not None:
                row["lpips"] = self.lpips(img, ref)
            rows.append(row)
        return pipeline.mean_scores(rows)
