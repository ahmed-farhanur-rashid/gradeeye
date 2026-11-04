"""GPU data augmentation on raw-pixel batches, applied BEFORE normalisation.

Input of every function: float tensors on the augmentation device
    rgb   (B, 3, H, W)  raw pixel scale [0, 255]
    masks (B, K, H, W)  [0, 1]   or None      (K = 1 for 4ch, 4 for 7ch)

* GEOMETRIC ops (rotation, flips, mild zoom, translation) are ONE batched
  ``affine_grid`` + ``grid_sample`` applied to the channel-concatenation [rgb | masks]: masks move with
  the image by construction, with the exact same transform and bilinear interpolation.
* PHOTOMETRIC ops (per-channel gain, brightness, contrast, gamma, saturation, mild blur) touch the RGB
  channels ONLY and run on the raw [0, 255] scale. (An old project note recorded that blur/erasing on
  *normalised* tensors cost 0.16 QWK on Messidor-2; on raw pixels the operations mean what they say.)
  Masks are left photometrically untouched.
* The retina disc stays on a black background: photometric results are multiplied by the "valid"
  (non-black) pixel mask, so contrast/gamma cannot paint the background grey.
* Reproducible: all randomness comes from a ``torch.Generator`` seeded per run.

Replaces ``camera_color_jitter`` (per-channel gain + gamma, formerly on normalised tensors) by the
``channel_gain_std`` + ``gamma`` photometric ops here, now at raw pixel scale.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEFAULT_AUG = {
    "enabled": True,
    "rotate_deg": 180.0,          # +-180 covers the full circle (fundus images have no canonical orientation)
    "flip_h": True,
    "flip_v": True,
    "zoom": [0.95, 1.05],         # mild (old "light" setting)
    "translate": 0.03,            # fraction of image size
    "channel_gain_std": 0.08,     # per-channel multiplicative gain (old camera_color_jitter)
    "brightness": 0.10,
    "contrast": 0.10,
    "gamma": [0.85, 1.15],
    "saturation": 0.10,
    "blur_p": 0.20,
    "blur_sigma": [0.3, 1.0],
}


class GPUAugment:
    def __init__(self, cfg: dict | None, device: str | torch.device, seed: int):
        self.cfg = {**DEFAULT_AUG, **(cfg or {})}
        self.device = torch.device(device)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed))

    # -- random helpers ------------------------------------------------------------ #
    def _u(self, shape, lo: float, hi: float) -> torch.Tensor:
        return torch.rand(shape, generator=self.gen, device=self.device) * (hi - lo) + lo

    def _n(self, shape) -> torch.Tensor:
        return torch.randn(shape, generator=self.gen, device=self.device)

    # -- geometric ------------------------------------------------------------------ #
    def _theta(self, b: int) -> torch.Tensor:
        c = self.cfg
        ang = self._u((b,), -c["rotate_deg"], c["rotate_deg"]) * (math.pi / 180.0)
        fx = torch.where(self._u((b,), 0, 1) < 0.5, -1.0, 1.0) if c["flip_h"] else torch.ones(b, device=self.device)
        fy = torch.where(self._u((b,), 0, 1) < 0.5, -1.0, 1.0) if c["flip_v"] else torch.ones(b, device=self.device)
        z = self._u((b,), float(c["zoom"][0]), float(c["zoom"][1]))
        cos, sin = torch.cos(ang), torch.sin(ang)
        # output->input map: A = R(angle) @ diag(fx, fy) / zoom
        theta = torch.zeros(b, 2, 3, device=self.device)
        theta[:, 0, 0] = cos * fx / z
        theta[:, 0, 1] = -sin * fy / z
        theta[:, 1, 0] = sin * fx / z
        theta[:, 1, 1] = cos * fy / z
        t = float(c["translate"]) * 2.0                       # fraction of size -> normalised [-1,1] units
        theta[:, 0, 2] = self._u((b,), -t, t)
        theta[:, 1, 2] = self._u((b,), -t, t)
        return theta

    def geometric(self, rgb: torch.Tensor, masks: torch.Tensor | None):
        x = rgb if masks is None else torch.cat([rgb, masks], dim=1)
        grid = F.affine_grid(self._theta(x.shape[0]), list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        return x[:, :3], (None if masks is None else x[:, 3:])

    # -- photometric (RGB only, raw scale) ------------------------------------------ #
    def photometric(self, rgb: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        b = rgb.shape[0]
        valid = (rgb.sum(1, keepdim=True) > 1.0).to(rgb.dtype)             # retina disc (non-black)
        x = rgb
        if c["channel_gain_std"] > 0:
            x = x * (1.0 + self._n((b, 3, 1, 1)) * c["channel_gain_std"])
        if c["brightness"] > 0:
            x = x * self._u((b, 1, 1, 1), 1 - c["brightness"], 1 + c["brightness"])
        if c["contrast"] > 0:
            n_valid = (valid.sum((1, 2, 3), keepdim=True) * 3.0).clamp(min=1.0)
            mean = (x * valid).sum((1, 2, 3), keepdim=True) / n_valid
            x = (x - mean) * self._u((b, 1, 1, 1), 1 - c["contrast"], 1 + c["contrast"]) + mean
        if c["gamma"] and (c["gamma"][0] != 1.0 or c["gamma"][1] != 1.0):
            g = self._u((b, 1, 1, 1), float(c["gamma"][0]), float(c["gamma"][1]))
            x = 255.0 * (x.clamp(0.0, 255.0) / 255.0).pow(g)
        if c["saturation"] > 0:
            gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
            s = self._u((b, 1, 1, 1), 1 - c["saturation"], 1 + c["saturation"])
            x = gray + s * (x - gray)
        if c["blur_p"] > 0:
            x = self._blur(x, valid)
        return (x * valid).clamp(0.0, 255.0)

    def _blur(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Per-sample Gaussian blur (5 taps). Non-selected samples get sigma=0.05, i.e. a delta kernel."""
        b, ch, h, w = x.shape
        c = self.cfg
        sel = self._u((b,), 0, 1) < c["blur_p"]
        sigma = torch.where(sel, self._u((b,), float(c["blur_sigma"][0]), float(c["blur_sigma"][1])),
                            torch.full((b,), 0.05, device=self.device))
        j = torch.arange(-2, 3, device=self.device, dtype=x.dtype)
        k = torch.exp(-(j[None, :] ** 2) / (2.0 * sigma[:, None] ** 2))
        k = k / k.sum(1, keepdim=True)                                       # (B, 5)
        k = k.repeat_interleave(ch, dim=0)                                   # (B*C, 5)
        xx = x.reshape(1, b * ch, h, w)
        xx = F.pad(xx, (0, 0, 2, 2), mode="reflect")
        xx = F.conv2d(xx, k.view(b * ch, 1, 5, 1), groups=b * ch)
        xx = F.pad(xx, (2, 2, 0, 0), mode="reflect")
        xx = F.conv2d(xx, k.view(b * ch, 1, 1, 5), groups=b * ch)
        return xx.reshape(b, ch, h, w)

    # -- full pipeline -------------------------------------------------------------- #
    @torch.no_grad()
    def __call__(self, rgb: torch.Tensor, masks: torch.Tensor | None = None):
        if not self.cfg["enabled"]:
            return rgb, masks
        rgb, masks = self.geometric(rgb, masks)
        rgb = self.photometric(rgb)
        return rgb, masks


# --------------------------------------------------------------------------- #
# batch assembly (shared by train and eval so they cannot drift)
# --------------------------------------------------------------------------- #
def rgb_u8_to_float(rgb_u8_nhwc: torch.Tensor) -> torch.Tensor:
    """(B, H, W, 3) uint8 -> (B, 3, H, W) float32 on the raw [0, 255] scale (a channels-last view)."""
    return rgb_u8_nhwc.permute(0, 3, 1, 2).float()


def masks_u8_to_float(masks_u8: torch.Tensor | None, size: int) -> torch.Tensor | None:
    """(B, K, Hm, Wm) uint8 -> (B, K, size, size) float32 in [0, 1] (bilinear if Hm != size)."""
    if masks_u8 is None:
        return None
    m = masks_u8.float() / 255.0
    if m.shape[-1] != size or m.shape[-2] != size:
        m = F.interpolate(m, size=(size, size), mode="bilinear", align_corners=False)
    return m


def normalize_and_concat(rgb255: torch.Tensor, masks: torch.Tensor | None) -> torch.Tensor:
    """ImageNet-normalise RGB, append masks unchanged ([0, 1])."""
    mean = torch.tensor(IMAGENET_MEAN, device=rgb255.device, dtype=rgb255.dtype).view(1, 3, 1, 1) * 255.0
    std = torch.tensor(IMAGENET_STD, device=rgb255.device, dtype=rgb255.dtype).view(1, 3, 1, 1) * 255.0
    x = (rgb255 - mean) / std
    return x if masks is None else torch.cat([x, masks.to(x.dtype)], dim=1)


def resize_batch(x: torch.Tensor, size: int | None) -> torch.Tensor:
    """Resolution override (flag, default off)."""
    if size is None or (x.shape[-1] == size and x.shape[-2] == size):
        return x
    return F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)


def mixup_batch(x: torch.Tensor, y: torch.Tensor, alpha: float, rng: np.random.Generator):
    """Whole-batch MixUp (flag, default OFF). Returns (x_mix, y_a, y_b, lam); lam is a python float."""
    lam = float(rng.beta(alpha, alpha))
    perm = torch.as_tensor(rng.permutation(x.shape[0]), device=x.device)
    return lam * x + (1.0 - lam) * x[perm], y, y[perm], lam

