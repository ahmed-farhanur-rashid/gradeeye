"""Grading model: pretrained timm backbone -> global pool -> small projection head -> 4 CORN logits.

No CBAM, no GroupNorm swap, no SwinV2 (all removed).

Input channels (3 / 4 / 7) and STEM ADAPTATION
----------------------------------------------
The backbone is created with ``in_chans=3`` so the pretrained RGB stem is loaded unchanged.
For ``in_chans > 3`` the first 3-input convolution is *extended in place*:

  * weight[:, :3]  = the pretrained RGB weights, copied exactly (timm's built-in adaptation
                     would instead repeat-and-rescale them, changing the RGB response);
  * weight[:, 3:]  = 0  (``extra_chan_init="zero"``, default) or N(0, 1e-3^2) ("small").

With the default zero init the network is functionally identical to the pretrained RGB network
at step 0 whatever the mask channels contain, so any change in accuracy is caused by what the
extra channels *teach* the network, not by a different starting point. Extra weights still get
non-zero gradients (their inputs are non-zero), so they learn.
Masks arrive in [0, 1]; RGB arrives ImageNet-normalised.

Freezing (phase 1)
------------------
``set_backbone_frozen(True)`` sets ``requires_grad=False`` on EVERY backbone parameter (norm
layers included) and keeps the whole backbone in eval mode even after ``model.train()`` (so norm
statistics / dropout / stochastic depth cannot change). The head stays trainable. Phase 2
(``set_backbone_frozen(False)``) restores everything.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

NUM_THRESHOLDS = 4          # 5 ICDR classes -> 4 CORN logits


@dataclass(frozen=True)
class ArchSpec:
    timm_name: str
    channels_last: bool = False
    accepts_img_size: bool = False   # create_model(img_size=...) is valid (ViT / MaxViT; not ConvNeXt)
    pass_img_size: bool = False      # ... and timm needs it even at the native size (DeiT)
    native_size: int = 384


# Same timm names as the previous pipeline (so pretrained tags resolve identically).
ARCHS: dict[str, ArchSpec] = {
    "convnext_tiny": ArchSpec("convnext_tiny", channels_last=True),
    "convnext_small": ArchSpec("convnext_small.fb_in22k_ft_in1k", channels_last=True),
    "deit3_small_patch16_384": ArchSpec("deit3_small_patch16_384.fb_in1k", accepts_img_size=True, pass_img_size=True),
    "maxvit_tiny_tf_384": ArchSpec("maxvit_tiny_tf_384", accepts_img_size=True),
}


def get_arch(arch: str) -> ArchSpec:
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}; supported: {sorted(ARCHS)}")
    return ARCHS[arch]


def adapt_stem(backbone: nn.Module, in_chans: int, mode: str = "zero", std: float = 1e-3) -> str:
    """Extend the first 3-input Conv2d to ``in_chans`` inputs (see module docstring).

    Works in place on the module's ``weight`` (so Conv2d subclasses with special padding, e.g.
    timm's ``Conv2dSame`` in MaxViT, keep their behaviour). Returns the stem module's name.
    """
    if in_chans < 3:
        raise ValueError("in_chans must be >= 3")
    stem_name, stem = None, None
    for name, mod in backbone.named_modules():
        if isinstance(mod, nn.Conv2d) and mod.in_channels == 3:
            stem_name, stem = name, mod
            break
    if stem is None:
        raise RuntimeError("no 3-input Conv2d found to adapt")
    if in_chans == 3:
        return stem_name
    if stem.groups != 1:
        raise RuntimeError(f"stem {stem_name} is grouped; cannot adapt")
    w = stem.weight.data
    new = torch.zeros(w.shape[0], in_chans, *w.shape[2:], dtype=w.dtype, device=w.device)
    new[:, :3] = w
    if mode == "small":
        new[:, 3:].normal_(0.0, std)
    elif mode != "zero":
        raise ValueError(f"extra_chan_init must be 'zero' or 'small', got {mode!r}")
    stem.weight = nn.Parameter(new)
    stem.in_channels = in_chans
    return stem_name


class GradingModel(nn.Module):
    def __init__(self, arch: str, in_chans: int = 3, pretrained: bool = True, img_size: int = 384,
                 hidden_dim: int = 512, dropout: float = 0.4, num_thresholds: int = NUM_THRESHOLDS,
                 extra_chan_init: str = "zero", backbone: nn.Module | None = None):
        super().__init__()
        spec = get_arch(arch)
        self.arch, self.in_chans, self.img_size = arch, in_chans, img_size
        if backbone is None:
            import timm  # lazy: keep `import src.models.grader` cheap

            kwargs = dict(pretrained=pretrained, num_classes=0, global_pool="avg")
            if spec.accepts_img_size and (spec.pass_img_size or img_size != spec.native_size):
                kwargs["img_size"] = (img_size, img_size)       # non-native sizes for ViT/MaxViT: UNVERIFIED by a run
            self.backbone = timm.create_model(spec.timm_name, **kwargs)
        else:
            self.backbone = backbone
        self.stem_name = adapt_stem(self.backbone, in_chans, extra_chan_init)
        feat = int(self.backbone.num_features)
        self.head = nn.Sequential(                      # the old "regularisation funnel", minus the GAP (timm pools)
            nn.BatchNorm1d(feat),
            nn.Dropout(dropout),
            nn.Linear(feat, hidden_dim),
            nn.Mish(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_thresholds),
        )
        self.backbone_frozen = False
        self.channels_last = spec.channels_last

    # ------------------------------------------------------------------ #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))              # (B, 4) raw CORN logits

    def set_backbone_frozen(self, frozen: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = not frozen
        self.backbone_frozen = frozen
        self.train(self.training)                       # re-apply the mode rules

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.backbone_frozen:
            self.backbone.eval()                        # norm layers (and dropout) stay in eval mode
        return self

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]


def build_model(arch: str, model_cfg: dict, in_chans: int) -> GradingModel:
    """``model_cfg``: pretrained, img_size, head_hidden_dim, dropout, extra_chan_init."""
    return GradingModel(arch=arch, in_chans=in_chans, pretrained=bool(model_cfg.get("pretrained", True)),
                        img_size=int(model_cfg.get("img_size", 384)),
                        hidden_dim=int(model_cfg["head_hidden_dim"]), dropout=float(model_cfg["dropout"]),
                        extra_chan_init=model_cfg.get("extra_chan_init", "zero"))
