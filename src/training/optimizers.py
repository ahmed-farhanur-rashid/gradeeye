"""Optimiser construction and the LR schedule.

* fused AdamW (CUDA) with NO weight decay on norm weights / biases / any 1-D parameter and on the
  backbone's own ``no_weight_decay()`` set (pos-embeds, cls token, ...).
* Phase 1: head parameters only. Phase 2: head + backbone, optional layer-wise LR decay (flag, default off).
* LR schedule is a python-float function of the step (linear warm-up from 0.1x, then cosine); it is
  written into ``group['lr'] = lr_base * lr_scale * factor`` so no tensor/sync is involved.
"""
from __future__ import annotations

import math

import torch


def lr_factor(step: int, warmup: int, total: int, start_factor: float = 0.1, min_frac: float = 0.0) -> float:
    """step is 0-based within the phase."""
    if warmup > 0 and step < warmup:
        return start_factor + (1.0 - start_factor) * step / warmup
    prog = (step - warmup) / max(total - warmup, 1)
    prog = min(max(prog, 0.0), 1.0)
    return min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * prog))


def _is_no_decay(name: str, p: torch.Tensor, nwd: set[str]) -> bool:
    return p.ndim <= 1 or name.endswith(".bias") or name in nwd


def _two_groups(named, wd: float, nwd: set[str], lr_base: float, tag: str) -> list[dict]:
    decay, no_decay = [], []
    for n, p in named:
        if not p.requires_grad:
            continue
        (no_decay if _is_no_decay(n, p, nwd) else decay).append(p)
    out = []
    if decay:
        out.append({"params": decay, "weight_decay": wd, "lr_base": lr_base, "lr_scale": 1.0, "tag": tag})
    if no_decay:
        out.append({"params": no_decay, "weight_decay": 0.0, "lr_base": lr_base, "lr_scale": 1.0, "tag": tag})
    return out


def build_optimizer(model, phase: int, *, head_lr: float, backbone_lr: float, weight_decay: float,
                    layer_decay: float | None = None, fused: bool = True):
    """Return (optimizer, param_groups). ``phase`` 1: head only; 2: head + backbone."""
    nwd_bb = set()
    if hasattr(model.backbone, "no_weight_decay"):
        try:
            nwd_bb = set(model.backbone.no_weight_decay())
        except Exception:  # noqa: BLE001
            nwd_bb = set()
    groups = _two_groups(model.head.named_parameters(), weight_decay, set(), head_lr, "head")
    if phase == 2:
        if layer_decay:
            from timm.optim import param_groups_layer_decay     # UNVERIFIED against timm 1.0.30 by a run
            for g in param_groups_layer_decay(model.backbone, weight_decay=weight_decay,
                                              no_weight_decay_list=sorted(nwd_bb), layer_decay=layer_decay):
                g["lr_base"] = backbone_lr
                g["lr_scale"] = g.get("lr_scale", 1.0)
                g["tag"] = "backbone"
                groups.append(g)
        else:
            groups += _two_groups(model.backbone.named_parameters(), weight_decay, nwd_bb, backbone_lr, "backbone")
    use_fused = bool(fused) and torch.cuda.is_available() and next(model.parameters()).is_cuda
    opt = torch.optim.AdamW(groups, lr=head_lr, betas=(0.9, 0.999), fused=use_fused)
    for g in opt.param_groups:
        g.setdefault("lr_scale", 1.0)
    return opt, opt.param_groups


def set_lr(opt, factor: float) -> tuple[float, float]:
    """Apply the schedule factor; returns (head_lr, max backbone_lr) as python floats for logging."""
    head, bb = 0.0, 0.0
    for g in opt.param_groups:
        g["lr"] = g["lr_base"] * g.get("lr_scale", 1.0) * factor
        if g.get("tag") == "head":
            head = g["lr"]
        else:
            bb = max(bb, g["lr"])
    return head, bb

