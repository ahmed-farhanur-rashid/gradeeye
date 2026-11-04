"""
CORN loss (conditional training scheme) - vectorised and free of host syncs.

Each of the K = num_classes-1 binary sub-problems k ("is y > k ?") is trained only on the
samples that "survived" the previous thresholds (y >= k): that conditioning is what makes
CORN's rank-consistency structural. Chosen over CORAL (CORN needs no soft consistency penalty).

Semantics are identical to the previous per-threshold python loop (same per-threshold weighted
mean ``sum(w*bce)/sum(w)`` with ``clamp(min=1)`` on the weight sum, same average over the
thresholds that have at least one eligible sample), but there is no ``if mask.sum() == 0`` branch,
so no ``.item()``/device sync per step and the function is ``torch.compile`` friendly.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _as_weight_table(per_threshold_weights, device, dtype) -> torch.Tensor:
    """Accept a (K, 2) tensor/array or a list of K [w_neg, w_pos] arrays."""
    if isinstance(per_threshold_weights, torch.Tensor):
        return per_threshold_weights.to(device=device, dtype=dtype)
    return torch.as_tensor(np.stack([np.asarray(w, dtype=np.float64) for w in per_threshold_weights]),
                           device=device, dtype=dtype)


def corn_loss(logits: torch.Tensor, labels: torch.Tensor, num_classes: int,
              per_threshold_weights=None) -> torch.Tensor:
    """
    logits: (B, K) raw CORN logits, K = num_classes - 1.
    labels: (B,) ordinal class indices in [0, num_classes-1].
    per_threshold_weights: None (plain CORN) or K [w_negative, w_positive] pairs (list of arrays or a
        (K, 2) tensor) from ``class_weights.compute_corn_per_threshold_weights`` - weights are applied
        per threshold on that threshold's eligible subset.
    Returns a scalar tensor.
    """
    k_total = num_classes - 1
    if logits.shape[1] != k_total:
        raise ValueError(f"logits must have {k_total} columns for {num_classes} classes, got {logits.shape[1]}")
    logits = logits.float()
    labels = labels.long()
    ks = torch.arange(k_total, device=labels.device)
    eligible = (labels[:, None] >= ks[None, :]).to(logits.dtype)          # (B, K)  y >= k
    target = (labels[:, None] > ks[None, :]).to(logits.dtype)             # (B, K)  y >  k
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")

    if per_threshold_weights is None:
        per_k = (bce * eligible).sum(0) / eligible.sum(0).clamp(min=1.0)
    else:
        table = _as_weight_table(per_threshold_weights, logits.device, logits.dtype)   # (K, 2)
        w = torch.where(target > 0, table[:, 1][None, :], table[:, 0][None, :]) * eligible
        per_k = (bce * w).sum(0) / w.sum(0).clamp(min=1.0)

    valid = (eligible.sum(0) > 0).to(logits.dtype)
    return (per_k * valid).sum() / valid.sum().clamp(min=1.0)


def corn_loss_mixup(logits, labels_a, labels_b, lam: float, num_classes: int, per_threshold_weights=None):
    """MixUp combination ``lam * L(a) + (1 - lam) * L(b)`` (used only when mixup is switched on)."""
    la = corn_loss(logits, labels_a, num_classes, per_threshold_weights)
    if lam >= 1.0:
        return la
    lb = corn_loss(logits, labels_b, num_classes, per_threshold_weights)
    return lam * la + (1.0 - lam) * lb
