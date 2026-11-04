"""EMA (exponential moving average) shadow weights, batched with ``torch._foreach_*`` ops.

Behaviour kept from the previous implementation (so results stay comparable):
  * warm-up decay ``d = min(decay, (1 + n) / (10 + n))`` where ``n`` counts updates;
  * BatchNorm running statistics (``running_mean`` / ``running_var``) and non-float buffers
    (``num_batches_tracked``) are COPIED, not averaged (averaging moment statistics is meaningless);
  * ``reset()`` re-snapshots at a phase change and restarts warm-up (negative offset);
  * ``state_dict()`` / ``load_state_dict()`` strip the ``_orig_mod.`` prefix of ``torch.compile``.

What changed: the update is two fused foreach kernels over *all* float tensors instead of a
python loop with one kernel per tensor (hundreds of launches per step), and the decay is a python
float computed from a python counter, so there is no device sync.

Pass the UNCOMPILED module (the compiled wrapper shares its parameters).
"""
from __future__ import annotations

import copy

import torch

_COMPILE_PREFIX = "_orig_mod."


def _strip_compile_prefix(state_dict: dict) -> dict:
    return {k.removeprefix(_COMPILE_PREFIX): v for k, v in state_dict.items()}


def _is_stat(key: str) -> bool:
    return "running_mean" in key or "running_var" in key


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.updates = 0
        self.shadow: dict[str, torch.Tensor] = {}
        self._snapshot(model)

    # ------------------------------------------------------------------ #
    def _snapshot(self, model: torch.nn.Module) -> None:
        self.shadow = {k: v.detach().clone() for k, v in _strip_compile_prefix(model.state_dict()).items()}
        for v in self.shadow.values():
            v.requires_grad_(False)
        self._build_lists(model)

    def _build_lists(self, model: torch.nn.Module) -> None:
        """Parallel tensor lists, built once: float tensors to average, tensors to copy."""
        live = _strip_compile_prefix(model.state_dict())
        self._avg_s, self._avg_m, self._copy_s, self._copy_m = [], [], [], []
        for k, s in self.shadow.items():
            m = live[k]
            if s.dtype.is_floating_point and not _is_stat(k):
                self._avg_s.append(s)
                self._avg_m.append(m)
            else:
                self._copy_s.append(s)
                self._copy_m.append(m)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        n = max(self.updates, 0)
        d = min(self.decay, (1.0 + n) / (10.0 + n))
        if self._avg_s:
            # shadow = d * shadow + (1 - d) * live   (two fused launches for all tensors)
            torch._foreach_mul_(self._avg_s, d)
            torch._foreach_add_(self._avg_s, [m.detach() for m in self._avg_m], alpha=1.0 - d)
        if self._copy_s:
            torch._foreach_copy_(self._copy_s, [m.detach() for m in self._copy_m])

    def state_dict(self) -> dict:
        return _strip_compile_prefix(self.shadow)

    def load_state_dict(self, state_dict: dict) -> None:
        sd = _strip_compile_prefix(state_dict)
        for k, v in self.shadow.items():
            v.copy_(sd[k])

    def reset(self, model: torch.nn.Module, warmup_floor_updates: int = 200) -> None:
        """Re-snapshot from the live model and restart warm-up (call at the phase 1 -> 2 switch)."""
        self._snapshot(model)
        self.updates = -int(warmup_floor_updates)

    @torch.no_grad()
    def apply_to(self, model: torch.nn.Module) -> None:
        """Load the shadow weights into ``model`` (compiled or not)."""
        keys = set(model.state_dict().keys())
        shadow = _strip_compile_prefix(self.shadow)
        if keys and next(iter(keys)).startswith(_COMPILE_PREFIX):
            shadow = {_COMPILE_PREFIX + k: v for k, v in shadow.items()}
        model.load_state_dict(shadow)

    # -- evaluation with the EMA weights, restoring the live weights afterwards ------------ #
    @torch.no_grad()
    def swap_in(self, model: torch.nn.Module) -> None:
        """Back up the live weights and copy the EMA weights into ``model`` in place."""
        live = _strip_compile_prefix(model.state_dict())
        self._backup = [v.detach().clone() for v in live.values()]
        torch._foreach_copy_(list(live.values()), [self.shadow[k] for k in live.keys()])

    @torch.no_grad()
    def swap_out(self, model: torch.nn.Module) -> None:
        live = _strip_compile_prefix(model.state_dict())
        torch._foreach_copy_(list(live.values()), self._backup)
        self._backup = None
