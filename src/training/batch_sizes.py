"""Micro-batch / gradient accumulation / learning-rate recipe.

``tools/find_batch_size.py`` writes ``batch_sizes.json`` (largest micro-batch per arch that fits in VRAM
with ~10 % margin, bf16, compile on). Training reads it here. Every arch is trained at the SAME
effective batch (default 64) via gradient accumulation, and its LRs are the old per-arch recipe
square-root-scaled from the old reference batch to the effective batch::

    lr_new = lr_old * sqrt(effective_batch / reference_batch)

Old recipe (read from the archived per-arch yamls): convnext 1.22e-4 head / 1.22e-5 backbone @ 24,
deit3 5e-5 / 5e-6 @ 16, maxvit 1.22e-4 / 1.22e-5 @ 8. Phase-1 head LR (1e-3) was already defined at batch 64.
No hyper-parameter search.
"""
from __future__ import annotations

import math
from pathlib import Path

from src.common.fileio import read_json


def largest_divisor_leq(n: int, cap: int) -> int:
    """Largest divisor of n that is <= cap (so micro * accum == effective exactly)."""
    for d in range(min(n, max(cap, 1)), 0, -1):
        if n % d == 0:
            return d
    return 1


def scaled_lrs(recipe: dict, effective_batch: int) -> dict:
    ref = float(recipe["reference_batch"])
    s = math.sqrt(effective_batch / ref)
    return {"head_lr": float(recipe["head_lr"]) * s, "backbone_lr": float(recipe["backbone_lr"]) * s,
            "scale": s, "reference_batch": ref, "old_head_lr": float(recipe["head_lr"]),
            "old_backbone_lr": float(recipe["backbone_lr"])}


def resolve_batch(cfg: dict, arch: str) -> dict:
    """Return {"micro", "accum", "effective", "eval_micro", "source"} for ``arch``.

    Priority: ``cfg["batch"]["micro_batch"]`` (explicit override, used by smoke/tests) >
    ``batch_sizes.json``. A missing file is an error (no silent guessing).
    """
    eff = int(cfg["optim"]["effective_batch"])
    b = cfg.get("batch", {}) or {}
    if b.get("micro_batch"):
        micro = int(b["micro_batch"])
        src = "cfg.batch.micro_batch"
    else:
        path = Path(b.get("file", "batch_sizes.json"))
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run `python tools/find_batch_size.py` first "
                                    "(or pass --set batch.micro_batch=N for a smoke test)")
        data = read_json(path)
        try:
            micro = int(data["archs"][arch]["micro_batch"])
        except KeyError as e:
            raise KeyError(f"{path} has no entry for arch {arch!r}") from e
        src = str(path)
    if eff % micro != 0:
        raise ValueError(f"effective batch {eff} is not a multiple of micro batch {micro} for {arch}")
    return {"micro": micro, "accum": eff // micro, "effective": eff,
            "eval_micro": int(b.get("eval_micro_batch") or min(2 * micro, 128)), "source": src}


def recipe_table(arch_recipes: dict[str, dict], batch_info: dict[str, dict], effective_batch: int) -> str:
    """Markdown table for the methodology doc (printed by tools/find_batch_size.py)."""
    lines = ["| arch | micro | accum | eff. batch | head LR (old @ref) | head LR (scaled) | backbone LR (old) | backbone LR (scaled) | scale |",
             "|---|---:|---:|---:|---|---|---|---|---:|"]
    for arch, rec in arch_recipes.items():
        s = scaled_lrs(rec, effective_batch)
        bi = batch_info.get(arch, {})
        lines.append(f"| {arch} | {bi.get('micro', '?')} | {bi.get('accum', '?')} | {effective_batch} | "
                     f"{s['old_head_lr']:.3g} @ {int(s['reference_batch'])} | {s['head_lr']:.3g} | "
                     f"{s['old_backbone_lr']:.3g} | {s['backbone_lr']:.3g} | {s['scale']:.3f} |")
    return "\n".join(lines)

