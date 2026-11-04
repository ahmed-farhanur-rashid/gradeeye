"""YAML config loading with deep-merge and ``--set a.b.c=value`` overrides.

Every script in ``scripts/`` is "argparse + YAML": the YAML holds all defaults,
argparse holds the few per-invocation switches, and ``--set key=value`` can
override any YAML leaf without editing files.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import yaml


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return {} if data is None else data


def deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict: ``override`` wins on scalars, dicts merge key-wise."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    """``set_dotted(cfg, "optim.eff_batch", 64)`` creates intermediate dicts."""
    keys = dotted.split(".")
    cur = cfg
    for k in keys[:-1]:
        nxt = cur.get(k)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[k] = nxt
        cur = nxt
    cur[keys[-1]] = value


def parse_overrides(items: Iterable[str] | None) -> dict:
    """Parse ``["a.b=1", "c=[1,2]", "d=null"]`` -> nested dict.

    Values go through ``yaml.safe_load`` so ``true``, ``1e-4``, ``null`` and
    lists behave like in a YAML file.
    """
    out: dict = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        key, raw = item.split("=", 1)
        set_dotted(out, key.strip(), yaml.safe_load(raw))
    return out


def load_config(path: str | Path | None, *, defaults: dict | None = None,
                overrides: Iterable[str] | None = None) -> dict:
    cfg = copy.deepcopy(defaults) if defaults else {}
    if path:
        cfg = deep_merge(cfg, load_yaml(path))
    return deep_merge(cfg, parse_overrides(overrides))


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(cfg: dict) -> str:
    """Stable short hash of a resolved config (used in meta/DONE records)."""
    return hashlib.sha256(canonical_json(cfg).encode("utf-8")).hexdigest()[:16]


def add_common_args(ap) -> None:
    """``--config`` / ``--set`` shared by every script."""
    ap.add_argument("--config", default=None, help="YAML config (defaults live in configs/).")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="Override any config leaf, e.g. --set data.num_workers=2 (repeatable).")

