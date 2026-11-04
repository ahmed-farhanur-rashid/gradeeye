"""
_05_dataset: PyTorch Dataset for DR grading.

This is a thin re-export of `src/data/datasets.py:DRDataset`. The `_00_`
prefix convention established for this directory places every
dataset-related module under `src/data/`. Keeping the legacy `datasets.py`
path working for back-compat, while also exposing the canonical `_05_`
import path.

Library code only — no argparse / CLI.

See `src/data/datasets.py` for the full module docstring.
"""
from __future__ import annotations

from src.data.datasets import (
    DRDataset,
    NUM_CLASSES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_manifest_csv,
)

__all__ = [
    "DRDataset",
    "NUM_CLASSES",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "build_manifest_csv",
]