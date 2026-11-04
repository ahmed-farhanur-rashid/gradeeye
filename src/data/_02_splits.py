"""
_02_splits: train/val/test splitting for the DR grading pipeline.

Library code only — no argparse / CLI. Thin CLI wrappers in `scripts/`.

Two flavours are exposed:

  1. **LODO** (Leave-One-Domain-Out) — the primary cross-domain protocol.
     `build_lodo_split(holdout_source)` produces 4 CSVs:
         lodo_<holdout>_train.csv          (train pool from the OTHER 2 sources)
         lodo_<holdout>_val.csv            (stratified val from the train pool)
         lodo_<holdout>_test_full.csv      (entire held-out source)
         lodo_<holdout>_test_matched.csv   (downsample to ~Messidor-2 size
                                             so cross-fold metrics are comparable)

  2. **Legacy per-source** (kept for back-compat with the old fixed-role
     pipeline that the cleanup plan is replacing). These are documented in
     `stratified_split.py` and re-exported here so callers can do
     `from src.data._02_splits import build_lodo_split, train_val_split, ...`
     and have one source of truth for everything split-related.

The re-exported legacy functions raise loudly if used inside the new
LODO pipeline (they don't preserve the holdout semantics).
"""
from __future__ import annotations

# Primary LODO API
from src.data.lodo_split import (
    build_lodo_split,
    build_all_lodo_folds,
    DEFAULT_SOURCES as LODO_SOURCES,
    MATCHED_TEST_SIZES,
    NUM_CLASSES as LODO_NUM_CLASSES,
)

# Legacy per-source splitting (kept for back-compat)
from src.data.stratified_split import (
    stratified_split,
    train_val_split,
    eval_only_split,
    NUM_CLASSES as LEGACY_NUM_CLASSES,
)

__all__ = [
    # LODO (primary)
    "build_lodo_split",
    "build_all_lodo_folds",
    "LODO_SOURCES",
    "MATCHED_TEST_SIZES",
    "LODO_NUM_CLASSES",
    # Legacy (kept for back-compat)
    "stratified_split",
    "train_val_split",
    "eval_only_split",
    "LEGACY_NUM_CLASSES",
]
