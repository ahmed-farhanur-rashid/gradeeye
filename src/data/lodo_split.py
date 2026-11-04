"""
Leave-One-Domain-Out (LODO) split builder.

Generates the three folds for the LODO cross-domain study:
  - Holdout EyePACS   -> train on APTOS + Messidor-2, test on EyePACS
  - Holdout APTOS     -> train on EyePACS + Messidor-2, test on APTOS
  - Holdout Messidor2 -> train on EyePACS + APTOS, test on Messidor-2

For each fold the produced CSVs (and segmentation dir) are:
  data/splits/lodo_<holdout>_train.csv
  data/splits/lodo_<holdout>_test_full.csv
  data/splits/lodo_<holdout>_test_matched.csv

Convention: every CSV has columns image_path, label, source. The 'source'
column is preserved on the training set so downstream code can do per-source
loss weighting or sampling without rebuilding the manifest.

`test_matched` is a stratified-by-class subsample of `test_full` whose size
matches the smallest domain's test set. This matters specifically for the
EyePACS-held-out fold (EyePACS test ~30x larger than Messidor-2's) — without
size-matching, any cross-domain metric on the EyePACS fold is dominated by
No-DR priors and doesn't reflect model transfer.

The legacy `src/data/stratified_split.py` is kept intact for provenance per
the cleanup plan: it's the split logic the *old* fixed-role pipeline used
(Phase 3 = APTOS fine-tune), and repurposing it for LODO would silently
change its semantics. LODO is a separate module.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

NUM_CLASSES = 5
DEFAULT_SOURCES = ("eyepacs", "aptos", "messidor2", "ddr")
# Matched test sizes per held-out source. Tuned to ~Messidor-2's test count
# so every fold's matched test has comparable N and the same class proportions.
# EyePACS / APTOS / DDR numbers are larger because their natural test sets
# are larger; we only DOWNsample to match the smallest fold, never upsample.
MATCHED_TEST_SIZES = {
    "eyepacs": 227,        # ~ Messidor-2's full eval set
    "aptos": 227,
    "messidor2": 227,      # already this small
    "ddr": 227,
}


def _manifest_path(source: str) -> str:
    """Path to the per-source manifest (already preprocessed by
    `python -m src.data.cli preprocess` -> image_path entries point to
    data/processed/<source>/)."""
    return f"data/processed/{source}_manifest.csv"


def _validate_5class(df: pd.DataFrame, source_name: str) -> None:
    labels = set(df["label"].unique())
    if not labels.issubset(set(range(NUM_CLASSES))):
        raise ValueError(
            f"{source_name}: labels outside 5-class range [0-4]: {sorted(labels)}. "
            f"LODO requires every source to be exactly 5-class ICDR."
        )


def _stratified_downsample(df: pd.DataFrame, target_size: int,
                            seed: int) -> pd.DataFrame:
    """Subsample df to ~target_size while preserving class proportions.

    Returns a copy (does not modify in place). If df is already <= target_size,
    returns df unchanged.
    """
    if len(df) <= target_size:
        return df.copy().reset_index(drop=True)

    sss = StratifiedShuffleSplit(n_splits=1, train_size=target_size, random_state=seed)
    keep_idx, _ = next(sss.split(np.zeros(len(df)), df["label"].to_numpy()))
    return df.iloc[keep_idx].reset_index(drop=True)


def build_lodo_split(holdout_source: str,
                      sources: tuple[str, ...] = DEFAULT_SOURCES,
                      out_dir: str = "data/splits",
                      matched_test_size: int | None = None,
                      val_frac: float = 0.10,
                      seed: int = 42) -> dict[str, str]:
    """Build one LODO fold: hold out `holdout_source`, train on the rest.

    Returns dict of CSV paths written:
        {"train": ..., "val": ..., "test_full": ..., "test_matched": ...}

    The training pool is the two non-held-out sources pooled together. We
    split it into train + val (stratified by label) so the existing 2-phase
    trainer (`src.training.orchestrate.run_training`) has separate manifest_train and
    manifest_val paths. The held-out source's test set is what we evaluate on
    — never touched during training.
    """
    if holdout_source not in sources:
        raise ValueError(
            f"holdout_source='{holdout_source}' not in sources={sources}. "
            f"Must be one of the three domains."
        )

    train_sources = [s for s in sources if s != holdout_source]
    train_dfs = []
    for src in train_sources:
        path = _manifest_path(src)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Train-source manifest missing: {path}. "
                f"Run `python -m src.data.cli manifests --dataset {src}` "
                f"and `python -m src.data.cli preprocess --dataset {src}` first."
            )
        df = pd.read_csv(path)
        _validate_5class(df, src)
        df = df.copy()
        df["source"] = src
        train_dfs.append(df)
        print(f"  Train pool: {src}: {len(df)} images")

    pool_df = pd.concat(train_dfs, ignore_index=True)
    pool_df = pool_df[["image_path", "label", "source"]]
    print(f"  Train pool combined: {len(pool_df)} images from {len(train_sources)} sources")

    # Stratified train/val split within the pool (val is for early stopping &
    # best-checkpoint selection; the held-out test set never sees training).
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    train_idx, val_idx = next(sss.split(np.zeros(len(pool_df)), pool_df["label"].to_numpy()))
    train_df = pool_df.iloc[train_idx].reset_index(drop=True)
    val_df = pool_df.iloc[val_idx].reset_index(drop=True)
    print(f"  Train: {len(train_df)} | Val: {len(val_df)} (from pool)")

    # Held-out test
    held_path = _manifest_path(holdout_source)
    if not os.path.exists(held_path):
        raise FileNotFoundError(
            f"Holdout-source manifest missing: {held_path}. "
            f"Run `python -m src.data.cli manifests --dataset {holdout_source}` "
            f"and `python -m src.data.cli preprocess --dataset {holdout_source}` first."
        )
    test_full = pd.read_csv(held_path)
    _validate_5class(test_full, holdout_source)
    test_full = test_full.copy()
    test_full["source"] = holdout_source
    test_full = test_full[["image_path", "label", "source"]]
    print(f"  Test full: {holdout_source}: {len(test_full)} images")

    target_size = matched_test_size if matched_test_size is not None \
        else MATCHED_TEST_SIZES.get(holdout_source, 227)
    test_matched = _stratified_downsample(test_full, target_size=target_size, seed=seed)
    print(f"  Test matched: {len(test_matched)} images "
          f"(class dist: {np.bincount(test_matched['label'].to_numpy(), minlength=NUM_CLASSES).tolist()})")

    os.makedirs(out_dir, exist_ok=True)
    paths = {
        "train":        os.path.join(out_dir, f"lodo_{holdout_source}_train.csv"),
        "val":          os.path.join(out_dir, f"lodo_{holdout_source}_val.csv"),
        "test_full":    os.path.join(out_dir, f"lodo_{holdout_source}_test_full.csv"),
        "test_matched": os.path.join(out_dir, f"lodo_{holdout_source}_test_matched.csv"),
    }
    train_df.to_csv(paths["train"], index=False)
    val_df.to_csv(paths["val"], index=False)
    test_full.to_csv(paths["test_full"], index=False)
    test_matched.to_csv(paths["test_matched"], index=False)
    print(f"  Wrote: {paths['train']}")
    print(f"  Wrote: {paths['val']}")
    print(f"  Wrote: {paths['test_full']}")
    print(f"  Wrote: {paths['test_matched']}")
    return paths


def build_all_lodo_folds(sources: tuple[str, ...] = DEFAULT_SOURCES,
                          out_dir: str = "data/splits",
                          seed: int = 42) -> dict[str, dict[str, str]]:
    """Build all three LODO folds. Returns {holdout_source: {paths...}}."""
    folds = {}
    for holdout in sources:
        print(f"\n=== LODO fold: holdout = {holdout} ===")
        folds[holdout] = build_lodo_split(holdout, sources=sources,
                                           out_dir=out_dir, seed=seed)
    return folds


def main():
    """CLI: `python -m src.data.lodo_split [--out-dir data/splits] [--seed 42]`"""
    import argparse
    parser = argparse.ArgumentParser(description="Build Leave-One-Domain-Out splits.")
    parser.add_argument("--out-dir", default="data/splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only", choices=list(DEFAULT_SOURCES), default=None,
                        help="If set, build only this single fold (skip the rest).")
    args = parser.parse_args()

    if args.only is not None:
        build_lodo_split(args.only, out_dir=args.out_dir, seed=args.seed)
    else:
        build_all_lodo_folds(out_dir=args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
