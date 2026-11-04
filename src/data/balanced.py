"""Class-balanced training pools per LODO fold (script 01).

method = "sampler"    keep ALL train images; save per-sample sampling weights.
                      num_samples = len(train pool), so steps per epoch equal the unbalanced run.
method = "downsample" write a reduced train manifest instead (no sampler weights).

``max_ratio`` 1.0 -> every class drawn/kept equally; 3.0 -> no class above 3x the rarest.
val / id_test / ood_test are NEVER touched: they are read from the same fold files by both runs.
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.fileio import atomic_write_json, read_json, sha256_file
from src.data.splits import balanced_sample_weights, class_counts, downsample_indices

METHODS = ("sampler", "downsample")


def ratio_tag(max_ratio: float) -> str:
    return f"{float(max_ratio):g}".replace(".", "p")


def balanced_dir(out_root: str | Path, method: str, max_ratio: float, fold: str) -> Path:
    return Path(out_root) / "balanced" / f"{method}_r{ratio_tag(max_ratio)}" / fold


def make_balanced(out_root: str | Path, fold: str, method: str = "sampler", max_ratio: float = 1.0,
                  seed: int = 1234) -> dict:
    """Write the balanced artefacts for one fold; returns the metadata dict."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    fold_dir = Path(out_root) / "folds" / fold
    train_csv = fold_dir / "train.csv"
    train = pd.read_csv(train_csv, dtype={"image_id": str})
    labels = train["label"].to_numpy()
    out = balanced_dir(out_root, method, max_ratio, fold)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"fold": fold, "method": method, "max_ratio": float(max_ratio), "seed": int(seed),
            "train_csv": str(train_csv), "train_csv_sha256": sha256_file(train_csv), "n_train": int(len(train)),
            "natural_class_counts": class_counts(labels).tolist()}
    if method == "sampler":
        w, rep = balanced_sample_weights(labels, max_ratio)
        np.save(out / "weights.npy", w)
        meta.update(rep)
        meta["num_samples"] = int(len(train))           # == len(train pool): same steps/epoch as unbalanced
        meta["weights_file"] = "weights.npy"
        meta["weights_sha256"] = sha256_file(out / "weights.npy")
        meta["effective_class_counts"] = rep["expected_draws_per_epoch"]
    else:
        rng = np.random.default_rng([int(seed), zlib.crc32(f"downsample_{fold}".encode())])
        keep = downsample_indices(labels, max_ratio, rng)
        red = train.iloc[keep].reset_index(drop=True)
        red.to_csv(out / "train.csv", index=False)
        meta["n_kept"] = int(len(red))
        meta["effective_class_counts"] = class_counts(red["label"].to_numpy()).tolist()
        meta["reduced_train_csv"] = "train.csv"
        meta["reduced_train_csv_sha256"] = sha256_file(out / "train.csv")
    atomic_write_json(out / "balanced_meta.json", meta)
    return meta


def load_balanced(out_root: str | Path, fold: str, method: str, max_ratio: float,
                  train_df: pd.DataFrame | None = None) -> dict:
    """Load + verify the balanced artefacts. Returns {"meta", "weights" | "train_df"}.

    Verifies that the fold's train.csv still has the hash the artefacts were made from.
    """
    d = balanced_dir(out_root, method, max_ratio, fold)
    mp = d / "balanced_meta.json"
    if not mp.exists():
        raise FileNotFoundError(f"{mp} missing - run scripts/01_make_balanced.py "
                                f"--method {method} --max-ratio {max_ratio} first")
    meta = read_json(mp)
    cur = sha256_file(Path(meta["train_csv"]))
    if cur != meta["train_csv_sha256"]:
        raise RuntimeError(f"fold {fold}: train.csv changed since {mp} was written; re-run 01_make_balanced.py")
    if method == "sampler":
        w = np.load(d / "weights.npy")
        if train_df is not None and len(w) != len(train_df):
            raise RuntimeError(f"weights ({len(w)}) do not match train pool ({len(train_df)})")
        return {"meta": meta, "weights": w}
    return {"meta": meta, "train_df": pd.read_csv(d / "train.csv", dtype={"image_id": str})}

