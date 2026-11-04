"""
_00_manifests: build per-source (image_path, label) CSV manifests.

Library code only — no argparse / CLI. The CLI entry point is
`python -m src.data.cli manifests --dataset <source>`.

Every source manifest produced here has exactly two columns:
    image_path  absolute (or repo-relative) path to the image file
    label       integer in [0, 4]  (5-class ICDR)

Validation:
    All three sources MUST be exactly 5-class ICDR. We raise on any
    label outside {0, 1, 2, 3, 4} — this is the project's hard constraint
    (per the reimplementation plan).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import pandas as pd

NUM_CLASSES = 5
EXPECTED_LABELS = set(range(NUM_CLASSES))


def _validate_5class(df: pd.DataFrame, source_name: str) -> None:
    """Raise if any label is outside the 5-class ICDR range."""
    found = set(df["label"].unique())
    if not found.issubset(EXPECTED_LABELS):
        raise ValueError(
            f"{source_name}: labels outside 5-class range [0-4]: {sorted(found)}. "
            f"Every source in this project must be exactly 5-class ICDR."
        )


def _write_manifest(df: pd.DataFrame, out_path: str) -> str:
    _validate_5class(df, Path(out_path).name)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df[["image_path", "label"]].to_csv(out_path, index=False)
    print(f"  {Path(out_path).name}: {len(df)} images -> {out_path}")
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# Per-source builders
# ─────────────────────────────────────────────────────────────────────────────

def build_eyepacs_manifest(
    raw_dir: str = "data/raw/eyepacs",
    train_labels: str = "data/raw/eyepacs/trainLabels.csv",
    test_labels: str = "data/temp/retinopathy_solution.csv",
    out_path: str = "data/processed/eyepacs_manifest.csv",
) -> str | None:
    """EyePACS: merge trainLabels.csv (train) + retinopathy_solution.csv (test).

    Returns None if both input files are missing.
    """
    dfs = []
    if os.path.exists(train_labels):
        df = pd.read_csv(train_labels)
        df["image_path"] = df["image"].apply(
            lambda x: os.path.join(raw_dir, "train", f"{x}.jpeg")
        )
        df = df[["image_path", "level"]].rename(columns={"level": "label"})
        print(f"  EyePACS train: {len(df)} images")
        dfs.append(df)
    else:
        print(f"  Warning: {train_labels} not found, skipping train partition")

    if os.path.exists(test_labels) and os.path.isdir(os.path.join(raw_dir, "test")):
        df = pd.read_csv(test_labels)
        df["image_path"] = df["image"].apply(
            lambda x: os.path.join(raw_dir, "test", f"{x}.jpeg")
        )
        df = df[["image_path", "level"]].rename(columns={"level": "label"})
        print(f"  EyePACS test:  {len(df)} images")
        dfs.append(df)
    else:
        if not os.path.exists(test_labels):
            print(f"  Note: {test_labels} not found, skipping test partition")
        elif not os.path.isdir(os.path.join(raw_dir, "test")):
            print(f"  Note: {raw_dir}/test/ directory missing — download test images first")

    if not dfs:
        return None
    return _write_manifest(pd.concat(dfs, ignore_index=True), out_path)


def build_aptos_manifest(
    raw_dir: str = "data/raw/aptos",
    labels_csv: str = "data/raw/aptos/train.csv",
    out_path: str = "data/processed/aptos_manifest.csv",
) -> str | None:
    """APTOS: ships train.csv with id_code + diagnosis (0-4), images .png."""
    if not os.path.exists(labels_csv):
        print(f"  Skipping APTOS: {labels_csv} not found (run download_datasets.py first).")
        return None
    df = pd.read_csv(labels_csv)
    df["image_path"] = df["id_code"].apply(
        lambda x: os.path.join(raw_dir, "train_images", f"{x}.png")
    )
    return _write_manifest(
        df[["image_path", "diagnosis"]].rename(columns={"diagnosis": "label"}),
        out_path,
    )


def build_messidor2_manifest(
    raw_dir: str = "data/raw/messidor2",
    out_path: str = "data/processed/messidor2_manifest.csv",
) -> str | None:
    """Messidor-2: auto-detect image/label columns from the shipped CSV.

    The CSV column names vary by mirror; common variants:
        image_id / adjudicated_dr_grade  (most common)
        image / dr_grade
        id_code / diagnosis
    """
    if not os.path.isdir(raw_dir):
        print(f"  Skipping Messidor-2: {raw_dir} not found.")
        return None
    candidates = [f for f in os.listdir(raw_dir) if f.endswith(".csv")]
    if not candidates:
        print(f"  Skipping Messidor-2: no CSV found in {raw_dir}.")
        return None

    labels_csv = os.path.join(raw_dir, candidates[0])
    df = pd.read_csv(labels_csv)
    print(f"  Messidor-2 raw columns: {list(df.columns)}")

    image_col_candidates = ["image_id", "image", "id_code", "Image"]
    label_col_candidates = ["adjudicated_dr_grade", "dr_grade", "diagnosis", "label", "grade"]
    image_col = next((c for c in image_col_candidates if c in df.columns), None)
    label_col = next((c for c in label_col_candidates if c in df.columns), None)
    if image_col is None or label_col is None:
        raise ValueError(
            f"Could not auto-detect image/label columns in {labels_csv}. "
            f"Columns present: {list(df.columns)}. "
            f"Edit build_messidor2_manifest() in src/data/_00_manifests.py "
            f"to specify the correct column names manually."
        )

    df["image_path"] = df[image_col].apply(
        lambda x: os.path.join(raw_dir, "messidor-2", "images", f"{x}")
    )
    out_df = df[["image_path", label_col]].rename(columns={label_col: "label"})
    out_df = out_df.dropna(subset=["label"])
    out_df["label"] = out_df["label"].astype(int)
    return _write_manifest(out_df, out_path)


def build_ddr_manifest(
    raw_dir: str = "data/ddr/DDR-dataset/DR_grading",
    out_path: str = "data/processed/ddr_manifest.csv",
) -> str | None:
    """DDR: ships space-separated `<image>.jpg <grade>` text files for
    train/valid/test under <raw_dir>/{train,valid,test}.txt.

    DDR uses 6 grades where label 5 = "ungradable" (poor-quality images
    excluded from clinical grading). We drop grade-5 rows so the manifest
    is exactly 5-class ICDR (0-4), consistent with EyePACS / APTOS /
    Messidor-2. Without this filter the model would learn a 6th class that
    doesn't exist in the other domains.

    Image path convention: <raw_dir>/<split>/<filename> (where split is
    "train" / "valid" / "test").
    """
    if not os.path.isdir(raw_dir):
        print(f"  Skipping DDR: {raw_dir} not found.")
        return None

    parts: list[pd.DataFrame] = []
    for split in ("train", "valid", "test"):
        labels_path = os.path.join(raw_dir, f"{split}.txt")
        if not os.path.exists(labels_path):
            print(f"  DDR: {labels_path} not found, skipping {split}")
            continue
        df = pd.read_csv(labels_path, sep=r"\s+", header=None,
                         names=["image_id", "label"])
        df["image_path"] = df["image_id"].apply(
            lambda x: os.path.join(raw_dir, split, x)
        )
        before = len(df)
        df = df[df["label"] != 5].reset_index(drop=True)
        dropped = before - len(df)
        print(f"  DDR {split}: {len(df)} gradable (dropped {dropped} ungradable, label=5)")
        parts.append(df[["image_path", "label"]])

    if not parts:
        return None
    out_df = pd.concat(parts, ignore_index=True)
    out_df["label"] = out_df["label"].astype(int)
    return _write_manifest(out_df, out_path)


# ─────────────────────────────────────────────────────────────────────────────
# Dispatcher
# ─────────────────────────────────────────────────────────────────────────────

BUILDERS: dict[str, Callable[[], str | None]] = {
    "eyepacs": build_eyepacs_manifest,
    "aptos": build_aptos_manifest,
    "messidor2": build_messidor2_manifest,
    "ddr": build_ddr_manifest,
}


def build_all_manifests() -> dict[str, str | None]:
    """Build all source manifests. Returns {source: out_path or None}."""
    results: dict[str, str | None] = {}
    for name, fn in BUILDERS.items():
        print(f"\n=== {name} ===")
        results[name] = fn()
    return results


def build_manifests_for(sources: list[str]) -> dict[str, str | None]:
    """Build manifests for the specified sources only."""
    return {s: BUILDERS[s]() for s in sources}
