"""
Pre-decode all 4 sources (eyepacs, aptos, messidor2, ddr) into uint8 npy shards.

Layout chosen by source (eyepacs/aptos/messidor2/ddr), not by split, because:
  - Each LODO split (e.g. lodo_aptos_train.csv) reuses images from multiple
    sources. Sharding by source gives natural deduplication.
  - All splits for one source point at the same shard → less disk.

Output:
  data/shards/<source>.npy                  (uint8, [N, 384, 384, 3] NHWC)
  data/shards/<source>_index.csv            (row_idx, image_path)
  data/shards/<source>_failures.log         (paths that failed decode)

The LODO split CSVs are rewritten in-place to use (source, row_idx) pairs via
an extra `source_idx` column. The DRDataset class is updated to read from
the shard using that index.

After conversion the preprocessed PNG directory (data/processed/<source>/)
is no longer needed.

Path-fallback for DDR:
  The ddr splits reference paths like data/processed/ddr/<stem>.png, but
  the actual raw images live under data/raw/DDR-dataset/DR_grading/{train,
  valid,test}/<stem>.jpg. We resolve DDR paths to the raw location.
"""
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SHARDS_DIR = ROOT / "data" / "shards"
SHARDS_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 384
SOURCES = ["eyepacs", "aptos", "messidor2", "ddr"]

SPLITS_DIR = ROOT / "data" / "splits" / "lodo_unbalanced"
SPLIT_NAMES = ("train", "val", "test_full", "test_matched")


# DDR raw fallback: the splits reference data/processed/ddr/*.png which no
# longer exists. The raw DDR images are at data/raw/DDR-dataset/DR_grading/
DDR_RAW_DIR = ROOT / "data" / "raw" / "DDR-dataset" / "DR_grading"


def resolve_path(path: str) -> str | None:
    """Resolve a split CSV path to an actual existing file on disk.
    Handles DDR's data/processed/ddr -> data/raw/DDR-dataset fallback.
    Returns None if no existing file found."""
    if os.path.exists(path):
        return path
    # DDR fallback
    if path.startswith("data/processed/ddr/"):
        stem = os.path.splitext(os.path.basename(path))[0]
        for sub in ("train", "valid", "test"):
            for ext in (".jpg", ".jpeg", ".png"):
                cand = DDR_RAW_DIR / sub / f"{stem}{ext}"
                if cand.exists():
                    return str(cand)
    return None


def collect_paths_with_sources() -> dict[str, list[tuple[str, int]]]:
    """For each ACTUAL source (eyepacs/aptos/messidor2/ddr), return
    [(path, label), ...] for every image referenced in any split CSV
    (deduplicated). Note: the LODO split CSVs are named after the
    HOLDOUT source — e.g. lodo_aptos_train.csv contains images from
    eyepacs+ddr+messidor2 — so we group by the row's actual `source`
    column, not the split filename.
    """
    out: dict[str, dict[str, int]] = {s: {} for s in SOURCES}
    label_mismatches = []
    for src in SOURCES:
        for split in SPLIT_NAMES:
            csv = SPLITS_DIR / f"lodo_{src}_{split}.csv"
            if not csv.exists():
                continue
            df = pd.read_csv(csv)
            for _, row in df.iterrows():
                actual_source = row["source"]
                if actual_source not in out:
                    continue  # skip unknown sources
                p = row["image_path"]
                lbl = int(row["label"])
                if p in out[actual_source]:
                    if out[actual_source][p] != lbl:
                        label_mismatches.append((actual_source, p, out[actual_source][p], lbl))
                else:
                    out[actual_source][p] = lbl
    if label_mismatches:
        print(f"WARNING: {len(label_mismatches)} label mismatches across splits")
        for m in label_mismatches[:5]:
            print(f"  {m}")
    return {s: sorted(d.items()) for s, d in out.items()}


def decode_one(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.shape[0] != IMG_SIZE or img.shape[1] != IMG_SIZE:
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img)


def build_shard(source: str, paths_labels: list[tuple[str, int]]) -> None:
    out_path = SHARDS_DIR / f"{source}.npy"
    idx_csv = SHARDS_DIR / f"{source}_index.csv"
    fail_log = SHARDS_DIR / f"{source}_failures.log"

    if out_path.exists() and idx_csv.exists():
        print(f"[{source}] {out_path.name} + index already exist, skipping")
        return

    n = len(paths_labels)
    print(f"[{source}] decoding {n} images -> {out_path.name} ({n*IMG_SIZE*IMG_SIZE*3/1e9:.1f} GB)")

    # mmap'd file so we don't hold 47 GB resident
    arr = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.uint8,
        shape=(n, IMG_SIZE, IMG_SIZE, 3),
    )

    failed = []
    t0 = time.perf_counter()
    for i, (p, lbl) in enumerate(paths_labels):
        resolved = resolve_path(p)
        if resolved is None:
            failed.append((i, p, "file not found"))
            arr[i] = 0
            continue
        try:
            arr[i] = decode_one(resolved)
        except Exception as e:
            failed.append((i, p, str(e)))
            arr[i] = 0
        if (i + 1) % 2000 == 0:
            elapsed = time.perf_counter() - t0
            rate = (i + 1) / elapsed
            eta = (n - i - 1) / rate / 60
            print(f"  [{source}] {i+1}/{n} ({rate:.0f} img/s, ETA {eta:.1f} min)")

    arr.flush()
    del arr

    # Write index CSV
    pd.DataFrame({
        "row_idx": range(n),
        "image_path": [p for p, _ in paths_labels],
        "label": [l for _, l in paths_labels],
    }).to_csv(idx_csv, index=False)

    if failed:
        with open(fail_log, "w") as f:
            for row, p, err in failed:
                f.write(f"{row}\t{p}\t{err}\n")

    elapsed = time.perf_counter() - t0
    print(f"[{source}] done in {elapsed/60:.1f} min, {len(failed)} failures")


def main():
    sources_filter = sys.argv[1:] if len(sys.argv) > 1 else SOURCES
    paths_by_source = collect_paths_with_sources()
    print("\n--- Image counts per source ---")
    for s in SOURCES:
        print(f"  {s}: {len(paths_by_source[s])} images")
    print()
    for s in sources_filter:
        build_shard(s, paths_by_source[s])
    print(f"\nShards in {SHARDS_DIR}")


if __name__ == "__main__":
    main()
