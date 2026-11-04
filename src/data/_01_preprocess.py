"""
_01_preprocess: run preprocessing (crop → resize, color correction, optional
anisotropic filtering) over a source's raw images.

Library code only — no argparse / CLI. The CLI entry point is
`python -m src.data.cli preprocess --dataset <source>`.

The preprocessing pipeline reads from the per-source manifest (built by
`_00_manifests.build_*_manifest`) and writes the processed images into
`data/processed/<source>/`. On success, the manifest's `image_path` column
is REWRITTEN in place to point to the processed files. Downstream code
(`datasets.py`, training, etc.) then reads from the processed dir directly.

Parallelism:
    We use `ProcessPoolExecutor` rather than threads because cv2 releases
    the GIL inside C kernels but Python-side pandas row unpacking is
    serial under threads. Processes give true parallelism; ~2-4x faster
    than threads on multi-core.
"""
from __future__ import annotations

import concurrent.futures
import multiprocessing
import os
from pathlib import Path
from typing import Iterable

import cv2
import pandas as pd
from tqdm import tqdm

from src.preprocessing.crop_and_resize import crop_pad_resize
from src.preprocessing.color_correction import color_correction_pipeline
from src.preprocessing.anisotropic_filter import apply_anisotropic_filter


# Module-level worker function so it's picklable for ProcessPoolExecutor.
def _process_one(args: tuple[str, str, bool, bool]) -> tuple[str, str] | None:
    raw_path, out_dir, use_all_channel_clahe, use_anisotropic = args
    img = cv2.imread(raw_path)
    if img is None:
        return None

    img = crop_pad_resize(img)
    img = color_correction_pipeline(img, use_all_channel_clahe=use_all_channel_clahe)
    img = apply_anisotropic_filter(img, enabled=use_anisotropic)

    filename = os.path.basename(raw_path)
    if not filename.lower().endswith(".png"):
        filename = os.path.splitext(filename)[0] + ".png"

    out_path = os.path.join(out_dir, filename)
    cv2.imwrite(out_path, img)
    return raw_path, out_path


def preprocess_manifest(
    manifest_csv: str,
    source_name: str,
    use_anisotropic: bool = False,
    use_all_channel_clahe: bool = False,
    n_workers: int | None = None,
) -> int:
    """Run the preprocessing pipeline over one source.

    Args:
        manifest_csv:    path to the source manifest CSV.
        source_name:     name used to derive the output dir
                         (`data/processed/<source_name>/`).
        use_anisotropic: enable anisotropic filtering ablation.
        use_all_channel_clahe: enable all-channel CLAHE ablation.
        n_workers:       process pool size (default: cpu_count() - 1).

    Returns:
        number of successfully processed images.

    Side effect:
        The manifest CSV is rewritten in place so that `image_path` points
        to the processed PNGs. The output directory is created if missing.
    """
    if not os.path.exists(manifest_csv):
        print(f"  Skipping {source_name}: {manifest_csv} not found.")
        return 0

    df = pd.read_csv(manifest_csv)
    out_dir = f"data/processed/{source_name}"
    os.makedirs(out_dir, exist_ok=True)

    if n_workers is None:
        n_workers = max(1, multiprocessing.cpu_count() - 1)
    print(f"Preprocessing {source_name} ({len(df)} images, {n_workers} workers)...")

    work_items = [
        (p, out_dir, use_all_channel_clahe, use_anisotropic)
        for p in df["image_path"].tolist()
    ]

    path_map: dict[str, str] = {}
    failed = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_process_one, item): item for item in work_items}
        for fut in tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
            result = fut.result()
            if result is None:
                failed += 1
                continue
            raw_path, out_path = result
            path_map[raw_path] = out_path

    new_paths = [path_map.get(p) for p in df["image_path"]]
    df["image_path"] = new_paths
    df.to_csv(manifest_csv, index=False)

    if failed:
        print(f"  WARNING: {failed} images failed to read")
    print(f"Saved processed images to {out_dir} and updated {manifest_csv}.")
    return len(path_map)


def preprocess_sources(
    sources: Iterable[str],
    manifest_dir: str = "data/processed",
    use_anisotropic: bool = False,
    use_all_channel_clahe: bool = False,
    n_workers: int | None = None,
) -> dict[str, int]:
    """Run preprocessing over multiple sources. Returns {source: n_processed}."""
    counts: dict[str, int] = {}
    for name in sources:
        manifest_csv = os.path.join(manifest_dir, f"{name}_manifest.csv")
        counts[name] = preprocess_manifest(
            manifest_csv, name,
            use_anisotropic=use_anisotropic,
            use_all_channel_clahe=use_all_channel_clahe,
            n_workers=n_workers,
        )
    return counts