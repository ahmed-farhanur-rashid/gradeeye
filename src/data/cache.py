"""Pre-decoded uint8 caches (``.npy`` memmaps) and their index files.

Per dataset ``<ds>`` under ``<cache_root>/``::

    <ds>_rgb.npy         uint8  (N, H, W, 3)   RGB, neutral crop+resize
    <ds>_phash.npy       uint8  (N, 32)        256-bit perceptual fingerprint
    <ds>_status.npy      uint8  (N,)           0 pending / 1 done / 2 failed
    <ds>_index.csv       image_id,row          image_id -> row of the arrays
    <ds>_meta.json       parameters + ids hash + completeness

Mask pools (4ch / 7ch inputs) use the same row order::

    masks/<tag>/<ds>_<lesion>.npy   uint8 (N, Hm, Wm)   lesion in {union, ma, he, ex, se}

``.npy`` (not raw binary) is used so every file carries its own shape/dtype header and can
be opened with ``np.load(..., mmap_mode="r")``. NOTE: an ``np.memmap`` must never be pickled
into a DataLoader worker (pickling copies the data) - store the *path* and open lazily.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

MASK_NAMES = ("union", "ma", "he", "ex", "se")


def rgb_path(cache_root: str | Path, ds: str) -> Path:
    return Path(cache_root) / f"{ds}_rgb.npy"


def phash_path(cache_root: str | Path, ds: str) -> Path:
    return Path(cache_root) / f"{ds}_phash.npy"


def status_path(cache_root: str | Path, ds: str) -> Path:
    return Path(cache_root) / f"{ds}_status.npy"


def index_path(cache_root: str | Path, ds: str) -> Path:
    return Path(cache_root) / f"{ds}_index.csv"


def meta_path(cache_root: str | Path, ds: str) -> Path:
    return Path(cache_root) / f"{ds}_meta.json"


def mask_path(cache_root: str | Path, tag: str, ds: str, lesion: str) -> Path:
    return Path(cache_root) / "masks" / tag / f"{ds}_{lesion}.npy"


def ids_hash(image_ids: list[str]) -> str:
    h = hashlib.sha256()
    for i in image_ids:
        h.update(i.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def open_or_create(path: str | Path, shape: tuple, dtype=np.uint8, *, resume: bool = True) -> np.memmap:
    """Open an existing ``.npy`` memmap read-write (if shape/dtype match) or create it.

    A shape/dtype mismatch raises instead of silently truncating/overwriting.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and resume:
        mm = open_memmap(path, mode="r+")
        if tuple(mm.shape) != tuple(shape) or mm.dtype != np.dtype(dtype):
            raise ValueError(f"{path}: existing array {mm.shape}/{mm.dtype} != requested {shape}/{np.dtype(dtype)}; "
                             "re-run with --force-cache after review")
        return mm
    return open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def open_read(path: str | Path) -> np.ndarray:
    """Read-only memmap (cheap; opens no data)."""
    return np.load(path, mmap_mode="r")


def write_index(cache_root: str | Path, ds: str, image_ids: list[str]) -> None:
    pd.DataFrame({"image_id": image_ids, "row": np.arange(len(image_ids))}).to_csv(
        index_path(cache_root, ds), index=False)


def read_index(cache_root: str | Path, ds: str) -> dict[str, int]:
    df = pd.read_csv(index_path(cache_root, ds), dtype={"image_id": str})
    return dict(zip(df["image_id"], df["row"].astype(int)))


def read_meta(cache_root: str | Path, ds: str) -> dict | None:
    p = meta_path(cache_root, ds)
    if not p.exists():
        return None
    return json.loads(p.read_text())


def fsync_path(path: str | Path) -> None:
    """fsync a file through a fresh fd (flushes dirty mmap pages of other processes too)."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def estimate_cache_bytes(n: int, size: int, channels: int = 3) -> int:
    return int(n) * size * size * channels

