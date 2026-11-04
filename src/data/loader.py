"""Training data pipeline over the pre-decoded caches.

* ``CacheBatchDataset`` is a *batched* dataset: ``ds[list_of_indices]`` returns one whole batch
  (uint8 NHWC RGB + optional uint8 mask channels + labels). Used with ``DataLoader(batch_size=None,
  sampler=<yields lists>)`` so there is no per-sample python/collate overhead and no PNG decoding.
* ``backend="memmap"`` (default) reads rows of ``<ds>_rgb.npy``; ``backend="png"`` decodes the archival
  PNGs (slow path, kept for inspection/debugging). Both give identical pixels (tested).
* ``preprocess_mode`` (none|ben_graham|clahe|ben_graham_clahe) is applied online on the CPU, per image,
  on the RGB channels only.
* Masks for the 4ch / 7ch variants come from ``cache/masks/<tag>/<ds>_<lesion>.npy`` (same row order).
* Samplers are explicit numpy generators -> deterministic for a given seed.

NOTE: memmaps are opened lazily INSIDE the worker (never pickled: pickling an np.memmap copies it).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data import cache as C
from src.data.imaging import apply_preprocess_mode


class CacheBatchDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cache_root: str | Path, *, backend: str = "memmap",
                 preprocess_mode: str = "none", mask_tag: str | None = None, mask_names: tuple[str, ...] = (),
                 image_size: int = 384):
        if backend not in ("memmap", "png"):
            raise ValueError(f"data_backend must be memmap|png, got {backend!r}")
        self.cache_root = Path(cache_root)
        self.backend = backend
        self.preprocess_mode = preprocess_mode
        self.mask_tag = mask_tag
        self.mask_names = tuple(mask_names)
        self.image_size = int(image_size)
        if self.mask_names and not mask_tag:
            raise ValueError("mask_names given but no mask_tag")
        self.sources = sorted(df["source"].unique().tolist())
        code = {s: i for i, s in enumerate(self.sources)}
        self.codes = df["source"].map(code).to_numpy(dtype=np.int64)
        self.rows = df["cache_row"].to_numpy(dtype=np.int64)
        self.labels = df["label"].to_numpy(dtype=np.int64)
        self.paths = df["path"].tolist()
        self._rgb: dict[int, np.ndarray] = {}
        self._mask: dict[tuple[int, str], np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.labels)

    # -- lazy handles ---------------------------------------------------------------- #
    def _open_rgb(self, code: int) -> np.ndarray:
        if code not in self._rgb:
            self._rgb[code] = C.open_read(C.rgb_path(self.cache_root, self.sources[code]))
        return self._rgb[code]

    def _open_mask(self, code: int, name: str) -> np.ndarray:
        key = (code, name)
        if key not in self._mask:
            p = C.mask_path(self.cache_root, self.mask_tag, self.sources[code], name)
            if not p.exists():
                raise FileNotFoundError(f"mask cache missing: {p} (run scripts/02_train_segmentation.py pool generation)")
            self._mask[key] = C.open_read(p)
        return self._mask[key]

    def verify_masks_exist(self) -> None:
        for code in range(len(self.sources)):
            for n in self.mask_names:
                self._open_mask(code, n)

    # -- batch assembly -------------------------------------------------------------- #
    def _gather(self, idxs: np.ndarray, opener, out: np.ndarray) -> None:
        for code in np.unique(self.codes[idxs]):
            pos = np.flatnonzero(self.codes[idxs] == code)
            rows = self.rows[idxs[pos]]
            order = np.argsort(rows, kind="stable")
            out[pos[order]] = opener(int(code))[rows[order]]

    def __getitem__(self, idxs):
        idxs = np.asarray(idxs, dtype=np.int64)
        b = len(idxs)
        s = self.image_size
        if self.backend == "memmap":
            rgb = np.empty((b, s, s, 3), np.uint8)
            self._gather(idxs, self._open_rgb, rgb)
        else:
            import cv2
            rgb = np.empty((b, s, s, 3), np.uint8)
            for k, i in enumerate(idxs):
                img = cv2.imread(self.paths[int(i)], cv2.IMREAD_COLOR)
                if img is None:
                    raise FileNotFoundError(self.paths[int(i)])
                rgb[k] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.preprocess_mode != "none":
            for k in range(b):
                rgb[k] = apply_preprocess_mode(rgb[k], self.preprocess_mode)
        out = {"rgb": torch.from_numpy(rgb), "labels": torch.from_numpy(self.labels[idxs]),
               "idx": torch.from_numpy(idxs), "masks": None}
        if self.mask_names:
            parts = []
            for n in self.mask_names:
                first = self._open_mask(int(self.codes[idxs[0]]), n)
                buf = np.empty((b,) + first.shape[1:], np.uint8)
                self._gather(idxs, lambda c, n=n: self._open_mask(c, n), buf)
                parts.append(buf)
            out["masks"] = torch.from_numpy(np.stack(parts, axis=1))            # (B, K, Hm, Wm)
        return out


# --------------------------------------------------------------------------- #
# samplers (yield python lists of dataset indices)
# --------------------------------------------------------------------------- #
class InfiniteBatchSampler:
    """Fixed-size micro-batches, endless until ``max_batches``.

    weights is None      -> a fresh permutation of the pool each epoch (all images, natural proportions)
    weights given        -> ``num_samples`` draws WITH replacement per epoch with those probabilities
                           (class-balanced / sqrt sampler / per-source balancing)
    The epoch boundary does not drop images: leftovers carry into the next epoch's buffer.
    """

    def __init__(self, n: int, batch_size: int, *, weights: np.ndarray | None = None,
                 num_samples: int | None = None, seed: int = 0, max_batches: int | None = None):
        if weights is not None:
            weights = np.asarray(weights, dtype=np.float64)
            if len(weights) != n or (weights < 0).any() or weights.sum() <= 0:
                raise ValueError("bad sampler weights")
            weights = weights / weights.sum()
        self.n, self.bs, self.w = n, int(batch_size), weights
        self.num_samples = int(num_samples or n)
        self.seed, self.max_batches = seed, max_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        buf = np.empty(0, dtype=np.int64)
        emitted = 0
        while self.max_batches is None or emitted < self.max_batches:
            if len(buf) < self.bs:
                draw = rng.permutation(self.n) if self.w is None else rng.choice(
                    self.n, size=self.num_samples, replace=True, p=self.w)
                buf = np.concatenate([buf, draw.astype(np.int64)])
            while len(buf) >= self.bs and (self.max_batches is None or emitted < self.max_batches):
                yield buf[:self.bs].tolist()
                buf = buf[self.bs:]
                emitted += 1

    def __len__(self):
        if self.max_batches is None:
            raise TypeError("infinite sampler has no length")
        return self.max_batches


class SequentialBatchSampler:
    """Deterministic in-order batches (last one may be short). Re-iterable."""

    def __init__(self, n: int, batch_size: int):
        self.n, self.bs = n, int(batch_size)

    def __iter__(self):
        for s in range(0, self.n, self.bs):
            yield list(range(s, min(s + self.bs, self.n)))

    def __len__(self):
        return (self.n + self.bs - 1) // self.bs


def make_loader(ds: CacheBatchDataset, sampler, *, num_workers: int, pin_memory: bool,
                prefetch_factor: int = 4, persistent: bool = True) -> DataLoader:
    kw = {}
    if num_workers > 0:
        kw = dict(prefetch_factor=prefetch_factor, persistent_workers=persistent)
    return DataLoader(ds, batch_size=None, sampler=sampler, num_workers=num_workers,
                      pin_memory=pin_memory, **kw)

