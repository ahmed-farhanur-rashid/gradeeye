"""Perceptual-hash duplicate search and union-find clustering.

Pairs are found EXACTLY (no blocking heuristics that could miss pairs on the highly
self-similar fundus hashes): Hamming distance between 256-bit fingerprints is computed in
chunks as ``(256 - <a, b>) / 2`` with a +-1 float matmul.
"""
from __future__ import annotations

import numpy as np
import torch

from src.data.imaging import unpack_hash_bits


def hamming_pairs(packed: np.ndarray, max_dist: int, *, chunk: int = 2048,
                  device: str = "cpu", max_pairs: int = 5_000_000) -> np.ndarray:
    """All pairs (i < j) with Hamming distance <= ``max_dist``.

    packed: uint8 [M, 32]. Returns int64 array [P, 3] = (i, j, dist).
    Raises ``RuntimeError`` if more than ``max_pairs`` pairs qualify (the threshold is far too
    lenient for this fingerprint; the caller should lower it and look at the sample pairs).
    """
    m = packed.shape[0]
    nbits = packed.shape[1] * 8
    bits = torch.from_numpy(unpack_hash_bits(packed).astype(np.float32) * 2.0 - 1.0).to(device)   # +-1
    out: list[np.ndarray] = []
    total = 0
    for s in range(0, m, chunk):
        e = min(s + chunk, m)
        dots = bits[s:e] @ bits.T                               # [c, M]
        dist = ((nbits - dots) * 0.5).round()
        mask = dist <= max_dist
        # keep only j > i (upper triangle)
        rows = torch.arange(s, e, device=dots.device).unsqueeze(1)
        cols = torch.arange(m, device=dots.device).unsqueeze(0)
        mask &= cols > rows
        idx = mask.nonzero(as_tuple=False)
        if idx.numel():
            d = dist[idx[:, 0], idx[:, 1]]
            arr = torch.stack([idx[:, 0] + s, idx[:, 1], d.long()], dim=1).cpu().numpy()
            total += len(arr)
            if total > max_pairs:
                raise RuntimeError(f"more than {max_pairs} fingerprint pairs within Hamming <= {max_dist}: "
                                   "the fingerprint is not discriminative at this threshold; lower it.")
            out.append(arr)
    return np.concatenate(out, axis=0).astype(np.int64) if out else np.zeros((0, 3), np.int64)


class UnionFind:
    def __init__(self, n: int):
        self.p = np.arange(n)

    def find(self, x: int) -> int:
        p = self.p
        r = x
        while p[r] != r:
            r = p[r]
        while p[x] != r:               # path compression
            p[x], x = r, p[x]
        return int(r)

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.p[rb] = ra
            else:
                self.p[ra] = rb

    def labels(self) -> np.ndarray:
        return np.array([self.find(i) for i in range(len(self.p))], dtype=np.int64)


def distance_histogram(pairs: np.ndarray, thresholds: list[int], same_dataset: np.ndarray) -> dict:
    """Counts of pairs with dist <= t, split into within- / cross-dataset."""
    out = {}
    for t in thresholds:
        sel = pairs[:, 2] <= t
        out[int(t)] = {"within": int((sel & same_dataset).sum()), "cross": int((sel & ~same_dataset).sum())}
    return out

