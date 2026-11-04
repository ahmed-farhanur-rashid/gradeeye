"""Grouped + stratified splitting, LODO folds, val cap, and class-balanced sampling weights.

Pure numpy/pandas - no torch, no I/O besides what callers do - so it is cheap to unit test.
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

NUM_CLASSES = 5
SPLITS = ("train", "val", "test")


def dataset_rng(split_seed: int, name: str) -> np.random.Generator:
    """Independent, reproducible stream per (split_seed, dataset name)."""
    return np.random.default_rng([int(split_seed), zlib.crc32(name.encode("utf-8"))])


# --------------------------------------------------------------------------- #
# grouped stratified split
# --------------------------------------------------------------------------- #
def grouped_stratified_split(labels: np.ndarray, groups: np.ndarray, fractions=(0.8, 0.1, 0.1),
                             rng: np.random.Generator | None = None,
                             num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Assign every row to a split index (0..len(fractions)-1) such that

      * all rows of one group land in ONE split (no patient / duplicate straddles splits),
      * per-class counts follow ``fractions`` as closely as the group sizes allow
        (StratifiedGroupKFold-style greedy: each group goes to the split whose class-count
        deviation from its target it increases the least; big groups are placed first).

    Deterministic for a given ``rng`` state. ``groups`` are arbitrary hashables
    (use unique ids for rows that have no group).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    labels = np.asarray(labels).astype(int)
    n = len(labels)
    frac = np.asarray(fractions, dtype=np.float64)
    frac = frac / frac.sum()
    n_splits = len(frac)

    codes, uniq = pd.factorize(pd.Series(groups), sort=False)
    if (codes < 0).any():
        raise ValueError("groups contains None/NaN - give every row a group id (unique id if it has none)")
    n_groups = len(uniq)
    comp = np.zeros((n_groups, num_classes), dtype=np.float64)       # class composition per group
    np.add.at(comp, (codes, labels), 1.0)
    size = comp.sum(1)

    total = comp.sum(0)
    target = frac[:, None] * total[None, :]                           # [S, C]
    cur = np.zeros_like(target)

    order = rng.permutation(n_groups)
    order = order[np.argsort(-size[order], kind="stable")]            # largest first, random ties
    assign = np.empty(n_groups, dtype=np.int64)
    for g in order:
        gc = comp[g]
        # increase in squared (normalised) deviation if g is added to each split
        cost = (gc[None, :] * (2.0 * (cur - target) + gc[None, :]) / (target + 1.0)).sum(1)
        # tie-break by the split furthest below its overall size target
        best = np.flatnonzero(np.isclose(cost, cost.min()))
        if len(best) > 1:
            deficit = frac * n - cur.sum(1)
            best = best[np.argmax(deficit[best])]
        else:
            best = best[0]
        assign[g] = best
        cur[best] += gc
    return assign[codes]


def split_report(labels: np.ndarray, split_idx: np.ndarray, num_classes: int = NUM_CLASSES) -> pd.DataFrame:
    """Per-split class counts and proportions (for the printed report and the tests)."""
    rows = []
    for s in sorted(set(split_idx.tolist())):
        sel = split_idx == s
        cnt = np.bincount(labels[sel], minlength=num_classes)
        rows.append({"split": SPLITS[s] if s < len(SPLITS) else str(s), "n": int(sel.sum()),
                     **{f"c{c}": int(cnt[c]) for c in range(num_classes)}})
    return pd.DataFrame(rows)


def max_stratification_error(labels: np.ndarray, split_idx: np.ndarray, fractions=(0.8, 0.1, 0.1),
                             num_classes: int = NUM_CLASSES) -> float:
    """max over (split, class) of |share of class c that landed in split s - fraction_s|.

    0.0 is perfect; used by the tests as the 'stratification within tolerance' check.
    """
    frac = np.asarray(fractions, dtype=np.float64)
    frac = frac / frac.sum()
    worst = 0.0
    for c in range(num_classes):
        tot = int((labels == c).sum())
        if tot < len(frac):          # too few examples for a meaningful share
            continue
        for s in range(len(frac)):
            share = ((labels == c) & (split_idx == s)).sum() / tot
            worst = max(worst, abs(share - frac[s]))
    return float(worst)


# --------------------------------------------------------------------------- #
# val cap
# --------------------------------------------------------------------------- #
def stratified_subsample(labels: np.ndarray, n_keep: int, rng: np.random.Generator,
                         num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Indices (sorted) of a class-proportional subsample of size ~n_keep (natural prevalence).

    Every class present keeps at least 1 sample. If len(labels) <= n_keep, returns all rows.
    """
    labels = np.asarray(labels).astype(int)
    n = len(labels)
    if n <= n_keep:
        return np.arange(n)
    keep: list[np.ndarray] = []
    for c in range(num_classes):
        idx = np.flatnonzero(labels == c)
        if len(idx) == 0:
            continue
        k = max(1, int(round(n_keep * len(idx) / n)))
        keep.append(rng.choice(idx, size=min(k, len(idx)), replace=False))
    return np.sort(np.concatenate(keep))


# --------------------------------------------------------------------------- #
# per-CORN-threshold class statistics
# --------------------------------------------------------------------------- #
def corn_threshold_table(labels: np.ndarray, num_classes: int = NUM_CLASSES) -> pd.DataFrame:
    """For CORN threshold k (task 'y > k' on the eligible set y >= k):
    n_eligible, n_pos (y > k), n_neg (y == k), pos:neg ratio."""
    labels = np.asarray(labels).astype(int)
    rows = []
    for k in range(num_classes - 1):
        pos = int((labels > k).sum())
        neg = int((labels == k).sum())
        rows.append({"k": k, "task": f"y>{k} | y>={k}", "n_eligible": pos + neg, "n_pos": pos, "n_neg": neg,
                     "pos_per_neg": (pos / neg) if neg else float("nan")})
    return pd.DataFrame(rows)


def class_counts(labels: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    return np.bincount(np.asarray(labels).astype(int), minlength=num_classes)


# --------------------------------------------------------------------------- #
# class-balanced sampling weights
# --------------------------------------------------------------------------- #
def effective_class_targets(counts: np.ndarray, max_ratio: float = 1.0) -> np.ndarray:
    """Target effective per-class counts t_c = min(n_c, max_ratio * n_min) over present classes.

    max_ratio = 1.0  -> every class equal (t_c = n_min)
    max_ratio = 3.0  -> no class larger than 3x the rarest class
    Classes with n_c = 0 get t_c = 0.
    """
    counts = np.asarray(counts, dtype=np.float64)
    if max_ratio < 1.0:
        raise ValueError(f"max_ratio must be >= 1.0, got {max_ratio}")
    present = counts[counts > 0]
    if len(present) == 0:
        raise ValueError("empty training pool")
    cap = max_ratio * present.min()
    return np.where(counts > 0, np.minimum(counts, cap), 0.0)


def balanced_sample_weights(labels: np.ndarray, max_ratio: float = 1.0,
                            num_classes: int = NUM_CLASSES) -> tuple[np.ndarray, dict]:
    """Per-sample sampling weights (sum to 1) and a report.

    All images are kept. A sampler drawing ``num_samples = len(labels)`` indices with
    replacement from these weights yields EXPECTED per-class counts
    ``len(labels) * t_c / sum(t)`` (``effective_counts`` in the report).
    """
    labels = np.asarray(labels).astype(int)
    counts = class_counts(labels, num_classes).astype(np.float64)
    t = effective_class_targets(counts, max_ratio)
    w_class = np.where(counts > 0, t / np.maximum(counts, 1.0), 0.0)     # weight per sample of class c
    w = w_class[labels]
    w = w / w.sum()
    eff = len(labels) * t / t.sum()
    rep = {
        "n_train": int(len(labels)),
        "max_ratio": float(max_ratio),
        "natural_counts": counts.astype(int).tolist(),
        "target_effective_counts": [float(x) for x in t],
        "expected_draws_per_epoch": [float(x) for x in eff],
        "draw_ratio_max_over_min": float(eff[eff > 0].max() / eff[eff > 0].min()),
        "oversampling_factor_per_class": [float(e / c) if c else 0.0 for e, c in zip(eff, counts)],
    }
    return w, rep


def downsample_indices(labels: np.ndarray, max_ratio: float, rng: np.random.Generator,
                       num_classes: int = NUM_CLASSES) -> np.ndarray:
    """method=downsample: sorted row indices keeping t_c images of class c (no replacement)."""
    labels = np.asarray(labels).astype(int)
    counts = class_counts(labels, num_classes)
    t = np.floor(effective_class_targets(counts, max_ratio)).astype(int)
    keep = []
    for c in range(num_classes):
        idx = np.flatnonzero(labels == c)
        if len(idx):
            keep.append(rng.choice(idx, size=min(t[c], len(idx)), replace=False))
    return np.sort(np.concatenate(keep))


def sqrt_sampler_weights(labels: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """imbalance_fix = sqrt_sampler: w_i proportional to 1/sqrt(n_{y_i}) (old arm-B sampler), sums to 1."""
    labels = np.asarray(labels).astype(int)
    counts = np.maximum(class_counts(labels, num_classes), 1).astype(np.float64)
    w = (1.0 / np.sqrt(counts))[labels]
    return w / w.sum()


def source_balanced_factor(sources: np.ndarray) -> np.ndarray:
    """dataset_balanced_sampling: weight 1/n_source per row (equal expected draw per source dataset)."""
    s = pd.Series(sources)
    n = s.map(s.value_counts()).to_numpy(dtype=np.float64)
    return 1.0 / n
