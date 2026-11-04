"""Imbalance handling for the two compared runs (pure functions, unit-tested).

unbalanced run : all images in natural proportions + ``imbalance_fix`` (default ``none`` = plain CORN)
    none           plain CORN (default)
    class_weights  per-threshold class-weighted CORN (default method ``inverse_sqrt``; weights from the
                   TRAIN pool of the fold ONLY; (4, 2) table + w_pos/w_neg saved to meta.json)
    sqrt_sampler   sampler with probability proportional to 1/sqrt(n_class)
balanced run   : class-balanced sampler (all images kept, max_ratio default 1.0; or method=downsample),
                 PLAIN CORN, no weights.

Combining class weights (or any other imbalance fix) with the balanced sampler is an ERROR: the two
corrections would multiply and the run would no longer be a clean comparison.
"""
from __future__ import annotations

import numpy as np

from src.data.splits import balanced_sample_weights, source_balanced_factor, sqrt_sampler_weights
from src.losses.class_weights import corn_weight_table

IMBALANCE_FIXES = ("class_weights", "sqrt_sampler", "none")
POOLS = ("unbalanced", "balanced")
NUM_CLASSES = 5


def check_imbalance_config(pool: str, imbalance_fix: str, balanced_method: str = "sampler") -> None:
    if pool not in POOLS:
        raise ValueError(f"pool must be one of {POOLS}, got {pool!r}")
    if imbalance_fix not in IMBALANCE_FIXES:
        raise ValueError(f"imbalance_fix must be one of {IMBALANCE_FIXES}, got {imbalance_fix!r}")
    if pool == "balanced" and imbalance_fix != "none":
        raise ValueError(
            f"imbalance_fix={imbalance_fix!r} cannot be combined with the class-balanced pool "
            f"(method={balanced_method!r}): class weights / extra samplers on top of balanced sampling "
            "are forbidden. Use imbalance_fix=none for the balanced run.")


def class_weight_table_from_train(train_labels: np.ndarray, method: str = "inverse_sqrt",
                                  beta: float = 0.999) -> np.ndarray:
    """(4, 2) [w_neg, w_pos] table computed from the fold's TRAIN labels only (callers must not pass val/test)."""
    return corn_weight_table(np.asarray(train_labels), NUM_CLASSES, method, beta)


def sampling_weights(pool: str, imbalance_fix: str, train_labels: np.ndarray, train_sources: np.ndarray, *,
                     balanced_artifact_weights: np.ndarray | None, balanced_max_ratio: float,
                     dataset_balanced_sampling: bool, recompute_balanced: bool) -> np.ndarray | None:
    """Per-sample sampling probabilities for the training sampler, or None for plain permutation sampling.

    * balanced pool: the saved artefact weights (or recomputed from the actual pool when the pool differs from
      the artefact's, e.g. smoke subsets or extra grading sets);
    * unbalanced + sqrt_sampler: 1/sqrt(n_class);
    * dataset_balanced_sampling (flag): multiplied by 1/n_source so every source dataset is drawn equally often.
    """
    w = None
    if pool == "balanced":
        if recompute_balanced or balanced_artifact_weights is None:
            w, _ = balanced_sample_weights(train_labels, balanced_max_ratio)
        else:
            w = np.asarray(balanced_artifact_weights, dtype=np.float64)
    elif imbalance_fix == "sqrt_sampler":
        w = sqrt_sampler_weights(train_labels)
    if dataset_balanced_sampling:
        f = source_balanced_factor(train_sources)
        w = f if w is None else w * f
        w = w / w.sum()
    return w

