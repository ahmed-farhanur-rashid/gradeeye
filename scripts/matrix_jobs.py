#!/usr/bin/env python3
"""Declarative definition of every training run in the redo experiment.

One job == one (variant, arch, lodo fold, seed) triple.  Jobs are sorted by
``priority`` (lower runs first) so that if the runbook is interrupted we
have already banked the highest-value results.

Blocks
------
A  Segmentation-channel delta: {3ch, 4ch-union, 7ch-per-lesion} x 5 backbones
   x 4 folds on the BALANCED splits (same data regime as the August arm A,
   so the channel delta is measured against the August numbers directly).
   Jobs whose checkpoint already exists (August `baseline_3ch`) are still
   emitted so the evaluator runs and records them — training is skipped.

B  Class-imbalance arms at constant everything-else:
     A = full deletion-to-3x       (= the Block-A 3ch-balanced jobs, reused)
     B = all images, sqrt sampler  (baseline_3ch_unbalanced)
     C = all images, capped sampler (arm_c_capped_sampler)
   Only the runs that are missing are emitted here; arm A contributes zero
   new training.

C  Seed sensitivity: seeds {43, 44} x 4 folds x {3ch-unbalanced, 7ch}
   on convnext_tiny.  Seed 42 rows come from blocks A/B.

Priority bands (lower = earlier):
   10-19  evaluate existing August checkpoints (no training, minutes)
   20-29  Block A on convnext_tiny  — the headline delta
   30-39  Block A 3ch for the two never-run backbones
   40-49  Block A on deit3
   50-59  Block B (arm C / arm B)
   60-69  Block A on convnext_small
   70-79  Block A on swinv2
   80-89  Block A on maxvit (most expensive — drop target)
   90-99  Block C (seeds) — first to go if time runs out
"""
from __future__ import annotations

from pathlib import Path

ARCHS = [
    "convnext_tiny",
    "deit3_small_patch16_384",
    "convnext_small",
    "swinv2_base_window12to24_192to384",
    "maxvit_tiny_tf_384",
]
FOLDS = ["eyepacs", "aptos", "messidor2", "ddr"]
SEED = 42

VARIANT_4CH = "four_ch_union"
VARIANT_7CH = "seven_ch_lesions"
VARIANT_ARMC = "arm_c_capped_sampler"

EXPERIMENT_BAL = "baseline_3ch"                  # matches the August tree
EXPERIMENT_UNBAL = "baseline_3ch_unbalanced"      # matches the August tree

# Priority band per (block, arch) — see module docstring.
_BAND = {
    ("A", "convnext_tiny"): 20,
    ("A", "deit3_small_patch16_384"): 40,
    ("A", "convnext_small"): 60,
    ("A", "swinv2_base_window12to24_192to384"): 70,
    ("A", "maxvit_tiny_tf_384"): 80,
}


def _job(block: str, arch: str, fold: str, variant: str | None,
         experiment: str | None, lodo_dir: str, seed: int = SEED,
         priority: int | None = None, note: str = "") -> dict:
    """Build one job dict.

    For a variant job, ``experiment`` is None because the variant yaml sets
    its own log_dir/checkpoint_dir (all folds share the dir, distinguished
    by run_name).  For a baseline job the experiment scopes
    ``saved/{logs,checkpoints}/<experiment>/<fold>/<arch>/``.
    """
    holdout = fold
    if priority is None:
        priority = _BAND.get((block, arch), 50)
    return {
        "id": f"{block}_{_short(variant) or '3ch'}_{_short(arch)}_{holdout}"
              + (f"_s{seed}" if seed != SEED else ""),
        "block": block,
        "arch": arch,
        "fold": holdout,
        "variant": variant,
        "experiment": experiment,
        "model_config": f"configs/models/{arch}.yaml",
        "variant_config": (f"configs/variants/{variant}.yaml"
                           if variant else None),
        "lodo_config": f"{lodo_dir}/{holdout}.yaml",
        "seed": seed,
        "priority": priority,
        "note": note,
    }


def _short(arch: str | None) -> str:
    if arch is None:
        return ""
    return {
        "convnext_tiny": "cn_t",
        "convnext_small": "cn_s",
        "deit3_small_patch16_384": "deit3",
        "swinv2_base_window12to24_192to384": "swinv2",
        "maxvit_tiny_tf_384": "maxvit",
        VARIANT_4CH: "4ch",
        VARIANT_7CH: "7ch",
        VARIANT_ARMC: "armC",
    }.get(arch, arch)


def build_jobs() -> list[dict]:
    jobs: list[dict] = []

    # ── Block A ────────────────────────────────────────────────────────────
    # 3ch baseline on balanced splits (some already exist from August).
    for arch in ARCHS:
        for fold in FOLDS:
            jobs.append(_job("A", arch, fold, None, EXPERIMENT_BAL,
                             "configs/lodo_balanced",
                             priority=_BAND[("A", arch)] - 1,
                             note="arm A = balanced 3ch baseline"))

    # The channel delta itself: 4ch-union and 7ch-per-lesion.
    #
    # ORDER OVERRIDE (not a drop): swinv2's 4ch/7ch cells are the most
    # expensive in the matrix — phase2 measured at 16.8 min/epoch
    # (saved/logs/baseline_3ch/aptos/swinv2*/*_phase2_*_train_log.csv),
    # i.e. 4-6 h/job x 8 jobs — so they are given priority LAST and every
    # other cell in the experiment banks before them.  An earlier version of
    # this file dropped those 8 jobs outright (ladder item 1, 2026-09-28
    # 11:45); the owner reversed it the same day: no job is dropped unless
    # the measured projection makes it unavoidable, because a hole in the
    # design costs more than a late cell.  If time runs out, the gap is the
    # cells at the tail of the queue, and section 5.1 prints them as
    # `n/4` / `—` rather than averaging a biased subset.
    LAST_BAND = {"swinv2_base_window12to24_192to384": 99}
    for arch in ARCHS:
        for variant in (VARIANT_4CH, VARIANT_7CH):
            for fold in FOLDS:
                jobs.append(_job("A", arch, fold, variant, None,
                                 "configs/lodo_balanced",
                                 priority=LAST_BAND.get(
                                     arch, _BAND[("A", arch)])))

    # ── Block B ────────────────────────────────────────────────────────────
    # Arm B (all images + sqrt sampler) on convnext_tiny already exists from
    # August; deit3 never ran unbalanced, so emit it.
    for arch in ("convnext_tiny", "deit3_small_patch16_384"):
        for fold in FOLDS:
            jobs.append(_job("B", arch, fold, None, EXPERIMENT_UNBAL,
                             "configs/lodo_unbalanced",
                             priority=50,
                             note="arm B = all images + sqrt sampler"))
        # Arm C = all images + capped 3x sampler.
        for fold in FOLDS:
            jobs.append(_job("B", arch, fold, VARIANT_ARMC, None,
                             "configs/lodo_unbalanced",
                             priority=51,
                             note="arm C = all images + capped 3x sampler"))

    # ── Block C ────────────────────────────────────────────────────────────
    for seed in (43, 44):
        for fold in FOLDS:
            jobs.append(_job("C", "convnext_tiny", fold, None,
                             EXPERIMENT_UNBAL, "configs/lodo_unbalanced",
                             seed=seed, priority=95,
                             note="seed sensitivity"))
            jobs.append(_job("C", "convnext_tiny", fold, VARIANT_7CH, None,
                             "configs/lodo_balanced", seed=seed, priority=96,
                             note="seed sensitivity"))

    jobs.sort(key=lambda j: (j["priority"], j["block"], j["arch"],
                             j["variant"] or "", j["fold"], j["seed"]))
    seen, deduped = set(), []
    for j in jobs:
        if j["id"] in seen:
            continue
        seen.add(j["id"])
        deduped.append(j)
    return deduped


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--block", action="append", choices=list("ABC"))
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    jobs = build_jobs()
    if args.block:
        jobs = [j for j in jobs if j["block"] in args.block]
    print(f"{len(jobs)} jobs")
    if args.list:
        for j in jobs:
            print(f"  p{j['priority']:02d} {j['id']:45s} {j['note']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
