# AGENTS.md — GradeEye Current Pipeline Guide

This file summarizes the active GradeEye architecture after the 2026-11 pipeline reset (legacy files and the previous `AGENTS.md` are archived under `archive/pre_reset_2026-11/`).

## 1. Core Design & Imbalance Policy
- **Four LODO Folds:** `eyepacs`, `aptos`, `messidor2`, `ddr` (split once $80/10/10$ with `split_seed = 1234`; held-out fold `ood_test` is $100\%$ of that dataset, never re-split and never used for selection).
- **Backbones:** Default `[convnext_tiny, deit3_small_patch16_384]`; `convnext_small` and `maxvit_tiny_tf_384` selectable via `--archs`.
- **Loss & Decoding:** 4-logit CORN (`src/models/corn.py`, `src/losses/corn_loss.py`), EMA weights (`0.999`), step-based 2-phase schedule (`configs/train.yaml`).
- **Two Compared Pools (Class Weights OFF by Default):**
  - `unbalanced` (`03_train_unbalanced.py`): natural image proportions, **plain CORN (`imbalance_fix: none`) by default**. Per-threshold class weights (`--set pools.unbalanced.imbalance_fix=class_weights`, default method `inverse_sqrt`, computed from TRAIN labels only) and `sqrt_sampler` are optional flags, not part of the main comparison.
  - `balanced` (`04_train_balanced.py`): class-balanced sampler (`max_ratio: 1.0`, all images kept, `num_samples == len(train)`), **plain CORN (`imbalance_fix: none`)**. Combining class weights with the balanced pool raises a `ValueError`.

## 2. Script Order (`00`–`09`)
All scripts are invoked via `../.venv/bin/python` and accept `--config FILE` and repeatable `--set key=value`:
- `scripts/00_preprocess.py` — Neutral border crop + square pad + resize (`384`), pre-decoded `uint8` memmap cache (`write_png: false` default; requires `--yes`), 256-bit DCT pHash duplicate report, and $80/10/10$ LODO fold manifests.
- `scripts/01_make_balanced.py` — Generates deterministic class-balanced sampling weights (or downsampled manifests) per fold from the `train` split only.
- `scripts/02_train_segmentation.py` — Trains the 5-head U-Net (`MA`, `HE`, `EX`, `SE`, `UNION`) on `FGADR` + `IDRiD` only and generates resumable `uint8` soft-mask pools (`cache/masks/<tag>/`).
- `scripts/03_train_unbalanced.py` — 3-channel RGB grading on the `unbalanced` pool.
- `scripts/04_train_balanced.py` — 3-channel RGB grading on the `balanced` pool.
- `scripts/05_train_4ch.py` — 4-channel grading (`RGB + union` soft mask; requires `--pool unbalanced|balanced`).
- `scripts/06_train_7ch.py` — 7-channel grading (`RGB + MA, HE, EX, SE` soft masks; requires `--pool unbalanced|balanced`).
- `scripts/07_evaluate.py` — Metrics from saved logits (QWK, accuracy, macro-F1, per-class recall, referable-DR & per-threshold AUROC, `id_test` vs `ood_test` gap, 95% bootstrap CIs, separate seed-ensemble table, optional `--tta flip`).
- `scripts/08_calibration.py` — Conditional $\sigma(z_k)$ and cumulative $P(y>k)=\prod_{j\le k}\sigma(z_j)$ calibration (equal-width & adaptive ECE, Brier, BSS vs prevalence, NLL, class-wise ECE, prevalence next to every number; global $T$, per-threshold $T_k$, and per-threshold bias $b_k$ fitted on `val` only, plus analytic $\log(w_{\text{pos}}/w_{\text{neg}})$ for class-weighted runs).
- `scripts/09_report.py` — Completeness-checked CSV + LaTeX tables and figures (`DONE.json` verified; refuses to average partial fold/seed rows; no GPU).

## 3. Run-Folder & `DONE.json` Protocol (`src/training/runfolder.py`)
- Layout: `runs/<stage>/<arch>/<fold>/seed_<seed>/`.
- Advisory kernel lock (`fcntl.flock`) on `<run_dir>/.lock` prevents concurrent runs and releases automatically if a process dies.
- A run is **COMPLETE** iff `DONE.json` exists and every listed output file (`best.pt`, `metrics.json`, `meta.json`, `config.json`, `train_log.csv`, `{val,id_test,ood_test}_logits.npz`) matches its recorded size and SHA-256 hash.
- Any folder with content but no valid `DONE.json` is **PARTIAL**: on rerun, its contents are moved to `runs/_discarded/<timestamp>/` (never deleted) and training restarts from scratch.

