# AGENTS.md — GradeEye Current Pipeline Guide

This file summarizes the active GradeEye architecture after the 2026-11 pipeline reset (legacy files and the previous `AGENTS.md` are archived under `archive/pre_reset_2026-11/`).

## 1. Core Design & Imbalance Policy
- **Four LODO Folds:** `eyepacs`, `aptos`, `messidor2`, `ddr` (split once $80/10/10$ with `split_seed = 1234`; held-out fold `ood_test` is $100\%$ of that dataset, never re-split and never used for selection).
- **Backbones (all four default; restored 2026-11-13):** `convnext_tiny`, `convnext_small`, `deit3_small_patch16_384`, `maxvit_tiny_tf_384`. The 2-arch default was introduced silently by commit `2aa24c2` (2026-11-04) and reversed on owner instruction; `convnext_small` and `maxvit` each get a val-only pilot (`--pilot`, aptos fold, seed 42) before their first matrix runs.
- **Loss & Decoding:** 4-logit CORN (`src/models/corn.py`, `src/losses/corn_loss.py`), EMA weights (`0.999`), step-based 2-phase schedule. Budgets are stated in epochs (phase 1: 5 head-only; phase 2: 30 full fine-tune) and executed as per-fold steps via `schedule.steps_by_fold` (`ceil(n_train/64)` steps/epoch: eyepacs 1125/6750, aptos 6440/38640, messidor2 6560/39360, ddr 5885/35310); `patience: 26` val intervals (~5 epochs), `eval_every: 250`, `min_phase2_steps: 1500`. **Schedule CONFIRMED by pilots 2026-11-07 (cn_t, deit3) and 2026-11-13 (maxvit, convnext_small)** (full aptos budget, val-only: peaks cn_t 0.8547@29,750, deit3 0.8106@32,000, maxvit 0.8530@20,000, cn_s 0.8480@29,000 of 45,080 → 1.5× rule ≤ 38,640 for all four → kept at 30 epochs; details `docs/METHODOLOGY.md` §10.2).
- **Seeds:** `configs/train.yaml` default `seeds: [42]` (required by tests; keeps smoke/pilot single-seed). **Every main-matrix command passes `--seeds 42 43 44` explicitly.**
- **Pools (both plain CORN, pre-registered):**
  - `unbalanced` (`03_train_unbalanced.py`): natural image proportions, **plain CORN (`imbalance_fix: none`)**, no preprocessing (`data.preprocess_mode: none`). Per-threshold class weights (`--set pools.unbalanced.imbalance_fix=class_weights`) and `sqrt_sampler` are optional flags, not part of the comparison.
  - `balanced` (`04_train_balanced.py`): class-balanced sampler (`max_ratio: 1.0`, all images kept, `num_samples == len(train)`), **plain CORN (`imbalance_fix: none`)** — in the matrix as the 3ch pool-comparison arm; combining class weights with the balanced pool raises a `ValueError`.
- **Main Matrix (192 runs; scope re-registered 2026-11-16, supersedes the 2026-11-13 "4ch excluded / 7ch both pools" scope):** stage 1 = `3ch` × `{unbalanced: 03, balanced: 04}` (96 paired runs) → **pool-selection rule** (val-only; `docs/METHODOLOGY.md` §10.1, pre-stated 2026-11-16 before `04` finished) picks pool `W` → stage 2 = `4ch: 05 --pool W` + `7ch: 06 --pool W` (96 runs) — all × 4 archs × 4 folds × 3 seeds. Rule: (1) higher mean `val` QWK over the 48 runs/pool wins if |Δ| ≥ 0.005 (≈1.5× the median within-cell seed SD 0.0034 measured on the completed unbalanced runs); (2) if |Δ| < 0.005, the 16 arch×fold cells (3-seed mean val QWK) are decided by majority, >8 wins; (3) 8–8 → `unbalanced`. `id_test`/`ood_test` never consulted. Run order: new-arch pilots → 03 ✓ (48/48) → 04 → pool decision → segmenter ablation + pools → `05 --pool W` → `06 --pool W`. Class-weight variants are never mixed into matrix tables.
- **Segmenter Ablation (before pools):** 2×2 `{seg.input_enhance: green_clahe | none} × {seg.train_size: 384 | 512}`, judged on segmentation val mean/per-lesion Dice only; winner is re-trained into the canonical folder `runs/segmentation/unet/fgadr_idrid/seed_42`, then `02 --stages pools --yes` builds `seg_v1` pools. Use `--set runs_root=runs/_seg_ablation/<name>` to isolate runs (`src/training/runfolder.py` would otherwise SKIP a different config against the same folder).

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

## 4. The Watchdog (`no_upload/watchdog.sh`) — DO NOT KILL IT
- A process named **`watchdogd`** (and/or `bash no_upload/watchdog.sh`) runs **permanently on this machine by the owner's design**. It is a power-failure watchdog: mains outages/load-shedding are frequent in Bangladesh, and it shuts the PC down safely within ~1 minute so a sudden power cut cannot corrupt the system. **False positives are accepted on purpose** ("better a false positive than a destroyed system").
- **Never kill it, never "clean it up", never treat it as a stray/rogue process.** Previous agents kept killing it and the owner kept reviving it — do not repeat this. It is unrelated to training jobs; it does not hold GPU/RAM or interfere with `00`–`09`.
- If you find it not running, **do not restart it silently either** — mention it to the owner (it may be armed with a shutdown token and run under `sudo`).
- Its config lives in `no_upload/watchdog.sh` (do not upload that directory anywhere; it also holds owner-private tooling).

