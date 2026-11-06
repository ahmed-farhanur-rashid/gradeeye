# GradeEye — Leave-One-Dataset-Out Diabetic Retinopathy Grading & CORN Calibration

Clean, reproducible, step-based diabetic retinopathy (DR) grading and probability calibration pipeline across four public fundus datasets (`eyepacs`, `aptos`, `messidor2`, `ddr`), with optional multi-task lesion segmentation (`FGADR` + `IDRiD`) for 4-channel and 7-channel inputs.

See [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for the complete thesis-grade methods specification, mathematical definitions, pre-registered decision rules, and limitations.

---

## 1. Environment & Quick Checks

Use the project Python 3.12 virtual environment (`../.venv/bin/python`):

```bash
# Compile check across all modules, scripts, and tools
../.venv/bin/python -m compileall -q src scripts tools

# Fast CPU unit test suite (no slow subprocess tests, no GPU)
../.venv/bin/pytest -m "not slow and not gpu"

# Full test suite (includes subprocess SIGINT & end-to-end report tests)
../.venv/bin/pytest
```

---

## 2. Phase A — Archive & Clean Legacy Files (`--dry-run` Default)

Nothing is ever deleted directly. Old artifacts, docs, scripts, and retired code are moved into `archive/pre_reset_2026-11/` via [tools/archive_and_clean.sh](tools/archive_and_clean.sh):

```bash
# 1. Inspect what would be moved/archived (default: dry-run, changes nothing)
bash tools/archive_and_clean.sh --dry-run

# 2. (Optional) Tag the pre-reset commit before applying
git tag -a pre-reset-2026-11 -m "state before the 2026-11 pipeline reset"

# 3. Apply the archival and cleanup
bash tools/archive_and_clean.sh --apply
```

---

## 3. Phase B — Data Preprocessing, Pre-Decoded Cache, Splits & Balancing

All settings live in [configs/data.yaml](configs/data.yaml) and can be overridden on the command line via `--set key=value`.

- **Neutral preprocessing (`00_preprocess.py`):** Border-crop the retinal disc, pad to square (`square_mode: pad`), and resize to `384x384`. Ben Graham subtraction and CLAHE are **not** baked into the saved pixels; they are online flags (`data.preprocess_mode: none | ben_graham | clahe | ben_graham_clahe`).
- **Pre-decoded cache (`write_png: false` default):** Decodes images once into per-dataset `N x H x W x 3` `uint8` `.npy` memmap arrays (`data/processed/cache/<ds>_rgb.npy`) plus 256-bit DCT perceptual hashes (`<ds>_phash.npy`). Prints the estimated cache size and free disk space and requires `--yes` before writing.
- **Splits & LODO folds:** Pools each dataset's official splits and splits **once** `80/10/10` (`split_seed: 1234`, grouped by patient/exam + within-dataset pHash duplicates, stratified by ICDR grade). Cross-dataset pHash duplicates are excluded according to `cross_dup_policy` (default `exclude_all`). For each held-out fold $F \in \{\text{eyepacs}, \text{aptos}, \text{messidor2}, \text{ddr}\}$:
  - `train`: 80% parts of the other 3 datasets
  - `val`: 10% parts of the other 3 datasets (stratified cap `val_max_images: 4000`)
  - `id_test`: 10% parts of the other 3 datasets
  - `ood_test`: 100% of held-out dataset $F$ (all official splits pooled, never re-split)

```bash
# 1. Inspect raw dataset label mappings, class counts, and cache size estimate (dry-run, read-only)
../.venv/bin/python scripts/00_preprocess.py --dry-run

# 2. Build pre-decoded memmap cache, pHash duplicate report, and LODO fold manifests
../.venv/bin/python scripts/00_preprocess.py --yes

# 3. Generate class-balanced training sampling weights (method=sampler, max_ratio=1.0 default)
../.venv/bin/python scripts/01_make_balanced.py
# Optional settings:
../.venv/bin/python scripts/01_make_balanced.py --max-ratio 3.0
../.venv/bin/python scripts/01_make_balanced.py --method downsample
```

---

## 4. Micro-Batch Probing & Segmentation (`02_train_segmentation.py`)

```bash
# Probe largest safe micro-batch per backbone on the local GPU and write batch_sizes.json
../.venv/bin/python tools/find_batch_size.py

# Dry-run segmentation training + soft-mask pool disk estimate
../.venv/bin/python scripts/02_train_segmentation.py --dry-run

# Smoke test segmentation (tiny subset, 2 epochs, 64 pool rows/dataset -> runs/_smoke)
../.venv/bin/python scripts/02_train_segmentation.py --smoke

# Full 5-head U-Net (MA, HE, EX, SE, UNION) training on FGADR + IDRiD and uint8 soft-mask pool generation
../.venv/bin/python scripts/02_train_segmentation.py --yes

# Optional higher-resolution segmenter (512 train/infer, 256 mask cache)
../.venv/bin/python scripts/02_train_segmentation.py --set seg.train_size=512 pool.mask_cache_size=256 --yes
```

---

## 5. Phase C — Grading Runs (`03`..`06`)

Defaults live in [configs/train.yaml](configs/train.yaml) and per-backbone recipes in `configs/archs/<arch>.yaml`:
- Default `archs`: `[convnext_tiny, deit3_small_patch16_384]` (`convnext_small` and `maxvit_tiny_tf_384` selectable via `--archs`).
- Default `seeds`: `[42]` in the config (keeps `--smoke` / `--pilot` / `--profile` single-seed); **every main-matrix command passes `--seeds 42 43 44` explicitly**.
- **The main matrix trains on the `unbalanced` pool only** (pre-registered: [docs/METHODOLOGY.md](docs/METHODOLOGY.md) §10.1 — natural proportions, plain CORN, no preprocessing):
  - `unbalanced` ([scripts/03_train_unbalanced.py](scripts/03_train_unbalanced.py)): all images in natural proportions, **plain CORN (`imbalance_fix: none`)**, `data.preprocess_mode: none`. Optional flags (not part of the matrix): `--set pools.unbalanced.imbalance_fix=class_weights` (default method `inverse_sqrt`; writes `(4, 2)` weight table and `w_pos_over_w_neg` to `meta.json`) or `sqrt_sampler`.
  - `balanced` ([scripts/04_train_balanced.py](scripts/04_train_balanced.py)): class-balanced sampler (`max_ratio: 1.0`, all images kept, `num_samples == len(train)`) — **optional extra, outside the default matrix**; any balanced ablation is reported separately. Combining it with `imbalance_fix != none` raises a `ValueError`.
- **Selection metric:** `schedule.select_metric: qwk` (default) or `qwk_per_source_mean` (unweighted mean of validation QWK across the 3 source datasets). `ood_test` and `id_test` are evaluated **once** at the natural end of training using the best EMA checkpoint and are never used for selection.

```bash
# Dry-run matrix inspection (prints SKIP / RUN / RESTART / FORCE / LOCKED per run)
../.venv/bin/python scripts/03_train_unbalanced.py --seeds 42 43 44 --dry-run
../.venv/bin/python scripts/04_train_balanced.py --dry-run          # optional extra, outside the matrix

# Smoke test on CPU/GPU (writes to runs/_smoke)
../.venv/bin/python scripts/03_train_unbalanced.py --smoke --archs convnext_tiny --folds aptos --seeds 42

# Short throughput / GPU utilization profile (writes to runs/_profile, no DONE.json)
../.venv/bin/python scripts/03_train_unbalanced.py --profile --archs convnext_tiny --folds aptos --seeds 42

# Validation-only pilot run to confirm the step schedule (never opens id_test / ood_test; writes to runs/_pilot)
../.venv/bin/python scripts/03_train_unbalanced.py --pilot

# ---- Main matrix (unbalanced, natural distribution, plain CORN) ------------------------------
# 3ch:  3 seeds x 2 backbones x 4 folds = 24 runs
../.venv/bin/python scripts/03_train_unbalanced.py --seeds 42 43 44
# 4ch (RGB + union mask) and 7ch (RGB + MA, HE, EX, SE masks): pool pre-registered as unbalanced
../.venv/bin/python scripts/05_train_4ch.py --pool unbalanced --seeds 42 43 44
../.venv/bin/python scripts/06_train_7ch.py --pool unbalanced --seeds 42 43 44

# ---- Optional extras (NOT part of the default matrix; reported separately if run) -----------
../.venv/bin/python scripts/04_train_balanced.py --seeds 42
../.venv/bin/python scripts/03_train_unbalanced.py --set pools.unbalanced.imbalance_fix=class_weights
```

---

## 6. Phase D — Evaluation, Calibration & Reporting (`07`..`09`)

All three analysis scripts operate on saved logits from completed runs (`DONE.json` verified) and require **no GPU** (except `07_evaluate.py --tta flip`).

```bash
# 07: Single-model metrics, referable-DR & per-threshold AUROC, id_test vs ood_test gap,
#     95% bootstrap CIs, and separate seed-ensemble table -> reports/eval/
../.venv/bin/python scripts/07_evaluate.py

# Optional 4-view flip TTA on id_test and ood_test (requires model forward pass)
../.venv/bin/python scripts/07_evaluate.py --tta flip

# 08: Conditional & cumulative CORN calibration (equal-width ECE, adaptive ECE, Brier, NLL,
#     Brier skill score vs prevalence, class-wise ECE, prevalence next to every number;
#     global T, per-threshold T_k, per-threshold bias b_k fitted on val only, plus analytic
#     log(w_pos/w_neg) prior shift for class-weighted runs) -> reports/calibration/
../.venv/bin/python scripts/08_calibration.py --bootstrap 200 --bootstrap-by patient

# 09: Publication CSV + LaTeX tables and figures (reliability diagrams, per-fold QWK with CIs,
#     5x5 confusion matrices); refuses to average partial fold/seed rows -> reports/paper/
../.venv/bin/python scripts/09_report.py
```
