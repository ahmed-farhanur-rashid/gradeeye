# GradeEye — Methodology Raw Inventory (Paper Handover)

**Purpose:** single source of verified facts for writing the paper's methodology. Every number below was read from disk on **2026-11-27** (configs, fold manifests, run artifacts). Source is tagged next to each block. **Results sections are intentionally left empty** — they are filled after `07`/`08`/`09` complete (see §11).

- **Repo:** `/home/ahmed-farhanur-rashid/my-projects/gradeeye`
- **Git HEAD at verification:** `91ab460` (working tree clean)
- **Python:** `../.venv` (Python 3.12), CUDA GPU 15.47 GiB
- **Narrative companion:** `docs/METHODOLOGY.md` (full protocol rationale); this file is the fact table.
- **Raw dataset/label inventory (pre-cleaning):** `reports/raw_inventory.md` (verified 2026-11-04; 109,069/109,069 images PIL-verified, label-file exclusions per dataset).

---

## 1. Datasets

Sources: `reports/raw_inventory.md`, `data/processed/manifests/*.csv` (counts re-counted 2026-11-27).

| Key | Role | Graded images | Label source / cleaning |
|---|---|---:|---|
| `eyepacs` | LODO fold 1 | 88,702 | `trainLabels.csv` (35,126) + `testLabels.csv.csv` (53,576, has labels, Usage column present); 2 raw files ungradable dropped → 88,702 |
| `aptos` | LODO fold 2 | 3,662 | `train.csv` (Kaggle test1,928 unlabelled → unused) |
| `messidor2` | LODO fold 3 | 1,744 | `messidor_data.csv`; 4 rows `adjudicated_gradable=0`/empty grade dropped |
| `ddr` | LODO fold 4 | 12,522 | `train/valid/test.txt`; **grade 5 (ungradable) dropped**: 575+230+346 = 1,151 rows |
| `idrid` | extra grading (unused in matrix) | 516 | Disease Grading train 413 + test 103; `train_`/`test_` id prefixes avoid collision |
| `fgadr` | segmenter + extra grading (unused in matrix) | 1,842 | `DR_Seg_Grading_Label.csv` (all rows kept) |
| `idrid_seg` | segmenter masks only | 81 | IDRiD Segmentation set (54 train + 27 official test) |
| **Total verified active** | | **109,069** | PIL verify: 0 failures (`reports/raw_inventory.md`) |

**Class distributions (ICDR 0–4)** — `data/processed/manifests/*.csv`, recounted 2026-11-27:

| dataset | 0 | 1 | 2 | 3 | 4 | n |
|---|---:|---:|---:|---:|---:|---:|
| eyepacs | 65,343 | 6,205 | 13,153 | 2,087 | 1,914 | 88,702 |
| aptos | 1,805 | 370 | 999 | 193 | 295 | 3,662 |
| messidor2 | 1,017 | 270 | 347 | 75 | 35 | 1,744 |
| ddr | 6,266 | 630 | 4,477 | 236 | 913 | 12,522 |
| idrid | 168 | 25 | 168 | 93 | 62 | 516 |
| fgadr | 101 | 212 | 595 | 647 | 287 | 1,842 |

All four LODO sources are strongly imbalanced toward grade 0 (and grade 2); grade 3 is the rarest class in every dataset.

## 2. Preprocessing & caching

Source: `configs/data.yaml`, `scripts/00_preprocess.py`.

- **Neutral preprocessing only** (no Ben-Graham/CLAHE baked into data): border crop where border ratio > `crop_thresh_ratio: 0.08`, **square pad** (`square_mode: pad`, aspect preserved), resize to **384×384** (`image_size: 384`).
- Storage: **pre-decoded `uint8` memmap cache** (`write_png: false`, `data.backend: memmap`); PNG export disabled by default. 12 decode workers, 1,024-row durability chunks.
- **Online (per-batch) modes exist but are OFF**: `data.preprocess_mode: none` for all matrix runs (grading inputs are never CLAHE/Ben-Graham-processed; segmenter input enhancement is separate, §7).
- **Dedup:** 256-bit DCT perceptual hash per image (`data/processed/cache/*_phash.npy`), Hamming threshold **8**. Report: `data/processed/reports/dup_report.json` (+ `dup_pairs.csv`, `dup_sample_pairs.csv`): 109,069 images hashed; at threshold 8 → **130 cross-dataset** and **346 within-dataset** flagged pairs; report marked *UNVERIFIED — inspect sample pairs before trusting*.
- **Cross-dup policy:** `cross_dup_policy: exclude_all`. All four `fold_meta.json` record `excluded_train_rows: 0, excluded_eval_rows: 0` — no pair met exclusion criteria at build time; manifests therefore contain all graded images of each split.

## 3. Splits & LODO folds

Source: `configs/data.yaml`, `data/processed/folds/<fold>/{train,val,id_test,ood_test,extra_train}.csv` + `fold_meta.json` (each manifest carries its SHA-256).

- **Split once per dataset**, independent of training seeds: `split_seed: 1234`, `split_fractions: [0.8, 0.1, 0.1]` (train / val / id_test), group-aware (`group_key`, `split_group` columns): messidor2 grouped by **date** (`messidor2_group: date`; no eye-pair id shipped), DDR grouped by **filename pair** (`ddr_group_from_filename: true`, marked UNVERIFIED in config), eyepacs by patient (`patient_id` present).
- **Val cap:** `val_max_images: 4000` stratified cap per fold's val (fixed seed).
- **LODO construction for fold F:**
  - `train` = 80% splits of the **other three** datasets
  - `val` = 10% splits of the **other three** (capped ≈4,000) → **model selection uses in-distribution val QWK only**
  - `id_test` = the other three datasets' 10% held-out splits → **in-distribution test**
  - `ood_test` = **100% of the held-out dataset F, never re-split** → **out-of-distribution test**
  - `extra_train` = idrid + fgadr full sets — **present but UNUSED** (`data.extra_grading_sets: []` in all matrix runs)

Exact manifest row counts (2026-11-27):

| fold F | train (n, sources) | val | id_test | ood_test (= F) | extra_train (unused) |
|---|---|---:|---:|---:|---:|
| eyepacs | 14,338 (aptos 2,930 + messidor2 1,392 + ddr 10,016) | 1,793 | 1,797 | **88,702** | 2,290 |
| aptos | 82,372 (eyepacs 70,964 + messidor2 1,392 + ddr 10,016) | 4,001 | 10,299 | **3,662** | 2,358 |
| messidor2 | 83,910 (eyepacs 70,964 + aptos 2,930 + ddr 10,016) | 4,001 | 10,487 | **1,744** | 2,358 |
| ddr | 75,286 (eyepacs 70,964 + aptos 2,930 + messidor2 1,392) | 4,000 | 9,412 | **12,522** | 2,358 |

**Never touched during training/selection:** `id_test`, `ood_test` (read only by `07`/`08`). Selection metric: `schedule.select_metric: qwk` on **val** (`ood_test is never used` — config comment).

## 4. Grading models

Source: `configs/train.yaml`, `configs/archs/*.yaml`, `batch_sizes.json`, `src/models/grader.py`, `src/losses/corn_loss.py`.

- **Four backbones** (default, restored 2026-11-13 after silent 2-arch regression in `2aa24c2`): `convnext_tiny`, `convnext_small`, `deit3_small_patch16_384`, `maxvit_tiny_tf_384`. ImageNet-pretrained (`model.pretrained: true`), input 384×384.
- **Task:** 4-logit **CORN ordinal regression** (grades 0–4) — `src/losses/corn_loss.py`; no softmax head.
- **Decoding rule** (used everywhere, stated in `07` docstring, implemented `scripts/07_evaluate.py:42-51`): cumulative probabilities `cumprod(σ(z_k)) > 0.5`, summed → predicted grade.
- **Input channels:** 3 (RGB, stages `03`/`04`), 4 (RGB+union mask, `05`), 7 (RGB+4 lesion masks, `06`). Extra-channel stems **zero-initialised** (`model.extra_chan_init: zero`; `grader.py` copies the 3-ch stem weights and zeroes the extra input channels → extra channels contribute 0 at step 0; any accuracy delta is learned, not initialised).
- **Batching:** `optim.effective_batch: 64` for every arch (micro × accumulation from `batch_sizes.json`): convnext_tiny 64×1, deit3 64×1, convnext_small 32×2, maxvit 32×2 (measured fit on the 15.47 GiB GPU, 10% VRAM margin; file also records `in_chans: 7` from the 7ch fit).
- **Optimiser:** fused AdamW, `weight_decay 0.01` (excluded on norm/bias/1-D params), `grad_clip 1.0`, `ema_decay 0.999` (all reported metrics use EMA weights), layer-wise LR decay OFF, mixup OFF.
- **Precision/speed:** bf16 autocast, TF32, `torch.compile` ON.

## 5. Training protocol (per run)

Source: `configs/train.yaml` `schedule:` block; pilots `runs/_pilot/*/aptos/seed_42/pilot_summary.json` (all four exist).

- **Two phases, budgets stated in epochs, executed as exact per-fold optimiser steps** (`schedule.steps_by_fold`, applied at runtime by `src/training/engine.py:282`):

| fold | steps/epoch = ⌈n_train/64⌉ | phase 1 (5 epochs, head only) | phase 2 (30 epochs, full fine-tune) | total |
|---|---:|---:|---:|---:|
| eyepacs | 225 | 1,125 | 6,750 | 7,875 |
| aptos | 1,288 | 6,440 | 38,640 | 45,080 |
| messidor2 | 1,312 | 6,560 | 39,360 | 45,920 |
| ddr | 1,177 | 5,885 | 35,310 | 41,195 |

- Phase 1: backbone frozen, head LR `1e-3`, warmup 30 steps. Phase 2: full fine-tune, cosine decay with per-backbone √-scaled LRs, warmup 200 steps (rationale: `docs/METHODOLOGY.md` §7/§11).
- **Early stopping:** validate every `eval_every: 250` steps on EMA weights; `patience: 26` eval intervals (≈5 epochs on the 82k/84k folds; window 6,500 steps — on the 14k eyepacs fold the window exceeds the budget → eyepacs always runs full budget = `natural_end: max_steps`); `min_phase2_steps: 1500` floor; `log_every: 50`.
- **Budget confirmation (pre-registered):** four validation-only pilots (aptos, seed 42, patience disabled): peaks cn_t 0.8547@29,750, deit3 0.8106@32,000 (2026-11-07), maxvit 0.8530@20,000, cn_s 0.8480@29,000 (2026-11-13) — all ≤ configured 30-epoch budget → schedule unchanged (`docs/METHODOLOGY.md` §10.2).
- **Seeds:** matrix commands pass `--seeds 42 43 44` explicitly (3 seeds × 4 archs × 4 folds = 48 runs/stage). Split seed 1234 is separate and fixed.
- **Augmentation:** GPU, geometric + photometric (`src/training/augment.py`), enabled; no mixup.

## 6. Class-imbalance pools (stage 1 of the matrix)

Source: `configs/data.yaml` `balanced:`, `configs/train.yaml` `pools:`, `src/data/balanced.py`, `data/processed/balanced/sampler_r1/`, `docs/METHODOLOGY.md` §10.1.

| pool | mechanism | loss |
|---|---|---|
| `unbalanced` | natural image proportions, no sampler | **plain CORN** (`imbalance_fix: none`) |
| `balanced` | `method: sampler`, `max_ratio: 1.0` — **all images kept**, WeightedRandomSampler with replacement, `num_samples == len(train)` (equal expected draws per class) | **plain CORN** (`imbalance_fix: none`) |

- Balanced artifacts: `data/processed/balanced/sampler_r1/<fold>/{weights.npy, balanced_meta.json}` (records source `train.csv` SHA-256).
- `class_weights` / `sqrt_sampler` exist as flags but are **never** part of the matrix.
- **Pool-selection rule** (pre-stated 2026-11-16, before `04` finished; val-only, never id/ood): (1) higher mean val QWK over the 48 runs/pool wins if |Δ| ≥ 0.005 (grounded: median within-arch×fold seed SD 0.0034, mean seed range 0.0064); (2) else 16-cell arch×fold majority; (3) 8–8 → unbalanced.
- **Decision (applied 2026-11-18, recorded in `docs/METHODOLOGY.md` §10.1):** mean val QWK **unbalanced 0.84814 vs balanced 0.81561** (Δ = −0.03252 ≥ 0.005) → **stage 1 decided: W = unbalanced** (cell count 16–0, for the record only). → stages `05`/`06` run with `--pool unbalanced`.

## 7. Segmenter & soft-mask channels (stages 2)

Source: `configs/segmentation.yaml`, `runs/segmentation/unet/fgadr_idrid/seed_42/{config,meta,metrics}.json`, `data/processed/cache/masks/seg_v1/pool_meta.json`, `runs/_seg_ablation/*/.../metrics.json`.

- **One 5-head U-Net** (heads MA, HE, EX, SE, UNION), ImageNet-pretrained `efficientnet_b4` encoder — trained **once**, serves both 4ch and 7ch arms. DDR segmentation masks excluded (GT sparsity audit).
- **Seg data:** FGADR + IDRiD segmentation only. Splits (`meta.json`): **train 1,519** (fgadr 1,473 + idrid 46), **val 193** (185+8), **test 211** (184+27); `split_seed: 1234`.
- **Seg training:** batch 12, LR 1e-4, wd 1e-4, warmup 2 epochs, max 100 epochs, min 20, **patience 15 on val mean Dice**, EMA 0.999, cosine per-step, `pos_weight` per head capped at 1000; loss = `0.5·BCEWithLogits(pos_weight) + 0.5·SoftDice` averaged over 5 heads; input enhancement: green-channel CLAHE (clip 2.0, 8×8 tiles) **on segmenter input only** (grading inputs stay neutral).
- **Ablation (pre-registered 2×2, judged on segmentation val mean Dice only, seed 42, isolated `runs_root=runs/_seg_ablation/<name>`):**

| | 384 | 512 |
|---|---|---|
| green_clahe | 0.1996 (test 0.1948) | 0.2097 (0.1988) |
| none | 0.2082 (0.1987) | **0.2222 (0.2102)** ← winner |

  → **winner = `none` + 512**; CLAHE hurt at both sizes, 512 helped at both settings (same ranking on val and test).
- **Canonical production segmenter:** retrained winner at `runs/segmentation/unet/fgadr_idrid/seed_42/` (`enhance: none`, `train_size: 512`): **best val mean Dice 0.2178 @ epoch 75, test 0.2068**, early_stop @90 epochs, wall 2,162 s, `DONE.json` valid.
- **Soft-mask pools (`02 --stages pools`):** un-thresholded probabilities quantised `uint8` `round(255·σ(z))`, cache size 384, tag **`seg_v1`** (`data.mask_tag` in train.yaml matches). One pass writes all 5 heads for all 6 cached datasets: **30 files, `(N,384,384)` uint8, 74.84 GiB**, row counts = manifest counts (eyepacs 88,702 … fgadr 1,842). Provenance: `pool_meta.json` records canonical checkpoint SHA-256 `2c7b683109103a2aa88d7965317e06178149ddd11c94eac57ce185c48e447afd`, all datasets `done: true`. Resumable chunk trackers (`*_pool_status.npy`) present by design.
- **Channel usage:** `05` (4ch) = RGB + `union`; `06` (7ch) = RGB + `ma, he, ex, se`. Both consume the same `seg_v1` cache.

## 8. Experiment matrix (what was run)

**Design (re-registered 2026-11-16):** stage 1 = `3ch` × {unbalanced `03`, balanced `04`} (96 paired runs) → pool rule (§6) picks `W` → stage 2 = `4ch: 05 --pool W` + `7ch: 06 --pool W` (96 runs). Total **192 runs** = 4 arms × 4 archs × 4 folds × 3 seeds. Scripts: `03`/`04`/`05`/`06` respectively.

Status as of **2026-11-27 12:43** (final verification, recounted from disk):

| stage | arm | DONE | natural_end (early_stop / max_steps) | id_test QWK range (mean) | NaN |
|---|---|---:|---|---|---:|
| `unbalanced` | 3ch pool A | **48/48** | 36 / 12 | 0.7734–0.9319 (0.8498) | 0 |
| `balanced` | 3ch pool B | **48/48** | 36 / 12 | 0.6921–0.9292 (0.8226) | 0 |
| `4ch_unbalanced` | RGB+union @ W | **48/48** | 33 / 15 | 0.7755–0.9287 (0.8492) | 0 |
| `7ch_unbalanced` | RGB+4 masks @ W | **48/48** | 35 / 13 | 0.7813–0.9277 (0.8495) | 0 |

- `max_steps` on eyepacs is **by design** (patience window > budget, §5); other folds early-stop. Last run of the project finished **2026-11-27T12:34:21**.
- Val QWK means (for the record, matches §6's pool decision): unbalanced **0.8481**, balanced **0.8156**, 4ch **0.8503**, 7ch **0.8504**.
- **Timing** (pure per-run `elapsed_sec` from `train_log.csv`, 48 runs/stage): 3ch-unbalanced median 77.9 min / sum 70.2 h; 3ch-balanced median 52.8 min / sum 50.0 h (faster because worse models trip patience sooner); 4ch median 73.9 min / sum 74.9 h; **7ch median 87.1 min / sum 80.2 h** (4 mask files add ~7% I/O vs 4ch). Wall spans (start→last DONE, include pauses): `04` 53.3 h, `05` 78.0 h.
- **Integrity:** a run is COMPLETE iff `DONE.json` lists every output with size + SHA-256: for grading runs the 8 files are `best.pt, config.json, meta.json, metrics.json, train_log.csv, val_logits.npz, id_test_logits.npz, ood_test_logits.npz`. **All 192 runs re-verified 2026-11-27 12:43 (0 corrupt, 0 NaN).** Partials are auto-archived to `runs/_discarded/<ts>/` on rerun (owner deletes them at project end).

## 9. Evaluation & analysis plan (post-training)

| step | script | input | output | notes |
|---|---|---|---|---|
| metrics | `07_evaluate.py` | **saved logits** (`*_logits.npz`) — no model re-run, CPU | `results/eval/{single_model_metrics,id_vs_ood_gap,seed_summary,seed_ensemble_metrics}.csv` (+ `results/eval/tta/…` flip caches) | QWK, accuracy, macro-F1, per-class recall/F1/precision, referable-DR AUROC (y≥2) + per-threshold AUROC; **95% bootstrap CIs, 200 resamples, by patient cluster**; seed ensembles in separate files, never mixed with single-model rows; CORN decode rule §4. Default stages = explicit list (`unbalanced balanced 4ch_unbalanced 7ch_unbalanced`) to avoid `_smoke`/`_seg_ablation` folders; `--tta flip` emits separate `tta=flip` rows (run **before** weights move to `models/`) |
| calibration | `08_calibration.py` | same logits + `meta.json` | `results/calibration/` *(owner instruction 2026-11-27; pass `--out results/calibration`)* | conditional `σ(z_k)` and cumulative `∏σ(z_j)` calibration; methods fitted **on val only**: raw, global T, per-threshold T_k, per-threshold bias b_k, analytic prior shift (class-weighted runs); metrics: equal-width ECE, adaptive ECE, Brier + skill score, NLL, classwise ECE, prevalence shown next to every number; bootstrap CIs |
| tables/figures | `09_report.py` | runs + `results/calibration/` (pass `--cal-dir results/calibration`) | tables `results/paper/`, figures `docs/figures/` | `completeness_table`, `lodo_results` (per-fold + 4-fold LODO, CSV+LaTeX), `calibration_table`, figures: reliability diagrams, QWK-by-fold with CIs, confusion matrices. Refuses partial rows (`INCOMPLETE (k/4 folds)` → NaN, never a mean over a subset) |

- **TTA:** **not run** — `eval.tta_flip: false` (config). Optional post-hoc: `07 --tta flip` re-runs `best.pt` on id/ood with h/v/hv flip averaging (~2–4 h GPU). Not required; if used it is reported as a separate `tta=flip` rows, never mixed with `tta=none`.
- **Test sets:** `id_test`/`ood_test` are read only here — never during training, selection, or calibration fitting (calibration fits on `val` only).
- **Split coverage of calibration metrics** (as implemented, `08_calibration.py:61-94`): calibrators **fit on `val` only** (10% of the fold's *training* datasets = in-fold); metrics then reported **separately for all three splits** — `val` (the fit split itself, no CI), `id_test` (in-fold, unseen patients, patient-cluster bootstrap CI), `ood_test` (**out-of-fold**: the LODO held-out dataset, CI). The `id_test`↔`ood_test` gap shows whether a calibrator fitted on in-fold val transfers to the unseen dataset; `calibration_summary.csv` carries one row per (run, split, method).

## 10. Reproducibility facts

- Run layout: `runs/<stage>/<arch>/<fold>/seed_<seed>/`; resolved `config.json` per run (config hash recorded); `meta.json` (env, git, wall); advisory `fcntl` kernel lock prevents concurrent runs of the same folder.
- Fold manifests are SHA-256-pinned in `fold_meta.json`; masks pinned to checkpoint SHA in `pool_meta.json`.
- Tests: `../.venv/bin/python -m pytest tests/test_pipeline.py -q` → **14 passed** (last run 2026-11-16; no code changes since).
- Environment guard: `no_upload/watchdog.sh` (power-failure watchdog, owner-managed — unrelated to the pipeline).

## 11. RESULTS — TBD (fill after `07`/`08`/`09`)

Leave empty until analysis completes; `09` will emit exactly these artifacts under `reports/paper/`:

- [ ] `completeness_table.{csv,tex}` — run counts per (stage, arch, fold)
- [ ] `lodo_results.{csv,tex}` — per-fold + 4-fold LODO QWK / accuracy / macro-F1 / referable-DR AUROC / id–ood gap / 95% CIs / n_seeds / n_folds — **the main results table**
- [ ] `calibration_table.{csv,tex}` — ECE / adaptive ECE / Brier / BSS / NLL / classwise ECE per threshold, prevalence alongside
- [ ] `figures/qwk_by_fold_<stage>.png`, `figures/reliability_*.png`, `figures/confusion_*.png`
- [ ] Seed-ensemble table (`reports/eval/seed_ensemble_metrics.csv`) — reported separately from single-model numbers
- [ ] Pool comparison (stage 1): decision already fixed in §6 — report the 48-vs-48 means + the pre-stated rule
- [ ] Segmenter ablation table (§7 2×2) + canonical Dice
- [ ] Optional: TTA rows (`--tta flip`), if run before submission

**Status of open items (2026-11-27 12:43):** (1) ~~confirm `7ch_unbalanced` 48/48 + re-verify~~ **DONE — all 192 verified, 0 corrupt, 0 NaN**; (2) run `07` → `08` (→ `results/calibration/`) → `09` — **pending, on hold by owner**; (3) optional TTA — undecided; (4) repo reorganization + GitHub backup (results tree, `.gitignore` rules, folds/manifests + `reports/paper` inclusion) — pending owner; (5) Hugging Face weight upload (`huggingface.co/gradeeye`) — held by owner.

---

### Appendix — verification commands (all read-only)

```bash
# stage completeness + integrity + NaN scan (per stage)
../.venv/bin/python - <<'PY'
import json, glob, hashlib, os, math
for stage in ("unbalanced","balanced","4ch_unbalanced","7ch_unbalanced"):
    dones = glob.glob(f"runs/{stage}/*/*/seed_*/DONE.json"); bad = 0; ends = {}
    for dp in dones:
        d = json.load(open(dp)); p = os.path.dirname(dp)
        ends[d.get("natural_end")] = ends.get(d.get("natural_end"), 0) + 1
        for n, m in d["files"].items():
            fp = os.path.join(p, n)
            if (not os.path.exists(fp) or os.path.getsize(fp) != m["size"]
                    or hashlib.sha256(open(fp, "rb").read()).hexdigest() != m["sha256"]):
                bad += 1
    print(stage, len(dones), ends, "corrupt:", bad)
PY

# fold split counts          for f in data/processed/folds/*/*.csv; do echo "$f $(($(wc -l < $f)-1))"; done
# pool decision means        (recompute mean val QWK from runs/{unbalanced,balanced}/**/metrics.json)
# mask pool integrity        data/processed/cache/masks/seg_v1/pool_meta.json  (+ npy shapes/rows)
# seg ablation + canonical   runs/_seg_ablation/*/…/metrics.json, runs/segmentation/unet/fgadr_idrid/seed_42/metrics.json
```
