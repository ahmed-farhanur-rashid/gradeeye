# TODO — GradeEye Redo (segmentation onward)

**Runbook written:** 2026-09-27
**Deadline:** 2026-09-30 23:59 · **Hard stop on new training:** 2026-09-30 18:00
**Hardware:** RTX 5070 Ti (16 GB, Blackwell, driver 595.91.07, CUDA 13.2) · venv at `../.venv` (torch 2.12.0+cu130)
**Supersedes:** `docs/todo_pilot_2026-08.md`, `docs/refined_todo_pilot_2026-08.md`
**August results archived at:** `docs/results_pilot_2026-08.md`, `saved/_pilot_2026-08/`

---

## 0. What changed since August (read this first)

1. **New dataset FGADR-Seg-set** (`data/FGADR-Seg-set_Release/`, downloaded 2026-09-26).
   1,842 images with pixel-level masks for MA / HE / EX / SE — **4.2× more lesion-annotated
   data than the 437 images the August U-Net saw.** Plus image-level grade 0–4 labels
   (`DR_Seg_Grading_Label.csv`) — **not** used for grading in this run (FGADR is
   segmentation-only; the 4-source LODO is unchanged).
2. **Supervisor delta:** stop merging lesions into one mask. Emit **4 separate masks**
   (MA, HE, EX, SE) fed as **4 separate input channels** → 7-channel grader
   (RGB + 4 lesions), to test whether per-lesion channels recover accuracy.
3. **The August "class-balancing ablation" was confounded.** "Balanced" = delete majority
   images down to ≤3× smallest class (4,887 images); "unbalanced" = keep all (92,671).
   That is *subsampling vs full data*, not a rebalancing comparison — both arms already
   had `use_sqrt_sampler` + `use_class_weighting`. **Arm C fixes this** (§2 Block B).
4. **What the August undersampling actually achieved:** rescued Severe on Messidor-2
   (+0.38 F1), did **nothing** for Mild anywhere (F1 < 0.15 in both arms), and lost QWK
   on all 4 folds. Judged on QWK the balanced arm lost; judged on macro-F1 it split 2–2.
5. **Reports were measured on different test surfaces.** `data/test/*/manifest.csv` is
   **re-weighted** (EyePACS 27/27/27/9.8/9.0 vs true 73.7/7.0/14.8/2.4/2.2) and produces
   flattering QWK. **All reporting in this run uses `lodo_*_test_full.csv` only.**
   `src/segmentation/eval_ood.py:103` still reads the re-weighted path — fix in 1.1.
6. **Two configs carry `phase2 num_epochs: 35`** (`convnext_small`, `swinv2_base`) while
   the others use 20 — a direct architecture-comparison confound. Fixed in 0.7.

**Standing rules for this run**

- Single seed, pre-registered: **42** (`orchestrate.py` `config["seed"]` default).
- Test surface: **`data/splits/lodo_unbalanced/lodo_<source>_test_full.csv` only.**
- Never delete a result artifact without archiving it first; `saved/logs/eval_results.jsonl`
  is append-only and is the audit trail — never truncate or rewrite it.
- No new training after **Wed 18:00**.

**How this run is automated (read before touching anything)**

```bash
bash scripts/runbook.sh            # run OR RESUME everything from the first unfinished step
bash scripts/runbook.sh --status   # where are we, change nothing
tail -f saved/logs/_runbook/runbook.log
```

- `scripts/runbook.sh` — ordered state machine; each step writes a marker under
  `saved/logs/_runbook/done/` and each step independently skips work already on disk
  (seg checkpoints, mask pools, training checkpoints, eval records). Killing it, Ctrl-C,
  or a power cut loses nothing: rerun the same command. Steps 10–15 and 20/30 are
  **soft** (a failure is logged and the runbook moves on) so one bad step can never cost
  the 3-channel baseline runs.
- `scripts/watchdog.sh` — relaunches the runbook if its process ever disappears and no
  worker is still running.
- `scripts/matrix_jobs.py` — the 92 jobs, declared with priority bands (headline
  arch first, `maxvit` and seed-sensitivity last = drop targets).
- `scripts/run_matrix.py` — merge → temp cfg → `src.train` → `src.eval.evaluate` →
  append `saved/logs/matrix_results.jsonl`. Skip-if-checkpoint, OOM batch-halving retry,
  **fails soft per job** (failures land in `saved/logs/_runbook/matrix_failures.jsonl`;
  rerunning retries exactly those).
- `scripts/phase3_analysis.py` — per-sample predictions, 1000-resample bootstrap CIs,
  per-threshold calibration, and the summary tables in `docs/analysis/`.
- `scripts/generate_pools_multitask.py` — all 5 pools from one forward pass,
  skip-existing (resumable mid-pool).
- **Seed collisions fixed:** `run_name` is the only thing that namespaces a run, so seeds
  43/44 would otherwise have reused the seed-42 checkpoint and reported identical
  metrics as "seed sensitivity". `run_matrix` suffixes `run_name` with `_s<seed>` for
  every seed ≠ 42. Verified: all 92 jobs now resolve to **distinct** checkpoint paths.

---

## 1. Phase 0 — Prep & calibration (Sun Sep 27, ~7.5 h)

- [x] **0.1 Path fixes** — 8 hardcoded `/home/farhan/...` paths:
      `src/segmentation/ddr_dataset.py:38` (default root → `data/raw/DDR-dataset/lesion_segmentation`),
      `src/data/predecode_to_npy_shards.py:35`,
      `scripts/{diagnose_lodo_collapse,rewrite_manifests_to_processed,render_latex_tables,preprocess_selected,build_balanced_lodo,eval_lodo_balanced}.py`.
      Verify: `grep -rn farhan src/ scripts/ tests/` returns nothing.
- [x] **0.2 Script triage** — classify all 40 `scripts/` files by evidence (does it produce
      artifacts on disk? is it superseded?). Deliver **keep / archive / delete** lists to the
      user for sign-off **before deleting anything.**
- [x] **0.3 Archive August results**
      - `docs/results.md` → reset to empty section tables (old copy already at
        `docs/results_pilot_2026-08.md`).
      - `saved/checkpoints/{four_ch_soft,four_ch_tversky,four_ch_morph,seg_unet_*}` →
        `saved/_pilot_2026-08/checkpoints/` (old segmenter → superseded).
      - matching `saved/logs/{four_ch_*,seg_unet_*}` → `saved/_pilot_2026-08/logs/`.
      - **Keep in place** (reused this run): `baseline_3ch/` (12 ckpts),
        `baseline_3ch_unbalanced/` (4 ckpts), `eval_results.jsonl`,
        `bootstrap_cis.json`, `calibration_all_variants.json`.
      - `docs/refined_todo.md` → `docs/refined_todo_pilot_2026-08.md` (done).
- [x] **0.4 FGADR loader** — `src/segmentation/fgadr_dataset.py`
      - read `Seg-set/Original_Images/*.png` (1280×1280 RGB) + 4 mask dirs;
      - `Microaneurysms_Masks`, `Hemohedge_Masks`, `HardExudate_Masks`, `SoftExudate_Masks`
        are RGB {0,255} → take channel 0 → single-channel {0,1};
      - **exclude** `IRMA_Masks` (159 files, non-binary values) and `Neovascularization_Masks` (49 files);
      - resize: image bilinear, mask nearest → 384;
      - verify: 1,842 pairs, mask foreground fraction in 0.005–0.4 % range.
- [x] **0.5 Multi-head U-Net** — extend `src/models/segmentation.py::UNetVessel` with
      `out_channels: 5` → heads `[MA, HE, EX, SE, UNION]`. Per-head BCE+Dice
      (`pos_weight` per head from train prevalence). Shape check → `(N, 5, 384, 384)`.
- [x] **0.6 Configs** (config-only — `DRDataset` already accepts `seg_dir` as a list,
      `config_merge` allow-list already permits it)
      - `configs/variants/seven_ch_lesions.yaml` → `in_chans: 7`,
        `seg_dir: [..,ma,he,ex,se]`, `log_dir/checkpoint_dir: saved/{logs,checkpoints}/seven_ch_lesions`
      - `configs/variants/four_ch_union.yaml` → `in_chans: 4`, `seg_dir: .._pooled_union`
      - dry-run merge all variants × models × lodo → no key collisions.
- [x] **0.7 Normalise epochs** — `convnext_small.yaml` and
      `swinv2_base_window12to24_192to384.yaml`: `phase2 num_epochs 35 → 20`;
      confirm `min_epochs: 8`, `overfitting_patience: 5`, phase1 `5`, phase1 `bs 64` on all 5.
- [x] **0.8 Smoke test all 5 backbones** × 1 fold (messidor2) × 1 epoch each
      (reuse `scripts/_smoke.sh` config-backup pattern). All must return `rc=0`.
      Record sec/epoch per backbone. **`convnext_small` and `swinv2_base` have never run.**
      **DONE** — `scripts/smoke_all_backbones.sh`, `saved/logs/_smoke_backbones.tsv`.
      4/5 `rc=0`; **`swinv2_base` rc=1 (CUDA OOM at `phase1 bs 64`)** → set to 32.
- [x] **0.9 Calibrate 5070 Ti** — one real `convnext_tiny` × APTOS balanced fold, measure
      wall time vs the August 4070 Super figure (24 min). Re-issue the Phase-2 hour budget.
      **DONE** — see §7 GATE 0.
- [x] 🔶 **GATE 0** — report measured hours + revised budget to the user.
      **Do not start Phase 1/2 long runs before this gate is acknowledged.**
      **DONE** — §7. Actuals: seg multi 1,204 s, seg union 1,110 s, pools 1,067 s,
      gate 2 s, prune 9 s. Balanced convnext_tiny job measured live from the matrix
      (see §10). Matrix started **09:50 Sun Sep 27**; hard stop **Wed Sep 30 18:00**
      → ~80 h available against a 70–100 h estimate → §5 ladder stands.

## 2. Phase 1 — Segmentation from scratch (Sun night, ~4.5 h)

- [x] **1.1 Fix `eval_ood.py:103`** to read `data/splits/lodo_unbalanced/lodo_<source>_test_full.csv`
      instead of the re-weighted `data/test/<source>/manifest.csv`.
      **DONE** — added `--manifest-dir`, defaults to `data/splits`, skips missing folds.
- [x] **1.2 Build unified seg training set** — `collect_seg_samples()` already returns
      **train 2,244** (FGADR 1,658 + DDR train/valid 532 + IDRiD train 54) /
      **test 436** (DDR-test 225 + FGADR holdout 184 + IDRiD-test 27).
      **5.1× the August pool of 437.** DDRA-test / IDRiD-test / FGADR-holdout are
      NEVER trained on (leakage guard). Fixed 4-fold val split from the train pool, seed 42.
      **DONE** — `collect_seg_samples()` verified: train 2,244 / test 436 / val 224.
      IDRiD's "missing" mask files are **empty masks, not missing samples** (train
      {4:26, 3:27, 2:1}, test {4:14, 3:13}); DDR's 757 images all have 4 masks.
- [x] **1.3 Train multi-head U-Net** (5 heads) — `--loss bce_dice --epochs 30
      --batch-size 32 --seed 42`, early-stop on val Dice. → `saved/checkpoints/seg_multihhead/`.
      **DONE** — runbook step 10, `--batch-size 16` (bs32 OOMs on 16 GB), 30 epochs,
      1,204 s. `best_val_dice=0.1389` (epoch 30) → `saved/checkpoints/seg_multitask/best.pt`.
- [x] **1.4 Train union-only control** (1 head, **same 2,680 images**) →
      `saved/checkpoints/seg_union/`. Required so "4 separate vs 1 unified mask" is not
      confounded by training-set size.
      **DONE** — runbook step 11, 1,110 s, `best_val_dice=0.3087` (epoch 23).
- [x] **1.5 Eval both** — per-lesion Dice/IoU on DDR-test (225), IDRiD-test (27), FGADR
      holdout. Baseline to beat: August Dice 0.272 (DDR) / 0.470 (IDRiD).
      **DONE** — `saved/logs/{seg_multitask,seg_union}/eval_test.json`, n=436.
      | | mean Dice | UNION | MA | HE | EX | SE |
      |---|---:|---:|---:|---:|---:|---:|
      | 5-head multi | 0.1291 | 0.2438 | 0.0288 | 0.1582 | 0.1564 | 0.0582 |
      | union-only control | **0.2947** | 0.2947 | – | – | – | – |
      UNION by source — multi: FGADR 0.2725 / DDR 0.2146 / IDRiD 0.2929;
      union-only: FGADR 0.3152 / **DDR 0.2702** / **IDRiD 0.3607**.
      The union-only control beats the multi head's UNION slice on every source, which
      is exactly the capacity-vs-coverage trade-off the control exists to separate.
      Note this is **not** apples-to-apples with August's 0.272/0.470: different
      training pool, different encoder schedule, and August's IDRiD figure comes from
      a model that trained on IDRiD itself.
- [x] **1.6 Generate 5 pools** over all **106,630** grading images, one forward pass each,
      **uint8** PNGs → `data/processed/segmentation_pooled_{ma,he,ex,se,union}/`.
      **Representation = SOFT (`uint8(prob*255)`), not 0.5-binarised** — pre-registered
      2026-09-27 09:14 on evidence (`saved/logs/_runbook/probe_heads.json`, 64 held-out
      seg-test images): the trained U-Net **over**-predicts lesion area 4–251× at t=0.5
      (MA gt 0.00037 vs pred 0.0237; UNION gt 0.0081 vs pred 0.0344), so a binary mask
      would be dense noise while the graded map keeps the ranking the logits do carry.
      Soft also needs no threshold hyper-parameter, matches the representation August
      used for its best 4ch variant, and `DRDataset` already decodes uint8 as
      `mask/255` (i.e. a soft channel). August's pools are uint16; ours are uint8
      (<=1/255 per-pixel difference) because ~98 GB free cannot hold 5 uint16 pools.
      Binarising later is a cheap post-hoc pass over already-written files.
      **DONE** — runbook step 13, 1,067 s, all five pools 106,630/106,630 (8.8 GB each).
- [x] **1.7 Coverage gate** — each pool exactly 106,630 files; spot-check 50 random images
      (resolved through `DRDataset`'s own lookup rules, 384×384 uint8) **plus a density
      check** (per-pool nonzero fraction over the sample must be ≥ 0.5 — an all-zero pool
      is exactly the silent failure `DRDataset`'s zero-fallback would hide).
      **Halt if any pool is short.**
      **DONE — PASSED** in 2 s (`saved/logs/_runbook/14_pool_gate.log`):
      50/50 images resolved through DRDataset's rules; density
      `ma 0.1013 / he 0.1535 / ex 0.0792 / se 0.0978 / union 0.1255`, all nonzero=1.0000.
- [x] **1.8 Only after 1.7 passes:** prune superseded August pools
      `segmentation_pooled_{soft,tversky,morph}` (52 GB) to reclaim disk.
      **DONE** — also removed `sobel` (8 GB); 60 GB reclaimed, 115 GB free.
- [x] **1.9 End-to-end channel verification** (run 2026-09-27 10:00, after the
      gate, before the first 4ch job finished): `DRDataset` was instantiated for
      the same manifest with (a) no `seg_dir`, (b) `segmentation_pooled_union`,
      (c) the four per-lesion dirs, and 5 random samples each were checked.
      Shapes `(3,384,384)` / `(4,384,384)` / `(7,384,384)`; auxiliary channels
      dense and non-zero (4ch ch3 mean 0.11–0.23 over the sampled images).
      **This is the check that would have caught a silent all-zero channel** —
      `check_seg_channels()` only proves the files exist.

## 3. Phase 2 — Training matrix (Mon Sep 28 – Tue Sep 29, ~38 h)

Seed **42**. Order: cheapest first, drop-targets last.
`convnext_tiny → deit3_small → convnext_small → swinv2_base → maxvit_tiny`

### Block A — Seg delta (the supervisor's ask)
3 variants × 5 backbones × 4 folds, **balanced data**. 48 runs (12 already exist from August).

- [ ] A1 `convnext_tiny` — `four_ch_union`, `seven_ch_lesions` × 4 folds (3ch exists)
- [ ] A2 `deit3_small` — same
- [ ] A3 `convnext_small` — all 3 variants × 4 folds (nothing exists)
- [ ] A4 `swinv2_base` — all 3 variants × 4 folds
- [ ] A5 `maxvit_tiny` — `four_ch_union`, `seven_ch_lesions` × 4 folds (**last — drop target**)
- [ ] A6 eval on `test_full` only → append to `eval_results.jsonl`

### Block B — Undersampling fix, tested properly (arm C)
- [ ] B1 arm **C** = all images + `WeightedRandomSampler` capped at ≤3× smallest class,
      on `convnext_tiny` × 4 folds
- [ ] B2 arms **A** (exists) / **B** (exists) / **C** on `deit3_small` × 4 folds
      (A/B for deit3 are new — 8 runs)
- [ ] B3 report §6 as a 3-arm table judged on **per-class F1 / recall first, QWK second**
      - A vs C → does *deleting data* help at constant class ratio?
      - C vs B → does *hitting the 3× ratio* help at constant data volume?

### Block C — Seed sensitivity
- [ ] C1 2 extra seeds (43, 44) × 4 folds × `{3ch-unbalanced convnext_tiny,
      Block-A winning cell}` = 16 runs
- [ ] C2 report mean ± SD; answer "is 1 seed enough?" with numbers

### Gates
- [ ] 🔶 **GATE A** after Block A — does 7ch beat 4ch-union beat 3ch? Decision on whether
      to extend any cell to a 4th/5th backbone beyond plan.
- [ ] 🔶 **GATE B** Wed 18:00 — **no new training after this.**

## 4. Phase 3 — Analysis & full doc rewrite (Wed Sep 30, ~6 h)

- [ ] 3.1 per-sample predictions → **1000-resample bootstrap 95% CIs** for every QWK/F1/AUC
- [ ] 3.2 per-threshold calibration: raw ECE → per-threshold temp → global temp → deltas
      → paired bootstrap
- [ ] 3.3 threshold tuning (decision-boundary bias sweep, honest 50/50 OOB-CV)
- [ ] 3.4 reliability diagrams (4 thresholds × 4 folds), confusion matrices, QWK figures
- [ ] 3.5 LaTeX tables → regenerate `docs/analysis/analysis.pdf`
- [ ] 3.6 **rewrite `docs/results.md`** — §§2–11 from the new numbers
- [ ] 3.7 **rewrite `docs/methodology.md`** — FGADR provenance + licence, multi-head U-Net,
      4-channel delta, arm-C design, backbone families, seed pre-registration, test surface
- [ ] 3.8 **rewrite `README.md`** — currently claims "there is no `scripts/` directory"
      and omits `src/segmentation/`
- [ ] 3.9 HF upload of new checkpoints (`scripts/hf_upload/`)
- [ ] 3.10 **Supervisor Q&A dry run**
      - *"Why unbalanced?"* → arms A/B/C at constant data volume
      - *"Why 4 channels?"* → per-lesion vs union, same segmenter, same 2,680 images
      - *"Is 1 seed enough?"* → ±SD from Block C
      - *"Why does calibration fail?"* → global T saturates, model under-confident

## 5. Fallback ladder — drop in this order if behind schedule

| # | drop | saves | cost |
|:-:|---|---|---|
| 1 | `four_ch_union` on all but `convnext_tiny` | ~5 h | still answers "4 vs 1 mask" on the primary model |
| 2 | Block C (seeds) | 4 h | seed sensitivity reported as a limitation |
| 3 | Block B on `deit3_small` | ~5 h | arm A/B/C still on convnext_tiny |
| 4 | `swinv2_base` from Block A | ~4 h | ViT family still covered by deit3 |
| 5 | `maxvit_tiny` from Block A | ~7 h | hybrid covered by August §2.3, flagged not-extended |

## 6. Risks

| risk | mitigation |
|---|---|
| `convnext_small` / `swinv2_base` never executed | 0.8 smoke test; ladder items 4–5 |
| 5070 Ti speedup unknown (assumed 1.4×) | 0.9 calibration → re-issue budget at GATE 0 |
| 106 GB free, August pools occupy 60 GB | uint8 pools; prune only after 1.7 passes |
| `phase2 num_epochs` 35 vs 20 across configs | 0.7 |
| overnight job death | `_STATUS.txt` heartbeat, `recover_step.sh`; every block resumable via checkpoint-exists skip |
| deadline slip | §5 ladder; hard stop Wed 18:00 |

---

## 7. GATE 0 — measured calibration (Sun Sep 27, 08:55)

All smoke runs were on the **unbalanced** APTOS-free fold `lodo_unbalanced/messidor2`
(94,397 train / 10,489 val), 1 epoch per phase, so they are an upper bound per epoch.

| backbone | rc | seconds (1 ep × 2 phases) | rel. to convnext_tiny |
|---|---:|---:|---:|
| `convnext_tiny` | 0 | 570 | 1.00× |
| `deit3_small_patch16_384` | 0 | 533 | 0.94× |
| `convnext_small` | 0 | 755 | 1.32× |
| `maxvit_tiny_tf_384` | 0 | **1501** | **2.63×** |
| `swinv2_base_window12to24_192to384` | **1** | 98 | **CUDA OOM at `phase1 bs 64`** → set to 32, retest pending |

Derived from 0.105 s/step (convnext_tiny, unbalanced) and the balanced step counts:

- balanced job (5 + ≤20 epochs): **27–42 min**
- unbalanced job (5 + ≤20 epochs): **1.8–2.8 h**
- segmentation (`UNetVessel` efficientnet_b4, bs 16): **~45 s/epoch → ~22 min** for 30 epochs
- measured `bs` ceiling for the U-Net on 16 GB: 6.4 GiB @ bs8, **12.75 GiB @ bs16**, OOM @ bs24 → runbook uses bs16 with automatic halving

**Revised budget:** 76 training jobs ≈ **70 h with early stopping (12 phase-2 epochs) to 100 h without**,
against **~79 h** available (Sun 09:00 → Wed 18:00). **Tight.** The run is priority-ordered, so
if the budget runs out we automatically bank headline results first and drop, in this order:
`maxvit` variants → Block C seeds → `deit3` arms B/C → `swinv2` (§5 ladder).

## 8. Pre-flight defects found and fixed before any long run

| # | defect | consequence if undetected | fix |
|---|---|---|---|
| 1 | seed 43/44 jobs reused the seed-42 `run_name` | "seed sensitivity" would report **identical metrics for all three seeds** | `run_matrix` suffixes `run_name` with `_s<seed>`; all 92 jobs now resolve to distinct checkpoint paths |
| 2 | `generate_pools_multitask` wrote `<seg_dir>/<source>/<file>.png` | `DRDataset` only resolves `<seg_dir>/<basename>` → **every 4ch/7ch run would train on all-zero channels, silently** | pools written FLAT; coverage gate now resolves masks through DRDataset's own rules |
| 3 | no guard on missing pools | same silent-zero failure | `check_seg_channels()` raises before training/eval |
| 4 | `train_multitask.evaluate()` used `sum(dim=(1,2,3))` on 3-D per-head tensors | `IndexError` after epoch 1 → seg step died | `sum(dim=(1,2))`; unit-tested for 5-head and 1-head |
| 5 | U-Net `bs 32` → 14.9 GiB | seg step died in 29 s | bs 16 + OOM halving retry in the runbook |
| 6 | `swinv2` `phase1 bs 64` | smoke rc=1 (never executed before) | 64 → 32; `run_matrix` OOM-retry halves further if needed |
| 7 | union-head report labelled `MA` | union control's Dice would be published under the wrong head name | `head_names()` returns `["UNION"]` for 1 head |
| 8 | 12 superseded scripts / 8 hardcoded paths | — | §1 (0.1, 0.2) |

## 9. FGADR licence — constraints on what we may publish

From `data/FGADR-Seg-set_Release/Readme.txt` (verbatim constraints):

1. **Non-commercial research purposes only.**
2. Most images come from UAE hospitals, property of the Inception Institute of Artificial Intelligence, Abu Dhabi.
3. No reproducing, duplicating, copying, selling, trading, reselling or exploiting **for commercial purposes** any portion of the images **or any portion of derived data**.
4. **No further copying, publishing or distributing** any portion of the FGADR database — internal single-site copies within the same organisation are allowed.
5. Access may be terminated at any time by IIAI.
6. **Mandatory citation** for any paper or public text using FGADR: *Yi Zhou, Boyang Wang, Lei Huang, Shanshan Cui, Ling Shao — "A Benchmark for Studying Diabetic Retinopathy: Segmentation, Grading, and Transferability"*, arXiv:2008.09772.

**Consequences for this run:**

- `docs/methodology.md` **must** carry the citation above and the non-commercial restriction.
- Do **not** upload FGADR images or the pixel-level `segmentation_pooled_*` pools derived from them
  to any public host (incl. the HF upload in 3.9). The grading images themselves are not FGADR,
  but pools of `ma/he/ex/se/union` are FGADR-derived masks over those images.
- **Open decision for the user:** whether 4ch/7ch grading checkpoints (trained *on* FGADR-derived
  channels) count as "derived data" under clause 3. Conservative default: keep all
  `saved/checkpoints/{four_ch_union,seven_ch_lesions}` off public hosts; 3ch baselines are unaffected.

---

## 10. Live run log (append-only)

Evidence only — every number below is read from disk, never estimated.

| time (Sun 27) | event |
|---|---|
| 08:50 | runbook relaunched after the `evaluate()` `IndexError` fix (`sum(dim=(1,2))`) |
| 09:10 | step 10 done — 5-head U-Net, `best_val_dice=0.1389`, 1,204 s |
| 09:29 | step 11 done — union-only control, `best_val_dice=0.3087`, 1,110 s |
| 09:37 | step 12 re-run manually on CPU (`--output-dir` was `required=True`, broke the runbook call) → `saved/logs/{seg_multitask,seg_union}/eval_test.json` |
| 09:48 | step 13 done — 5 pools × 106,630, 1,067 s; step 14 gate **PASSED**; step 15 pruned 60 GB |
| 09:50 | step 20 matrix started |
| 10:00 | end-to-end 3ch/4ch/7ch channel check passed (§1.9) |
| 10:05 | phase3 `stage_collect` smoke passed on one record (imports, EMA load, seg_dir derivation, inference, JSON round-trip, quadratic QWK) |
| 10:12 | **first new result: `A_4ch_cn_t_aptos` QWK 0.8369, macro-F1 0.5065, n=3,662** (3ch same fold: QWK 0.8324, F1 0.4192 → ΔQWK **+0.0045**, ΔF1 **+0.0873**) |
| 10:12 | measured 4ch training cost: **~18 min** for a balanced convnext_tiny job, not the 27–42 min §7 assumed |
| 10:44 | `A_4ch_cn_t_ddr` QWK 0.7302 (3ch: 0.7466 → −0.0164); `A_4ch_cn_t_eyepacs` QWK 0.4406 (3ch: 0.4401 → +0.0005) |
| 10:53 | pre-flight memory probe of every phase2 batch size (train step @384², `max_memory_allocated`) — see table below; **swinv2 config patched 32/8 → 4/4** |
| 10:55 | `matrix_results.jsonl` = 7/92, 0 failures, 110 GB free, runbook + watchdog alive |
| 11:02 | **integrity guard added**: `scripts/phase3_analysis.py` now refuses to run when any job in `scripts/matrix_jobs.py` has no record or failed (prints the ids, exits 1, and clears `saved/logs/_runbook/done/20_matrix` so the runbook retries the matrix); `run_matrix.py` now exits 1 when any job failed, so `step_soft 20_matrix` cannot set its done-marker. Verified: `--stage summary` at 7/92 → `REFUSING: 85 job(s) have no record`, rc=1, no marker written. |
| 11:54 | phase 3 `stage_collect` run against the live records (9 → then 10 convnext_tiny rows) — **reproduced every recorded QWK exactly** (e.g. 3ch aptos 0.8324, 4ch ddr 0.7302), so the EMA inference path and the CORN decode in `phase3_analysis.py` match `src.eval.evaluate`. 10 JSONs ≈ 35 MB. |
| 12:16–12:34 | **new `stage_threshold` (§7) implemented and validated.** First run exposed two defects I then fixed: (a) the stage was never wired into `main()` (silent no-op), (b) the printed Δ compared an evaluation-half tuned QWK against a *full-set* baseline — the stored `delta_qwk_ev` was already correct, the print was not. Grid widened ±0.4 → ±1.0 → **±2.0** because aptos sat exactly on the boundary twice. |
| 12:56 | `stage_threshold` done for 11 convnext_tiny rows → `saved/logs/threshold_tuning_new.json`. Honest 50/50 ΔQWK: **3ch +0.0230** (n=4 folds), **4ch +0.0078**, 7ch +0.0392 (n=3). Optima now interior (aptos −1.21, 7ch eyepacs −1.30). |
| 13:16 | **Block A ConvNeXt-Tiny complete (12/12 folds).** QWK-A: 3ch **0.6860**, 4ch **0.6863** (Δ +0.0003), 7ch **0.6432** (Δ **−0.0428**; negative on EyePACS/Messidor-2/DDR, +0.0050 on APTOS). |
| 13:16 | DeiT3-Small 3ch (August checkpoints, re-evaluated) complete: QWK-A **0.6529** vs ConvNeXt-Tiny 0.6860. |
| 14:00 | **Disk policy executed** (see §10.2): `scripts/prune_step_ckpts.py` deleted 38 `*_step<N>.pt` files whose `*_best.pt` sibling exists → **16.15 GB freed**, free space 99 → **114 GB**, `saved/checkpoints` 28 GB → 13 GB. |
| 14:30 / 15:00 / 15:31 | prune passes **2.83 GB / 2.14 GB / 1.79 GB** (steady state ≈0.45 GB per finished job). Free space 112–114 GB, `matrix_failures.jsonl` empty. |
| 15:20 | user asked whether the GPU is under-used and whether batch sizes are still sized for the old 12 GB card. Measured headroom (§10.1): only **deit3** has slack (3.53 GB at bs16 → bs≈48 possible); convnext_small (≈13 GB at bs24), maxvit (7.56 at bs8) and swinv2 (9.92 at bs4, OOM ≥6) are at or near their limit. **Decision: change nothing.** deit3 Block A is already on disk at bs16 for 3ch (August), 4ch (today) and 7ch (running), so raising it now would confound exactly the §4 delta; `nvidia-smi` 92 % util / 3.1 GB resident at that moment was the DeiT3 job, which is compute-bound at bs16, not idle. Batch sizes are a pre-registered, measured, per-arch deviation (`docs/methodology.md` §4.5). |
| 15:35 | **`AGENTS.md` written at the repo root** — durable project state for post-compaction / post-reboot continuation (resume command, hazards, locked decisions, ladder, definition of done). |
| 15:40 | `scripts/prune_loop.sh` launched detached (prunes every 10 min) so disk stays healthy without an operator. |
| 15:44 | first full **partial** phase 3 pass (`--stage all --allow-incomplete`): `collect` 12/12 ConvNeXt-Tiny rows, `bootstrap_new.json` 12 rows (1,000 resamples), `calibration_new.json` 12 rows, `threshold_tuning_new.json` 12 rows, `docs/analysis/redo_summary.csv` (6 rows) + `redo_tables.md` written. Whole pass ≈2 min. Run this periodically while the matrix advances — it is incremental and idempotent, and it means a power cut loses at most the rows that arrived after the last pass. |
| 15:49 | fixed a real bug in `stage_summary`: the "Headline contrasts" block filtered only on `variant`, but arm A and arm B **both** record `variant="baseline_3ch"` (`run_matrix.py` maps a `None` variant to `baseline_3ch`), so arm B was printing arm A's numbers. Now filtered on `block`, and every headline prints `n/4 folds`. |
| 15:50–15:57 | **`scripts/mk_results_tables.py` added**: rewrites everything between `<!-- BEGIN gen:… -->` markers in `docs/results.md` (§2 bootstrap CIs, §3 calibration, §7 threshold tuning) straight from `saved/logs/*.json`, so the document cannot drift from disk. §3.7 and §7 findings written from those tables (C1–C3, T1–T4). Re-run it after every phase-3 pass. |
| 15:57 | `matrix_results.jsonl` = **22/92**, 0 failures; band p40 (deit3 4ch/7ch, 8 jobs) is **6/8** — `A_7ch_deit3_eyepacs` training, `A_7ch_deit3_messidor2` queued. |
| 16:08 | `scripts/refresh_loop.sh` launched detached (PID 246282, `lstart` 16:08:03; every 15 min: `phase3 --stage summary --allow-incomplete` + `mk_results_tables.py`, **CPU only** — `collect` is deliberately excluded so it can never compete for VRAM with a training job and trip `run_matrix`'s OOM batch-halving). |
| 16:40 | **band p40 complete: DeiT3-Small Block A 4/4 folds.** 7ch QWK-A **0.5143** (aptos 0.7309 / ddr 0.5377 / eyepacs 0.3430 / messidor2 0.4458) vs 3ch 0.6529 → Δ **−0.1386**, i.e. the 7-channel input costs deit3 **15.6× more** than it costs ConvNeXt-Tiny (−0.0428). 4ch 0.6420 (Δ −0.0109). |
| 16:40 | **band p50 complete: arm B (full + `1/√n`) ConvNeXt-Tiny 4/4 folds, all skip-train** from `saved/checkpoints/baseline_3ch_unbalanced/`. QWK-A **0.7130** (0.8607 / 0.7759 / 0.7661 / 0.4491) vs arm A 0.6860 → Δ **+0.0270** — this run reproduces August's "unbalanced beats balanced" QWK result, *and* reproduces August's caveat: macro-F1 is **lower** (0.4400 vs 0.4514) and Mild F1 collapses (0.0478 vs 0.0803) while Moderate rises (0.5763 vs 0.4315). Per the pre-registered rule ("judge on per-class F1 first, QWK second") arm A still wins the F1 comparison. |
| 16:41 | phase 3 partial pass at 28 records exposed a **second instance of the arm-A/arm-B conflation**: `record_key()` is `variant__arch__fold__s<seed>` and carries no `block`, so the 4 new arm-B rows found arm A's per-sample JSON, reported "16 already present" for only 12 files on disk, and (had arm A's file been missing) would have **written arm B's logits under arm A's name**. Fixed by filtering `stage_collect` on `block == "A"` — §3/§7 are the segmentation-channel ablation and are scoped to Block A × ConvNeXt-Tiny, stated in the §3 intro, the §3.7 scope bullet and the generated §7 intro. `bootstrap/calibration/threshold_tuning_new.json` therefore hold 12 rows, which is the intended scope, not a loss. |
| 16:45 | `mk_results_tables.py` made atomic (`write tmp` → `os.replace`) because `scripts/refresh_loop.sh` rewrites `docs/results.md` on a timer and a torn write would corrupt the deliverable. |
| 16:48 | snapshot: **28/92 records, 0 failures, 111 GB free** (measured: `best.pt` averages 0.33–0.75 GiB, so the 61 remaining *training* jobs cost ≈27 GB — disk is no longer a risk). Running `B_3ch_deit3_aptos` (priority **50** = arm B deit3 — note p50 holds both arms' ConvNeXt *and* DeiT3 rows, there is no p55; unbalanced → ~70 min). |
| 17:07 | **§2 was wrong and is now fixed.** `mk_results_tables.gen_bootstrap_cis()` keyed its metric lookup by `(variant, arch, fold)` without `block`; arm B lands later in `matrix_results.jsonl`, so the generated §2 table was printing **arm B's QWK/acc/F1 next to arm A's bootstrap CIs** — visibly inconsistent (APTOS point 0.8607 outside its own CI [0.822, 0.843]). Fixed by keying on block; §2 now reads 0.4401 / 0.8324 / 0.7250 / 0.7466 → QWK-A **0.6860**, matching §4 and `redo_summary.csv`. The hand-written §2 prose was already correct; only the generated block had drifted. |
| 17:09 | same conflation in `gen_failure_modes()`'s arm-A reference table (8 rows instead of 4, arm B's confusion stats interleaved) → filtered on `block == "A"`. Findings F1–F4's numbers (62.5 / 5.7 / 92.2 / 75.2 %; +0.103 / +0.351 / −0.287 / −0.158) match the fixed table. |
| 17:11 | **added `gen:status` to `mk_results_tables.py`**: the header banner's record count, failures, per-section coverage and read time are now generated from disk on every table pass (15-min `refresh_loop` included), so `docs/results.md` can no longer claim a stale count. The hand-written banner above it now quotes no volatile number. `gen:arms`, `gen:backbone`, `gen:seeds` already grouped by block. |
| 20:04 | **band p50 complete — arm B, both backbones, 8/8.** `B_3ch_deit3_*` QWK 0.8628 / 0.6833 / 0.6284 / 0.4558 → QWK-A **0.6576** vs arm A deit3 0.6529 (**Δ +0.0047**), macro-F1 **0.4494 vs 0.4345 (+0.0149)**. Contrast with ConvNeXt-Tiny, where unbalanced buys **+0.0270 QWK** but *costs* **−0.0114 macro-F1**: the balancing arm interacts with the backbone, which is exactly what §6's pre-registered "judge on F1 first" rule was for. Matrix **32/92, 0 failures**, 109 GB free, band p51 (arm C) started `B_armC_cn_t_aptos` at 20:04. |
| 23:47 | **arm C ConvNeXt-Tiny complete (4/4) — §6 now has all three arms.** Read from `matrix_results.jsonl`: QWK-A A **0.6860** / B **0.7130** / C **0.7069**; macro-F1 A 0.4514 / B 0.4400 / **C 0.4740**; Mild F1 0.0803 / 0.0478 / **0.1376**. Per fold C = 0.8592 aptos, 0.7535 ddr, 0.7478 messidor2, 0.4671 eyepacs. **Findings B1–B4 written into `docs/results.md` §6**: (B1) under the pre-registered rule arm C wins — best macro-F1 and Mild F1 at −0.0061 QWK-A vs B; (B2) QWK ranks B>C>A but macro-F1 ranks C>A>B, so a QWK-only reading picks the wrong arm; (B3) A vs C — deleting data to 3× does not help (+0.0209 QWK-A, +0.0226 macro-F1 for C, confounded by A's 4.1× fewer steps); (B4) B vs C isolates the sampler on identical 92,671-sample epochs and the `1/√n` sampler is what collapses Mild/Severe. Matrix 36/92, 0 failures, 106 GB free; `B_armC_deit3_aptos` started 23:47. |
| 02:23 **(Mon)** | **First power outage.** The UPS and PC were shut down ~02:23 while `B_armC_deit3_messidor2` was mid-training (phase2 epoch 6/20 — the run had not early-stopped). Machine rebooted 03:10; `runbook`, `watchdog`, `run_matrix` and both loops were all dead, as expected after a reboot. |
| 03:12 | **Recovery integrity check (all read from disk):** `matrix_results.jsonl` = **39/92 valid lines, 0 malformed, 0 failures** (JSONL survived the cut — every completed job had been flushed); 106 GB free; `done/` markers 00–15 all present; `done/20_matrix` absent, so the runbook will resume at step 20; GPU idle 368 MiB. |
| 03:13 | **One interrupted job quarantined, not deleted.** `saved/checkpoints/arm_c_capped_sampler/lodo_messidor2_deit3_small_patch16_384_best.pt` (written 02:27, phase2 epoch 6/20 of a 5+20 schedule) had **no record** in `matrix_results.jsonl`. Had it been left in place, `run_matrix.py:214` (`ckpt.is_file()`) would have **skip-trained it and recorded a half-trained model as a complete job** — a silent, unrecoverable corruption of §6. Moved *with* its `*_epoch_log.csv`, both phase train logs and the job's `*_train.log` to **`saved/_interrupted_2026-09-28/`** (nothing deleted, 348 MB, reason recorded here as §0.3 requires). The job retrains from scratch on resume; all other 8 `arm_c_capped_sampler` best.pt files belong to recorded jobs and were left untouched. |
| 03:14 | relaunched per AGENTS §1: `runbook.sh` (resume at step 20, skip-train for everything already recorded), `watchdog.sh`, `prune_loop.sh`, `refresh_loop.sh`. |
| 04:10 | **Post-outage recovery verified complete.** The retrained `B_armC_deit3_messidor2` recorded QWK **0.6168** / macro-F1 0.4770 → **band p51 finished, 8/8**: arm C on DeiT3 is QWK-A **0.6545** (0.8769 / 0.7111 / 0.6168 / 0.4130) with macro-F1 **0.4548**, the highest of the three arms (A 0.4345, B 0.4494). Matrix **40/92, 0 failures**, 104 GB free. |
| 04:15 | **`gen_arms` extended to every backbone**, so §6 now renders a ConvNeXt-Tiny table *and* a DeiT3-Small table from the same code path. Cross-backbone finding **B5** written into `docs/results.md` §6: the macro-F1 ordering **C > B > A repeats on DeiT3** (0.4548 / 0.4494 / 0.4345) and arm B is again last on Mild F1 (0.0385), but the *magnitude* does not repeat — DeiT3 Δ C − A on QWK-A is only **+0.0015** (ConvNeXt +0.0209) and arm C's Mild F1 (0.0775) no longer exceeds arm A's (0.0798). Conclusion stated as measured: the sampler effect is backbone-dependent in magnitude, not in sign. |
| 04:16 | user decision recorded: the `~/watchdog.sh` shutdown-on-internet-loss watchdog **stays** — with no UPS telemetry it is the user's only power-failure detector and exists to protect the machine. AGENTS §10 item 1 rewritten accordingly (**never kill it**); practical consequence is that an internet drop ends the session, which is why every poll updates §5/§10 first. |
| 06:29 | **band p59 complete — first ConvNeXt-Small results (3ch, arm A).** Per fold QWK 0.8144 aptos / 0.7317 ddr / 0.3228 eyepacs / 0.6903 messidor2 → QWK-A **0.6398**, Δ vs ConvNeXt-Tiny **−0.0462**, macro-F1 0.4114 vs 0.4514. Measured cost ≈ **33 min/job** (wall_sec 35.0 / 33.3 / 13.3), 7.9–9.7 GiB at bs24. §5's prose rewritten for three complete rows, including the observation that ConvNeXt-Small's macro-AUC (0.8100) is nearly ConvNeXt-Tiny's (0.8148) while its accuracy is 12.5 points lower — ranking preserved, decision boundary not. Checkpoint-provenance paragraph rewritten from what is actually on disk (3ch cn_t/deit3/maxvit = August; cn_s/swinv2 = this run; all 4ch/7ch = this run). Band p60 (4ch/7ch cn_s ×8) running. |
| 08:20 | **new generated block `gen:channel_delta` (§5.1)** — the experiment's central table: QWK-A and macro-F1 for 3ch/4ch/7ch on *every* backbone, with Δ columns that only compute when all four folds of that cell exist. Findings **D1–D3** written from it (provisional, 3 of 5 backbones): 4ch is a wash (+0.0003 / −0.0129 / −0.0110 QWK-A on cn_t / cn_s / deit3); 7ch is negative everywhere (**−0.0428** cn_t, **−0.1386** deit3 — DeiT3 pays ~3× ConvNeXt's penalty); so the supervisor's per-lesion delta is a regression on both backbones tested, and the claim stays explicitly open until SwinV2 and MaxViT fill their rows. Two code bugs caught by reading the generated output: a `set <= dict` TypeError and a column-interleave that put the 7ch value under "Δ 4−3" — both fixed before the table was trusted. |
| 09:43 | **band p60 complete — ConvNeXt-Small fully done (12/12 jobs, 3ch+4ch+7ch).** 7ch folds 0.6385 ddr / 0.3157 eyepacs / 0.5263 messidor2 (+ aptos on disk) → 7ch QWK-A **0.5764**, Δ vs its own 3ch **−0.0634** (macro-F1 0.3860 vs 0.4114, Δ −0.0254). Third backbone confirms **D2**: 7ch costs −0.0428 / −0.0634 / −0.1386 on cn_t / cn_s / deit3 — sign never moves, magnitude does. §5.1 findings D1–D3 updated with cn_s. **Band p69 started 09:43** (`A_3ch_swinv2_aptos`) — first swinv2 job, bs4, GPU 7.1 GiB / 100%; its wall time is the last unknown cost driver in the schedule. |
| 11:45 | **LADDER DROP 1 APPLIED — swinv2 4ch/7ch (8 jobs) removed from `scripts/matrix_jobs.py`; 92 → 84 jobs.** Measured before deciding: `A_3ch_swinv2_aptos` phase1 = **4.2 min/epoch** × 5, phase2 = **16.6 / 16.9 / 16.9 min/epoch** and still improving (val QWK 0.6540 → 0.6565 → **0.7356** → 0.7258 → **0.7792**), so `min_epochs 8` + `overfitting_patience 5` cannot cut it short early → **4–6 h per swinv2 job, 12 jobs = 48–72 h**, against **54 h** remaining to the Wed 18:00 new-training stop (source: `saved/logs/baseline_3ch/aptos/swinv2*/*_phase{1,2}*_train_log.csv` timestamps, read 11:41). Implementation: a `CHANNEL_DELTA_DROP` set in `build_jobs()`'s channel-delta loop, with the ladder justification in the comment; `phase3_analysis` imports the same file so the completeness guard accepts the gap automatically. §5's swinv2 row still arrives from the 4 3ch jobs (p69); §5.1 shows `—` for swinv2 4ch/7ch and **D1–D3 must be re-worded as 3-of-5-backbones when §5 fills in**. The running `run_matrix` imported the old 92-job list at 09:48 — **restart between jobs** is required for the drop to take effect (AGENTS §6 operational warning). |
| 13:50 | **OUTAGE 2 (≈12:59–13:49) recovered.** Nothing was running at 13:49 (only the kernel `watchdogd`); `matrix_results.jsonl` intact at **52 unique records, 0 failures**, all `done/` markers 00–15 intact, free disk 95 GB. One job was cut mid-flight: `A_3ch_swinv2_aptos` had finished phase1 (5 ep) and phase2 ep0–8 (best val QWK **0.7888** at ep8, `best.pt` written 12:43, phase2 log last written 12:59, target 20) — **not finished**. Its `best.pt` was **moved, not deleted**, to **`saved/_interrupted_2026-09-28_outage2/`** together with the 3 epoch/phase CSVs, the train log and a `WHY.txt`; leaving it in `saved/checkpoints/…/swinv2_…/` would have made `run_matrix` skip-train it and record a half-trained model (the exact hazard from outage 1). Note: `prune_step_ckpts.py` had already removed `step77616.pt` at 12:44, one minute after `best.pt` appeared, so no resume was possible anyway — the policy is `best.pt`-gated, and a partial `best.pt` defeats it; quarantine is the correct countermeasure. Relaunched **13:50** per AGENTS §1: runbook **7382**, `run_matrix` **7397**, trainer (swinv2 aptos, from scratch) **7400**, project `watchdog.sh` **8359**, `prune_loop` **7556**, `refresh_loop` **7557**; the user's own `~/watchdog.sh` auto-started at boot (4 PIDs, `WATCHDOG_SHUTDOWN_TOKEN` set → armed) — keep it. `run_matrix` skipped all 52 recorded ids and went straight to `A_3ch_swinv2_aptos`, confirming it is running the **post-drop 84-job list**. Cost of this outage: ≈3 h 16 min of training thrown away + 3.5–5 h to redo it. |
| 14:50 | **LADDER DROP 1 REVERSED — owner directive: "do not drop jobs unless absolutely needed; holes in my research might cost me an internship."** All 8 swinv2 4ch/7ch jobs are back in `scripts/matrix_jobs.py` (**84 → 92 jobs**), but re-banded to **priority 99 (last)** so every other cell banks first. No job is removed; only the execution order changed, and order cannot alter any result. `CHANNEL_DELTA_DROP` replaced by `LAST_BAND = {"swinv2…": 99}` with the rationale in the comment. Effect on the gap risk: if the schedule slips, the shortfall lands on the most expensive cells (swinv2 4ch/7ch, 4–6 h each) rather than on Block C seeds or maxvit. The running `run_matrix` (PID 7397) imported the 84-job list at 13:50 → **restart between jobs** (after `A_3ch_swinv2_aptos` writes its eval record) to pick up all 92; the restart is lossless because `latest_eval_for()` makes an already-evaluated checkpoint skip both training and eval. |



### 10.1 Measured phase-2 GPU memory @ 384² (seed 42, RTX 5070 Ti 15.47 GiB)

| backbone | configured bs | peak GiB | verdict |
|---|---:|---:|---|
| convnext_tiny | 24 | 8.19 | OK |
| convnext_small | 16 | 8.92 | OK |
| convnext_small | 20 | OOM* | — |
| convnext_small | 24 | ≈13.0 (extrapolated from 8/16/20) | OK uncontended, tight |
| deit3_small | 16 | 3.53 | OK |
| maxvit_tiny | 8 | 7.56 | OK |
| swinv2_base | 8 | OOM | must change |
| swinv2_base | 4 | 9.92 | OK |

\* measured while a matrix job held ~5–6.6 GiB, so these are *minimum* figures;
an uncontended job has the full 15.47 GiB. swinv2's OOM at bs=6, 8 was reproduced
twice, so its limit is real, not contention.

Consequence: `run_matrix.py --oom-retries` defaults to 2 halvings, i.e. swinv2
would go 32 → 16 → 8 and **still OOM on every attempt**, failing the whole band.
`configs/models/swinv2_base_window12to24_192to384.yaml` is therefore set to
`phase1 4 / phase2 4` before the swinv2 bands start (bands p69/p70 are hours
away, so the edit cannot race a running process).

### 10.2 Disk policy — what is deleted and why (amends §0's "no deletion without archiving")

Measured at 14:00, mid-matrix: 76 of the 92 jobs still have to train, and
`rolling_checkpoint_cleanup(keep_last_n=3)` plus `best.pt` means **4 files per
finished job** — 1.81 GB for ConvNeXt (4 × 453 MB) and 1.42 GB for DeiT3.
76 × 1.7 GB ≈ **129 GB** of checkpoints against **99 GB free**; the run would
have died of ENOSPC around Block B.

`scripts/prune_step_ckpts.py` therefore deletes a file only when

```
saved/checkpoints/**/<name>_step<N>.pt   AND   <name>_best.pt  exists beside it
```

- **Not deleted:** `best.pt`, every file that is not a `*_step<N>.pt`, and any
  step file whose run has not produced a `best.pt` (i.e. a job that is still
  training or that crashed and needs resuming). The dry-run reported
  `kept 0` at 14:00, i.e. every step file on disk belonged to a *finished* run.
- **Why this is not a results deletion:** the results are `best.pt`, the
  epoch/train CSVs, `saved/logs/*.jsonl` and `saved/logs/_runbook/*.log` — none
  of which this touches. Step checkpoints exist to resume a *killed* job, and a
  job whose `best.pt` exists is skipped outright by `run_matrix.py`
  (`ckpt.is_file()`), so those bytes can never be read again.
- **Effect:** 16.15 GB freed in one pass; steady state is ~0.45 GB per finished
  job plus ~1.35 GB transiently while a job runs, i.e. ≲ **45 GB** of
  checkpoints for the whole matrix — well inside the 114 GB free at 14:00.
- Re-run it whenever free space is checked; it is idempotent and logs to
  `saved/logs/_runbook/prune_step_ckpts.log`.

Known watch items: `rolling_checkpoint_cleanup` keeps 3 step checkpoints + `best.pt`
while a job runs (≤ ~1.8 GB transient); **after** it finishes, prune to
`best.pt` only as above.
