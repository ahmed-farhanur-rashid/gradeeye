# GradeEye — Diabetic Retinopathy Grading Pipeline

5-class (ICDR 0–4) diabetic retinopathy grading with **leave-one-domain-out
(LODO)** evaluation across four public fundus sources — EyePACS, APTOS,
Messidor-2, DDR.

- **Backbones:** ConvNeXt-Tiny, ConvNeXt-Small, DeiT-3-Small (384),
  MaxViT-Tiny (384), SwinV2-Base (192→384)
- **Head:** CBAM attention (`cbam_num_stages: 2`) + **CORN** ordinal regression
  (4 independent binary sub-problems), two-phase schedule (5 frozen epochs →
  20 full fine-tune epochs)
- **Input variants:** `3ch` RGB · `4ch` RGB + one fused any-lesion channel ·
  `7ch` RGB + four separate per-lesion channels (MA / HE / EX / SE)
- **Primary metric:** Quadratic Weighted Kappa (QWK) on the held-out source's
  full test set

**Every dataset used here is validated as exactly 5-class
(0=No DR, 1=Mild, 2=Moderate, 3=Severe, 4=Proliferative DR) at manifest
building, split construction and dataset construction — all three hard-fail on
any other label cardinality.**

## Layout of this repository

```
README.md
docs/
  methodology.md          # what this run is and why
  results.md              # this run's numbers (filled from disk, never by hand)
  results_pilot_2026-08.md# archived August pilot — NOT this run
  todo.md                 # run plan, gates, risks, live evidence
  analysis/               # figures + generated tables
configs/
  models/                 # 5 backbones (what the model is)
  lodo_balanced/          # 4 folds, downsampled training pools
  lodo_unbalanced/        # 4 folds, full training pools (test surface lives here)
  variants/               # four_ch_union / seven_ch_lesions / arm_c_capped_sampler
scripts/                  # runbook, watchdog, matrix runner, analysis, smoke tests
src/                      # library code + `python -m` entry points
data/
  FGADR-Seg-set_Release/  # FGADR — lesion masks only (non-commercial, see docs)
  raw/                    # DDR, IDRiD and other raw downloads
  processed/<source>/     # 384x384 images, 106,630 total, globally unique basenames
  processed/segmentation_pooled_{ma,he,ex,se,union}/
  train/, val/            # balanced (downsampled) manifests
  splits/lodo_unbalanced/ # the reporting test surface
saved/
  checkpoints/            # grading + segmentation checkpoints
  logs/                   # eval_results.jsonl (append-only), matrix_results.jsonl, ...
```

## Running the pipeline

### One-shot / manual

```bash
# data CLI
python -m src.data.cli manifests --dataset all
python -m src.data.cli preprocess --dataset all
python -m src.data.cli splits
python -m src.data.lodo_configs --archs convnext_tiny

# train one cell of the matrix (three-axis deep-merge at invocation time;
# add --variant-config for four_ch_union / seven_ch_lesions / arm_c_capped_sampler)
python -m src.train \
    --model-config configs/models/convnext_tiny.yaml \
    --lodo-config configs/lodo_balanced/aptos.yaml

# evaluate on the fixed test surface
python -m src.eval.evaluate \
    --checkpoint saved/checkpoints/baseline_3ch/aptos/convnext_tiny/lodo_aptos_convnext_tiny_best.pt \
    --manifest data/splits/lodo_unbalanced/lodo_aptos_test_full.csv
```

### The run book (how this experiment is actually driven)

```bash
bash scripts/runbook.sh            # run or resume everything, from the top
bash scripts/runbook.sh --status   # where are we, change nothing
```

`runbook.sh` is a resumable state machine. Every step records a marker under
`saved/logs/_runbook/done/`, and every step independently skips work already on
disk (segmentation checkpoints, mask pools, grading checkpoints, evaluation
records). Killing it — or losing power — and re-running it continues from the
first unfinished step and never overwrites another step's outputs.

| Step | What it does |
|---|---|
| `00_smoke` | all five backbones × 1 epoch, then normalise the epoch budgets |
| `10_seg_multitask` | 5-head U-Net (MA/HE/EX/SE/UNION) on FGADR+DDR+IDRiD, 2,244 imgs |
| `11_seg_union` | 1-head union-only control, same 2,244 images |
| `12_seg_eval` | per-lesion Dice/IoU on the 436-image held-out pool |
| `13_pools` | five flat uint8 pools over all 106,630 grading images |
| `14_pool_gate` | count + DRDataset-resolution + format + density gate (**hard**) |
| `15_prune_pools` | re-verifies the gate, then drops superseded August pools |
| `20_matrix` | 92 jobs in priority order → `matrix_results.jsonl` |
| `30_analysis` | collect / bootstrap / calibration / summary tables |

`scripts/watchdog.sh` relaunches `runbook.sh` if it dies while no worker is
running. Failures are soft by default: a step logs to
`saved/logs/_runbook/<step>.log` and the runbook moves on; per-job failures
append to `matrix_failures.jsonl` (cap 10) and the run still reaches analysis.

### Auxiliary-channel prerequisites

```bash
# segmentation checkpoints (already covered by runbook steps 10-11), then:
python -m src.segmentation.generate_pools_multitask \
    --checkpoint saved/checkpoints/seg_multitask/best.pt \
    --sources eyepacs aptos messidor2 ddr --mode soft
```

Pools are written **flat** (`data/processed/segmentation_pooled_ma/<basename>.png`),
never per-source, because `DRDataset` resolves masks only as
`<seg_dir>/<basename>` or `<seg_dir>/<stem>.png` and silently substitutes an
all-zero channel on a miss. Always run the coverage gate before any 4ch/7ch
training job.

## Key design decisions

- **Five backbones, three families** (CNN / ViT / hybrid), so neither the
  channel question nor the calibration question can be answered as an
  artifact of one architecture.
- **CORN, not CORAL** — the 4 independent binary sub-problems are what make
  *per-threshold* calibration analysis possible; CORAL's rank-consistent joint
  decoder does not expose them.
- **Two-phase schedule** — 5 epochs with a frozen backbone (head LR `1e-3`),
  then 20 epochs full fine-tune (head `1.22e-4`, backbone `1.22e-5`, cosine,
  `min_epochs 8`, `overfitting_patience 5`). All five model YAMLs are
  normalised to this budget.
- **Fixed test surface** — `data/splits/lodo_unbalanced/lodo_<source>_test_full.csv`
  for every arm, variant and fold. The older `data/test/*/manifest.csv` files
  are re-weighted and are never reported.
- **Three class-balancing arms** — A: downsample to ≤3× rarest (deletes data);
  B: keep everything, `1/√n` sampler; C: keep everything, sampler capped at
  3× rarest. B vs C is the clean ratio comparison; A vs C additionally differs
  in epoch length and is reported with that caveat.
- **Segmentation** — one 5-head U-Net (EfficientNet-B4 encoder) trained once on
  FGADR + DDR + IDRiD (2,244 images) and reused for all four grading folds, plus
  a 1-head union-only control on the same images so "4 separate vs 1 fused
  mask" is not confounded by training-set size.
- **Soft, not binarised** — pools are `uint8(prob*255)`. Measured rationale in
  `docs/methodology.md` §6.4 and `saved/logs/_runbook/probe_heads.json`.
- **Primary metric is QWK**, with per-class F1 reported alongside because a
  balancing scheme that lifts QWK by collapsing Mild is not an improvement.
- **Threshold calibration** — fit on the *validation* set only
  (`src.eval.calibrate_thresholds`), never on the test set.

## Setup

```bash
pip install -r requirements.txt --break-system-packages
```

Kaggle API credentials are required for dataset downloads
(`~/.kaggle/kaggle.json`, per https://www.kaggle.com/docs/api). For the EyePACS
and APTOS competitions you must also click "I Understand and Accept" on each
competition's page before the API will allow downloads.

## Data licences

FGADR is available **for non-commercial research purposes only** and any public
text using it must cite Zhou, Wang, Huang, Cui & Shao,
*A Benchmark for Studying Diabetic Retinopathy: Segmentation, Grading, and
Transferability* (arXiv:2008.09772). FGADR images and the FGADR-derived mask
pools are never uploaded to a public host. Full terms and the downstream
publishing implications: `docs/methodology.md` §10.
