# GradeEye

**Per-Threshold Calibration of Ordinal Diabetic Retinopathy Grading Under Dataset Shift**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24982009.svg)](https://doi.org/10.5281/zenodo.24982009)

[Preprint (latest version)](https://doi.org/10.5281/zenodo.24982009) · [Preprint v1.0](https://doi.org/10.5281/zenodo.24982010) · [Methodology](docs/METHODOLOGY.md) · [Citation](#citation)

GradeEye is a research implementation and experimental repository for studying probability calibration in ordinal diabetic retinopathy (DR) grading under dataset shift. It examines whether fitting separate corrections at each severity boundary improves the calibration of a grader transferred to a different fundus dataset, without fitting calibration parameters on that target dataset.

The study compares **192 graders across 106,630 graded images, four datasets, four backbones, four training arms, and three seeds** using leave-one-dataset-out evaluation. Both conditional ordinal probabilities and cumulative screening probabilities are assessed.

## Repository guide

- **Read the study:** [preprint](https://doi.org/10.5281/zenodo.24982009), [methodology](docs/METHODOLOGY.md), and [main findings](#main-findings).
- **Inspect the existing results without retraining:** [calibration summary](results/calibration/calibration_summary.csv), [paper tables](results/paper/), and [figures](docs/figures/).
- **Reproduce the experiment:** follow the [experimental workflow](#experimental-workflow), from dataset preparation to reporting.
- **Reuse or cite the work:** see [study outputs](#study-outputs), [limitations](#limitations), and [citation](#citation).

## Study design

Diabetic retinopathy (DR) was graded on a five-point scale from no DR (0) to proliferative DR (4). Four datasets comprising **106,630 graded images** were evaluated by leave-one-dataset-out validation. In each fold, one complete dataset was reserved for external testing. The remaining three were divided into training, validation, and in-domain test partitions. Model checkpoints were selected by quadratic weighted kappa (QWK) on source validation images. Calibration parameters were fitted on validation logits from the selected checkpoint and held fixed for both test sets.

Four severity boundaries were modeled by conditional ordinal regression (CORN). At each boundary, two probabilities were evaluated. For example, the second head was assessed for its estimate of at least moderate DR **among images with some DR**. For assessment of **referable DR among all images**, that conditional probability was multiplied by the probability of any DR. Through this distinction, errors in an individual head and errors in the resulting screening probability could both be examined.

Four calibration treatments were compared on identical predictions from each grader.

| Treatment | Adjustment fitted on source validation data |
|---|---|
| Raw | Original logits were retained. |
| Global temperature | One temperature was fitted per grader and shared across its four heads. |
| Per-threshold temperature | A separate temperature was fitted for each head. |
| Per-threshold bias | A separate additive log-odds offset was fitted for each head. |

The four grading datasets were EyePACS, APTOS, Messidor-2, and DDR. The four backbones were ConvNeXt-Tiny, ConvNeXt-Small, DeiT-III-Small, and MaxViT-Tiny. Each backbone was evaluated under four grading conditions:

| Training arm | Input and sampling policy |
|---|---|
| `unbalanced` | RGB, natural sampling |
| `balanced` | RGB, class-balanced sampling with replacement |
| `4ch_unbalanced` | RGB plus a lesion-union soft mask, natural sampling |
| `7ch_unbalanced` | RGB plus four lesion-specific soft masks, natural sampling |

The resulting matrix comprises 4 arms × 4 backbones × 4 held-out datasets × 3 seeds = **192 graders**. Calibration treatments are applied to the same grader predictions rather than to separately trained graders. The calibration objectives, inclusion rules, metric definitions, and aggregation procedure are given in the [methodology](docs/METHODOLOGY.md).

## Main findings

Mean scores for referable DR on the held-out datasets are reported below. Equal weight was given to each grader. Lower values are favorable for all three metrics.

| Calibration method | Brier score | Negative log-likelihood | Expected calibration error |
|---|---:|---:|---:|
| Raw predictions | 0.09287 | 0.35701 | 0.09333 |
| Global temperature | **0.08734** | 0.30973 | 0.09204 |
| Per-threshold temperature | 0.08762 | **0.30780** | **0.08946** |
| Per-threshold bias | 0.09093 | 0.34745 | 0.09198 |

Lower held-out Brier scores and negative log-likelihoods were obtained with both temperature methods than with raw predictions. The lowest mean Brier score was obtained with global scaling, whereas the lowest mean negative log-likelihood and expected calibration error were obtained with per-threshold scaling. The ordering varied across datasets and severity boundaries: on APTOS and DDR, lower Brier scores were obtained with per-threshold scaling at all four boundaries. On EyePACS, lower scores were obtained with global scaling at the first two boundaries and with per-threshold scaling at the last two. These are descriptive paired comparisons across graders evaluated on the same target images. [Transfer figure](docs/figures/calibration_transfer_brier.png)

## Limitations

The results describe calibration transfer under the particular datasets, grading arms, backbones, and splits studied. Per-threshold temperature scaling does not uniformly outperform global scaling, and the paired comparisons should not be interpreted as establishing universal superiority or clinical readiness.

Source validation data are used both to select grading checkpoints and to fit calibrators; no separate calibration partition is used in this protocol. The held-out dataset is not used to fit the calibrators. Within-source grouping reduces leakage risk but does not establish that all cross-dataset overlap has been excluded. Patient-level independence cannot be assumed where patient or examination identifiers are unavailable. Test bootstrap intervals quantify uncertainty conditional on the fitted models and available resampling units, rather than the full uncertainty of retraining the pipeline.

GradeEye is a research artifact, not a clinically validated screening or diagnostic system.

## Experimental workflow

The complete sequence is given below, from the original dataset releases through training, calibration, and figure generation. All commands are intended to be executed **in order, in one Bash session, from the repository root**. A fresh working copy with empty training and cache directories is assumed. Fresh checkpoints are written under `runs/`, and new analysis outputs are written under `results/local-run/`. The distributed study outputs are indexed at the end of this README.

**Before starting:** Full reproduction requires a CUDA-capable GPU, separately obtained datasets, and substantial disk space. The RGB and lesion-mask caches alone have an estimated combined footprint of approximately 120 GiB (see step 3), excluding raw datasets, checkpoints, and other outputs. Allow additional headroom for temporary files and local variations. If you only want to inspect the reported results, use the archived CSVs, tables, and figures instead of running the training pipeline.

### 1. Environment and hardware

The study was conducted on Linux with Python 3.12, PyTorch 2.12.0 (CUDA 13.0), torchvision 0.27.0, timm 1.0.30, and an NVIDIA GeForce RTX 5070 Ti with 15.47 GiB of GPU memory. The original software versions are recorded in the per-run `meta.json` files. Dependencies are listed in [requirements.txt](requirements.txt); version ranges are used there, so a fresh installation can resolve to different versions. CUDA-enabled PyTorch and access to the pretrained timm weights are required for the GPU training configuration shown here.

```bash
python3.12 -m venv .venv-study
source .venv-study/bin/activate
python -m pip install -r requirements.txt
python -c 'import torch; assert torch.cuda.is_available(), "CUDA-enabled PyTorch is required"; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'

SEEDS=(42 43 44)
STAGES=(unbalanced balanced 4ch_unbalanced 7ch_unbalanced)
export STUDY_OUT=results/local-run
```

### 2. Dataset layout

The original releases must be obtained separately and extracted under `data/raw/`. The case-sensitive names used by the readers are listed below. For EyePACS, labeled images from both original partitions are required. For Messidor-2, the adjudicated five-point grades are used. FGADR and IDRiD are read during cache construction; the lesion annotations are used later for segmenter training. [Dataset registry](src/data/registry.py) · [Data configuration](configs/data.yaml)

| Directory under `data/raw/` | Required contents |
|---|---|
| `eyepacs/` | `train/` and `test/` with JPEGs ending in `.jpeg`, plus `trainLabels.csv` and `testLabels.csv.csv` (literal double suffix) |
| `aptos/` | `train_images/*.png` and `train.csv` |
| `messidor2/` | `messidor-2/images/` and `messidor_data.csv` |
| `DDR-dataset/DR_grading/` | `train/`, `valid/`, `test/` and their corresponding `train.txt`, `valid.txt`, `test.txt` |
| `FGADR-Seg-set_Release/Seg-set/` | `Original_Images/`, `DR_Seg_Grading_Label.csv`, and the original `Microaneurysms_Masks/`, `Hemohedge_Masks/`, `HardExudate_Masks/`, `SoftExudate_Masks/` |
| `A. Segmentation/` (IDRiD) | `1. Original Images/` and `2. All Segmentation Groundtruths/` with their original training, testing, and lesion subfolders |
| `B. Disease Grading/` (IDRiD) | `1. Original Images/` and `2. Groundtruths/` with the original training and testing images and grading CSVs |

### 3. Image preparation and fold construction

Images are cropped to the retinal field, padded to a square, resized to 384 × 384, and stored as memory-mapped RGB arrays. Within-source perceptual matches and available patient or acquisition keys are grouped before partitioning. The source partitions are drawn once with split seed 1234 and reused across model seeds. Approximately 45 GiB is needed for RGB caches and a further 74.84 GiB for the lesion masks generated in step 6, in addition to the raw releases, checkpoints, and evaluation outputs.

```bash
python scripts/00_preprocess.py --dry-run
python scripts/00_preprocess.py --yes
python scripts/01_make_balanced.py
```

The dry run can be used to check recognized dataset counts and storage before decoding. Fold manifests are written under `data/processed/folds/<held-out dataset>/`. The expected row counts are shown below. Class-balanced sampling weights are calculated from training labels only.

| Held-out source | Training | Validation | In-domain test | Held-out test |
|---|---:|---:|---:|---:|
| EyePACS | 14,338 | 1,793 | 1,797 | 88,702 |
| APTOS | 82,372 | 4,001 | 10,299 | 3,662 |
| Messidor-2 | 83,910 | 4,001 | 10,487 | 1,744 |
| DDR | 75,286 | 4,000 | 9,412 | 12,522 |

### 4. Grading pilots and RGB pool comparison

An effective batch size of 64 was used for each backbone. The measured microbatch and accumulation settings are supplied in [batch_sizes.json](batch_sizes.json). On a GPU with a different memory capacity, local settings can be measured at this point with `python tools/find_batch_size.py`; that command writes the batch-size file. Before the main matrix, the schedule was assessed with validation-only APTOS-fold pilots at seed 42.

```bash
python scripts/03_train_unbalanced.py --pilot --folds aptos --seeds 42
python scripts/03_train_unbalanced.py --seeds "${SEEDS[@]}"
python scripts/04_train_balanced.py --seeds "${SEEDS[@]}"
```

In the first RGB arm, images were sampled in natural proportions. In the second, all training images were retained and sampled with replacement, with equal expected draws per grade. The same unweighted CORN loss was used in both arms. Five epoch-equivalents of head training were followed by up to 30 epoch-equivalents of fine-tuning. Exponential moving average weights were evaluated every 250 steps, with early stopping after 26 validation intervals without improvement during eligible fine-tuning. The per-fold step budgets are specified in [configs/train.yaml](configs/train.yaml).

The sampling policy for the lesion-channel arms was selected from the two sets of 48 validation scores. A mean QWK difference of at least 0.005 was resolved in favor of the higher mean. For a smaller gap, the majority across the 16 backbone–fold cells was specified, with an 8–8 tie resolved in favor of natural sampling. The recorded means can be checked after RGB training.

```bash
python - <<'PYRUN'
import json
from pathlib import Path
from statistics import mean

for stage in ("unbalanced", "balanced"):
    files = sorted(Path("runs", stage).glob("*/*/seed_*/metrics.json"))
    assert len(files) == 48, f"{stage}: expected 48 runs, found {len(files)}"
    print(stage, f"{mean(json.loads(f.read_text())['val']['qwk'] for f in files):.5f}")
PYRUN
```

Mean validation QWK was 0.84814 with natural sampling and 0.81561 with balanced sampling. Natural sampling was therefore carried forward in the recorded experiment.

### 5. Segmentation ablation

An EfficientNet-B4 U-Net was trained on FGADR and IDRiD lesion annotations. Four configurations were assessed by crossing input size (384 or 512 pixels) with input enhancement (neutral RGB or green-channel CLAHE). Each candidate is assigned a distinct run directory so that all four can be evaluated with seed 42.

```bash
for mode in green_clahe none; do
  for size in 384 512; do
    python scripts/02_train_segmentation.py --stages train --seeds 42 \
      --set "runs_root=runs/_seg_ablation/${mode}_${size}" \
      --set "seg.input_enhance=$mode" --set "seg.train_size=$size"
  done
done

python - <<'PYRUN'
import json
from pathlib import Path

root = Path("runs/_seg_ablation")
for name in ("green_clahe_384", "green_clahe_512", "none_384", "none_512"):
    path = root / name / "segmentation/unet/fgadr_idrid/seed_42/metrics.json"
    print(name, f"{json.loads(path.read_text())['best']['dice']:.4f}")
PYRUN
```

Selection was based on mean validation Dice across microaneurysms, haemorrhages, hard exudates, soft exudates, and their union. In the order printed above, the recorded scores were **0.1996, 0.2097, 0.2082, and 0.2222**. The neutral 512-pixel configuration was selected and retrained.

### 6. Soft-mask generation and lesion-channel grading

The selected segmenter was trained at **512 pixels**. For grading, inference was performed at **384 pixels**, and unthresholded predictions were quantized to 8-bit soft masks. The same cache was used for both input variants. In the 4-channel arm, the union mask was appended to RGB. In the 7-channel arm, the four lesion-specific masks were appended separately.

```bash
python scripts/02_train_segmentation.py --stages train --seeds 42 \
  --set seg.input_enhance=none --set seg.train_size=512
python scripts/02_train_segmentation.py --stages pools --seeds 42 --yes \
  --set seg.input_enhance=none --set seg.train_size=512 --set seg.infer_size=384
python scripts/05_train_4ch.py --pool unbalanced --seeds "${SEEDS[@]}"
python scripts/06_train_7ch.py --pool unbalanced --seeds "${SEEDS[@]}"
```

By this stage, 48 grading runs should have been completed in each of the four arms. A completed run is identified by its `DONE.json` and the recorded sizes and SHA-256 hashes of its outputs. Its best checkpoint, configuration, training log, metrics, and validation and test logits are retained under `runs/<stage>/<backbone>/<fold>/seed_<seed>/`. Valid completed training runs are skipped when a stage is invoked again.

### 7. Grading evaluation, calibration, and reporting

The four grading stages are selected explicitly so that segmentation and pilot outputs are excluded. With `--tta flip`, both unaugmented single-model results and additional flip-averaged test results are emitted by script 07. Seed ensembles are reported separately. For the calibration comparison in script 08, the unaugmented logits of each individual checkpoint are used.

```bash
python scripts/07_evaluate.py --runs-root runs --stages "${STAGES[@]}" \
  --seeds "${SEEDS[@]}" --tta flip --bootstrap 200 --bootstrap-by patient \
  --out "$STUDY_OUT/eval"

python scripts/08_calibration.py --runs-root runs --stages "${STAGES[@]}" \
  --seeds "${SEEDS[@]}" --bootstrap 200 --bootstrap-by patient \
  --out "$STUDY_OUT/calibration"

python scripts/09_report.py --runs-root runs --stages "${STAGES[@]}" \
  --seeds "${SEEDS[@]}" --expected-seeds 3 --bootstrap 200 \
  --cal-dir "$STUDY_OUT/calibration" --out "$STUDY_OUT/paper" \
  --fig-dir "$STUDY_OUT/figures"
```

Calibrators are fitted on validation data and scored separately on validation, in-domain test, and held-out test data. Brier score, negative log-likelihood, equal-width and adaptive calibration error, and event prevalence are reported for the conditional and cumulative views. For selected test metrics, percentile intervals are obtained from 200 bootstrap resamples, clustered by patient where identifiers are available and by image otherwise. Script 09 checks for the three expected seeds per fold before reporting four-fold summaries. A complete calibration summary contains **2,304 rows** (192 graders × four calibration treatments × three splits).

### 8. Referable-DR summary and calibration transfer figure

The following final step is run on the outputs just generated in step 7. The referable-DR summary is printed, and the transfer figure is written alongside the standard figures from script 09. Within each held-out dataset and severity boundary, the two temperature methods are paired by training arm, backbone, and seed before averaging. A negative difference indicates a lower Brier score with per-threshold scaling.

```bash
MPLBACKEND=Agg python - <<'PYRUN'
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd

out = Path(os.environ["STUDY_OUT"])
summary = pd.read_csv(out / "calibration/calibration_summary.csv")
held_out = summary.query("split == 'ood_test'")
assert len(summary) == 2304 and held_out.groupby("method").size().eq(192).all()
metrics = ["brier_cum_1", "nll_cum_1", "ece_cum_1"]
print(held_out.groupby("method")[metrics].mean().round(5))

table = pd.read_csv(out / "paper/calibration_table.csv")
rows = table.query("split == 'ood_test' and view == 'cum'")
pairs = rows.pivot(index=["fold", "threshold", "stage", "arch", "seed"],
                   columns="method", values="brier")
delta = pairs["temperature"] - pairs["global_temperature"]
groups = delta.groupby(level=["fold", "threshold"])
assert len(groups) == 16 and groups.count().eq(48).all()
grid = groups.mean().unstack().loc[
    ["eyepacs", "aptos", "messidor2", "ddr"], ["y>0", "y>1", "y>2", "y>3"]
]

fig, ax = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
limit = grid.abs().max().max()
cmap = LinearSegmentedColormap.from_list("transfer", ["#165888", "#f8f7f4", "#a94715"])
image = ax.imshow(grid, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
ax.set_xticks(range(4), ["Grade ≥1", "Grade ≥2\n(referable DR)", "Grade ≥3", "Grade 4"])
ax.set_yticks(range(4), ["EyePACS", "APTOS", "Messidor-2", "DDR"])
ax.xaxis.tick_top()
ax.tick_params(length=0, pad=7)
for spine in ax.spines.values():
    spine.set_visible(False)
for i in range(4):
    for j in range(4):
        value = grid.iloc[i, j]
        color = "white" if abs(value) > 0.65 * limit else "#161a22"
        ax.text(j, i, f"{value:+.5f}", ha="center", va="center", color=color, fontsize=12)
bar = fig.colorbar(image, ax=ax, location="bottom", shrink=0.84, pad=0.09, aspect=40)
bar.set_label("Paired change in Brier score (per-threshold − global)")
fig.savefig(out / "figures/calibration_transfer_brier.png", dpi=300)
PYRUN
```

## Study outputs

The corresponding artifacts from the completed study are provided below. Archived grading-run metadata and logits are organized under `models/`; the commands above generate their own run folders and analysis products from the original datasets.

| Artifact | Contents |
|---|---|
| [Methodology](docs/METHODOLOGY.md) | Study rationale, calibration equations, training protocol, and interpretation of the paired figure |
| [Calibration summary](results/calibration/calibration_summary.csv) | One row per grader, split, and calibration treatment |
| [Evaluation results](results/eval/) | Single-model metrics, ID–OOD gaps, seed summaries, and ensemble metrics |
| [Paper tables](results/paper/) | Completeness checks, per-fold grading results, per-threshold calibration, and LaTeX tables |
| [Study figures](docs/figures/) | Reliability diagrams, confusion matrices, fold-level QWK plots, and the calibration transfer figure |

## Citation

If you use GradeEye or its reported findings in your research, please cite the corresponding preprint.

**Ahmed Farhanur Rashid, Ujjal Vowmick, and Prokrity Banarjee.** (2026). *Per-Threshold Calibration of Ordinal Diabetic Retinopathy Grading Under Dataset Shift* (Version 1.0). Zenodo. https://doi.org/10.5281/zenodo.24982010

```bibtex
@misc{rashid2026gradeeye,
  author       = {Rashid, Ahmed Farhanur and Vowmick, Ujjal and Banarjee, Prokrity},
  title        = {Per-Threshold Calibration of Ordinal Diabetic Retinopathy Grading Under Dataset Shift},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {1.0},
  doi          = {10.5281/zenodo.24982010},
  url          = {https://doi.org/10.5281/zenodo.24982010}
}
```

The [concept DOI](https://doi.org/10.5281/zenodo.24982009) identifies the preprint across all versions and resolves to the latest published revision. For reproducibility, use the version-specific DOI corresponding to the revision consulted.
