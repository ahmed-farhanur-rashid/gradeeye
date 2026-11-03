# Methodology

> **This document describes the 2026-09 redo run** (FGADR-anchored segmentation,
> three class-balancing arms, five backbones, three input-channel variants).
> The August 2026 pilot that preceded it is archived in
> [`results_pilot_2026-08.md`](results_pilot_2026-08.md) and is never quoted as
> this run's numbers. The run plan, gates and live evidence live in
> [`todo.md`](todo.md).

## 1. Problem Statement

Diabetic retinopathy (DR) is a leading cause of preventable blindness worldwide. Automated grading of fundus photographs into severity levels is a clinically meaningful screening task, but conventional training pipelines typically assume that the training and deployment populations are drawn from the same data distribution. In practice, fundus images are acquired from heterogeneous devices, patient populations, and clinical sites, which induces substantial **domain shift** between training and deployment cohorts. Models that achieve strong in-domain accuracy frequently degrade catastrophically when applied to out-of-domain imagery.

A growing body of recent work has established that domain shift matters specifically for DR grading: the GDRNet / GDRBench line of work (Che et al., 2023) introduced an eight-dataset public benchmark with explicit leave-one-domain-out and extreme single-domain-generalization protocols and showed that standard training recipes suffer large accuracy and AUC gaps under cross-domain evaluation. The DRGen work (Atwany & Yaqub, 2022) framed the cross-domain gap as a generalization problem and proposed training-time interventions to seek flatter minima. The DECO line of work (Xia et al., 2024) addressed the same gap through representation disentanglement of retinal and domain-specific latents. These contributions establish that **closing the cross-domain accuracy gap** is an active research line; methods to achieve it now exist (FundusAug, hybrid losses, domain-class-aware rebalancing, representation disentanglement, augmentation-based domain generalization).

This work does not propose a new method to close the cross-domain accuracy gap. Two questions are asked instead.

**Question 1 (the primary ask of this run).** Does feeding the grader *lesion-specific* spatial evidence, rather than a single fused lesion map, improve out-of-domain grading? Prior work reports only marginal gains from adding one learned segmentation channel (the August pilot's four-channel variant gained +0.07 QWK points over three channels, well below the pre-registered ≥ 2-point bar). The present run holds the segmenter, the training pool and the schedule fixed and varies only **how many and how separated** the auxiliary channels are: one fused any-lesion channel (4-channel) versus four separate per-lesion channels (7-channel), each against a 3-channel RGB baseline.

**Question 2 (the diagnosis).** Are the *probabilities* produced under domain shift trustworthy? The CORN-style ordinal regression head (Cao, Mirjalili & Raschka, 2020) decomposes a $K$-class ordinal problem into $K-1$ independent binary sub-problems, one per ordinal threshold. Recent calibration reports in the DR literature report a single aggregate expected-calibration error on the final categorical prediction, or a single scalar on a binarized referable endpoint. The aggregate hides the question: **each CORN sub-problem corresponds to a different class-imbalance regime, and their calibration may diverge under domain shift.** This work asks whether the per-threshold calibration of a CORN head is jointly degraded and structurally divergent under true leave-one-domain-out generalization, and whether that divergence is interpretable in terms of the per-threshold class distribution.

Supporting prior evidence for Question 2: El Bellaj et al. (2026) proposed an evidential ordinal regression head and reported that uncertainty under domain shift is miscalibrated; Sheng, Dong, Wu & Liang (2026, "ORDER-DR") reported scalar ECE on a binarized referable-DR endpoint rising from 0.049 in-distribution to 0.160 on external validation; and Poyrazer, Yağcı & Erten (2026) benchmarked three pretrained backbones as frozen feature extractors and reported that **temperature scaling — the standard post-hoc calibration remedy — fails under cross-dataset shift** (development ECE ≤ 0.022, external 0.086–0.149 after re-scaling), together with a catastrophic Mild-(grade 1)-class collapse (F1 = 0.000 for two of three encoders, 0.153 for the best).

## 2. Task Definition

### 2.1 Ordinal Grading

The task is formulated as **5-class ordinal classification** of fundus photographs into the international clinical DR severity scale:

| Grade | Label | Clinical description |
|------:|:-----:|:---------------------|
| 0 | No DR | No abnormalities |
| 1 | Mild NPDR | Microaneurysms only |
| 2 | Moderate NPDR | More than microaneurysms but less than severe |
| 3 | Severe NPDR | Extensive intraretinal hemorrhages |
| 4 | Proliferative DR | Neovascularization or vitreous hemorrhage |

The ordinal nature of the labels is exploited through the choice of loss function (§4.4).

### 2.2 Out-of-Domain Evaluation Protocol

Each model is trained on a union of $N-1$ domains and evaluated on the held-out $N$-th domain. The training sources are pooled and partitioned into a training set and a stratified validation set (10% of the training pool). The held-out domain contributes only to the test set. Reported metrics are computed exclusively on the held-out domain's test partition, which the model never observed in either training or model selection.

**The test surface is fixed and non-negotiable:** `data/splits/lodo_unbalanced/lodo_<source>_test_full.csv` for all four folds, in every arm and every variant:

| Fold (held out) | Test images | No DR | Mild | Moderate | Severe | PDR |
|---|---:|---:|---:|---:|---:|---:|
| EyePACS | 88,702 | 65,343 | 6,205 | 13,153 | 2,087 | 1,914 |
| APTOS | 3,662 | 1,805 | 370 | 999 | 193 | 295 |
| Messidor-2 | 1,744 | 1,017 | 270 | 347 | 75 | 35 |
| DDR | 12,522 | 6,266 | 630 | 4,477 | 236 | 913 |

The older `data/test/<source>/manifest.csv` files are re-weighted subsamples and are **never** used for reporting.

This protocol is a deliberate subset of the larger GDRBench benchmark (Che et al., 2023), restricted to the four fundus domains used here. The choice of four domains is a practical throughput constraint, not a methodological one. The LODO protocol is **strictly stronger** than the per-domain test protocol used by DRGen (Atwany & Yaqub, 2022) and the single-pooled-split protocol used by El Bellaj et al. (2026), both of which allow training-time exposure to samples from the same population as the test set.

## 3. Data

### 3.1 Grading Sources

Four publicly available fundus photograph datasets are the grading domains. They differ in acquisition device, native resolution (≈ 640×480 to over 3000×3000 before preprocessing), patient population, and native grading scheme.

All images are preprocessed once to 384×384 and stored under `data/processed/<source>/`. This run verified **106,630** such images, all readable, all exactly 384×384, with globally unique basenames across the four sources (uniqueness is what lets the auxiliary pools be stored flat — §6).

| Source | Test images (fixed surface) | Train pool — *balanced* arm | Train pool — *full* arm |
|---|---:|---:|---:|
| EyePACS | 88,702 | 4,887 | 16,135 |
| APTOS | 3,662 | 22,177 | 92,671 |
| Messidor-2 | 1,744 | 23,609 | 94,397 |
| DDR | 12,522 | 21,301 | 84,697 |

(The train-pool rows are for the fold that holds *that* source out; e.g. the APTOS-fold model trains on 22,177 balanced / 92,671 full EyePACS+Messidor-2+DDR images.)

The four-source pool is a strict subset of GDRBench's eight-source pool; the remaining four GDRBench sources are not used as grading domains here.

### 3.2 Segmentation Sources (FGADR, DDR, IDRiD)

Pixel-level lesion annotation comes from three additional corpora, used **only** to train the auxiliary segmenter (§6) and never as grading domains:

- **FGADR Seg-set** (`data/FGADR-Seg-set_Release/Seg-set/`, 1,842 images) — the anchor of this run. Four of its six lesion annotations are used: `Microaneurysms_Masks`, `Hemohedge_Masks`, `HardExudate_Masks`, `SoftExudate_Masks`. `IRMA_Masks` (159 files, non-binary values) and `Neovascularization_Masks` (49 files) are excluded because the four grading lesion types do not include them.
- **DDR lesion segmentation** (`data/raw/DDR-dataset/lesion_segmentation/`, 757 images) — all four lesion masks verified present.
- **IDRiD lesion segmentation** (`data/raw/A. Segmentation/`, 54 train + 27 test) — IDRiD's "missing" mask files are **empty masks, not absent samples** (train {4:26, 3:27, 2:1}, test {4:14, 3:13}).

Resulting pool, verified by `collect_seg_samples()`:

- **train 2,244** = FGADR 1,658 + DDR train/valid 532 + IDRiD train 54
- **test 436** = DDR test 225 + FGADR stratified holdout 184 + IDRiD test 27

This is **5.1× the 437-image pool the August pilot used**, and the held-out surface is deliberately heterogeneous (three sources) so that the segmenter's reported Dice is not a single-domain number. DDR-test, IDRiD-test and the FGADR holdout are never trained on. A fixed 4-fold validation split from the training pool (seed 42) drives early stopping; final numbers are on the 436-image test pool only.

### 3.3 Class Balancing — Three Arms

The four sources exhibit very different class distributions. On the APTOS fold the full training pool is `{0: 65363, 1: 6395, 2: 16179, 3: 2158, 4: 2576}` — a 30.3× majority-to-rarest ratio. The balanced pool is `{0: 5899, 1: 5829, 2: 5900, 3: 2158, 4: 2391}` — 2.74×.

The August pilot compared *balanced* (downsample to ≤ 3× rarest, physically deleting images) against *unbalanced* (keep everything, sqrt-frequency sampler) and attributed the resulting **+2.70 QWK points** to "class balancing". Those two arms differ in **three** things at once — the class ratio, the number of images, and the number of gradient steps per epoch. That is a confound, not a finding. This run therefore uses three arms:

| Arm | Manifest | Sampler (phase 2) | Realised class ratio | APTOS-fold images/epoch |
|---|---|---|---|---:|
| **A** | balanced (delete-to-3×) | `1/√n_c` (config default) | ≤ 3× rarest | 22,177 |
| **B** | full (nothing deleted) | `1/√n_c` (config default) | ≈ 30× | 92,671 |
| **C** | full (nothing deleted) | `capped`, `cap_ratio = 3.0` | ≤ 3× rarest | 92,671 |

Arm C uses `WeightedRandomSampler` with class weight $w_k = \min(c_k, \lfloor 3\,m\rfloor)/c_k$ where $m$ is the rarest non-empty class count, so the *drawn* class ratio equals arm A's post-deletion ratio while every image remains in the dataset (`num_samples = len(train_ds)` keeps the epoch length identical to arm B).

- **B vs C** isolates the class ratio at constant data volume and constant epoch length. This is the clean comparison.
- **A vs C** asks whether *deleting* surplus majority images helps beyond merely re-weighting toward the same ratio — but the two arms also differ in epoch length (22,177 vs 92,671 samples per epoch at the same 20 epochs), so A-vs-C is reported with that caveat attached and never as a pure ratio effect.
- Phase 1 runs with the configuration's default (no `sampler` override) in every arm, so the frozen-backbone phase is identical across arms.

### 3.4 Grading-Scheme Reconciliation

Where the native grading scheme differs from the 5-class target, coarser schemes are mapped to the 5-class scale using the dataset's published correspondence table, and samples carrying an "ungradable" label are **excluded** rather than relabelled. After reconciliation every image carries a label in $\{0,1,2,3,4\}$.

### 3.5 Split Provenance

For each LODO fold the configuration under `configs/lodo_{balanced,unbalanced}/<source>.yaml` pins `manifest_train`, `manifest_val`, `manifest_test`. All eight configurations were verified to exist and to be non-empty before the run began. Validation is a stratified 10% of the training pool drawn from the training sources only.

## 4. Model Architecture and Training

### 4.1 Backbone

Five backbones, spanning the three families the study wants to separate:

| Family | Backbone | timm id |
|---|---|---|
| CNN | ConvNeXt-Tiny | `convnext_tiny` |
| CNN | ConvNeXt-Small | `convnext_small` |
| ViT | DeiT-3 Small (384) | `deit3_small_patch16_384` |
| ViT | SwinV2-Base (192→384) | `swinv2_base_window12to24_192to384` |
| Hybrid | MaxViT-Tiny (384) | `maxvit_tiny_tf_384` |

All are initialized from publicly published ImageNet-pretrained weights. A convolutional block attention module (CBAM, `cbam_num_stages: 2`) recalibrates channel-wise and spatial responses after the backbone. The backbone family is deliberately wide so that neither Question 1 nor Question 2 can be answered as an artifact of a single architecture.

The first three were executed in the August pilot; **ConvNeXt-Small and SwinV2-Base have never run in this project before this run** — both were smoke-tested first (`saved/logs/_smoke_backbones.tsv`; SwinV2-Base initially OOMed at `phase1 batch_size 64`, and a follow-up train-step probe put its ceiling at `batch_size 4` — see §4.5).

### 4.2 Input Channels

The model accepts $C \in \{3, 4, 7\}$ channels:

- **3-channel (baseline):** native RGB.
- **4-channel (`four_ch_union`):** RGB + one fused any-lesion channel, from the segmenter's UNION head.
- **7-channel (`seven_ch_lesions`):** RGB + four *separate* per-lesion channels — MA, HE, EX, SE.

The three variants differ **only** in `model.in_chans` and `phases.*.seg_dir`; everything else (schedule, loss, sampler, seed, manifests) is inherited unchanged. That is what makes the 4ch↔7ch↔3ch comparison attributable to the channels alone.

Channels are pre-computed offline and concatenated at the dataset level *after* the RGB channels are ImageNet-normalized and *before* augmentation; the auxiliary channels are not ImageNet-normalized (they are already in $[0,1]$).

**Coverage requirement (hard gate).** Every one of the five pools must supply a file for **all 106,630** preprocessed images, or the 4-channel/7-channel folds would be silently trained against zeros: `DRDataset` falls back to an all-zero channel whenever a mask file is missing (`src/data/datasets.py:125-141`). A gate verifies, per pool, the exact file count, a 50-image spot-check resolved **through `DRDataset`'s own lookup rules**, the 384×384/uint8 format, and a minimum pixel-density so that an empty pool cannot pass. The gate passed for all five pools in this run (§6).

### 4.3 Ordinal Regression Head

The head treats the $K$-class ordinal problem as $K-1$ binary cumulative-threshold predictions. The formulation used here is the **CORN** decomposition (Cao, Mirjalili & Raschka, 2020): $K-1$ **independent binary sub-problems**, one per ordinal threshold $t \in \{1,\dots,K-1\}$, each predicting $P(\text{grade} \ge t)$. The independence of the sub-problems is the structural property the per-threshold calibration analysis (§5.3) leverages. A dropout layer (`0.4`) precedes the head; `head_hidden_dim: 512`, `num_thresholds: 4`.

CORAL was rejected deliberately: CORN's independent-binary decomposition admits per-threshold calibration analysis that CORAL's rank-consistent joint decoder does not.

### 4.4 Loss Function

`loss_type: corn`, with inverse-class-frequency weighting enabled (`use_class_weighting: true`). Cross-entropy is retained as a baseline comparator.

### 4.5 Two-Phase Training Schedule

**Phase 1 — frozen backbone.** Backbone frozen; head, CBAM and the input-channel adapter train. 5 epochs, head LR $10^{-3}$, cosine schedule, 1 epoch warmup, `batch_size 64`.

**Phase 2 — full fine-tuning.** Backbone unfrozen; **20 epochs**, head LR $1.22\times10^{-4}$, backbone LR $1.22\times10^{-5}$, cosine schedule, `min_epochs: 8`, `overfitting_patience: 5`, `weight_decay: 0.01`, 2 epochs warmup, `batch_size 24`.

Batch size, learning rate and augmentation strength are backbone-dependent where
memory demands it. All five configurations were normalized to the 5 / 20 epoch
schedule before the run so that no backbone is silently given a longer horizon.

| backbone | phase 1 `batch_size` | phase 2 `batch_size` | phase 2 head LR | phase 2 backbone LR |
|---|---:|---:|---:|---:|
| ConvNeXt-Tiny | 64 | 24 | $1.22\times10^{-4}$ | $1.22\times10^{-5}$ |
| ConvNeXt-Small | 64 | 24 | $1.22\times10^{-4}$ | $1.22\times10^{-5}$ |
| DeiT3-Small | 64 | 16 | $5\times10^{-5}$ | $5\times10^{-6}$ |
| MaxViT-Tiny | 32 | 8 | $1.22\times10^{-4}$ | $1.22\times10^{-5}$ |
| SwinV2-Base | 4 | 4 | $5\times10^{-5}$ | $5\times10^{-6}$ |

The two extreme values are measurement-driven and recorded as such: SwinV2-Base
at 384$^2$ peaks at 9.9 GiB for a full train step at `batch_size 4` and OOMs at
6 and above on the 15.47 GiB card, so `run_matrix`'s two automatic halvings from
the original 32 would still land on an OOM batch size; MaxViT-Tiny's phase-2
`batch_size 8` and DeiT3-Small's 16 are the same kind of adaptation, at less
extreme ratios. Measured peaks are tabulated in `docs/todo.md` §10.1.

**These batch sizes are not equal across backbones.** They are a pre-registered
deviation forced by a single 16 GB device, not a tuning choice, and they mean
(a) per-step optimization noise differs between backbones, and (b) wall-clock
cost per fold differs by more than 10$\times$ (SwinV2-Base is the reason §7
lists it as the first drop target). Every *headline* comparison in §4/§3.3 —
channel representation, balancing arm, seed — is **within** one backbone, so
none of these differences is confounded with the claim being tested;
cross-backbone comparisons are reported for completeness only.

### 4.6 Regularization

- **EMA** (`ema_decay: 0.999`) maintained for evaluation.
- **MixUp** (`use_mixup: true`), applied at input level and propagated to auxiliary channels, disabled late in training.
- **Augmentation:** geometric + photometric, `aug_strength: light`.
- **Sampling:** `use_sqrt_sampler: true` in phase 2 by default; overridable per arm by `sampler` (§3.3).

### 4.7 Model Selection

The best checkpoint per fold is selected by **validation QWK**, never by validation accuracy or macro-F1.

## 5. Evaluation Metrics

### 5.1 Primary Metric

**Quadratic Weighted Kappa (QWK)** on the held-out domain's full test set (§2.2 table), using the clinically standard integer-grading prediction, with bootstrap confidence intervals.

### 5.2 Secondary Metrics

Accuracy; macro precision/recall/F1; per-class F1 (one row per clinical grade); macro one-vs-rest AUC-ROC; confusion matrix.

### 5.3 Per-Threshold Calibration (Core Diagnostic)

The CORN head produces 4 independent probabilities, one per ordinal threshold $t \in \{1,2,3,4\}$, each predicting the binary event "true grade $\ge t$". Procedure:

- Per-threshold **ECE** on the held-out test set, 10 equal-width bins.
- **Per-threshold temperature scaling** fit on the validation set, then re-measured on the test set.
- A single **global temperature** across all four thresholds, for comparison.
- Per-threshold class distribution of the held-out source, reported alongside, so that ECE divergence can be read against imbalance.

The aggregate ECE on the categorical prediction is reported only as a summary. The per-threshold ECE is the unit of analysis. *Per-threshold calibration* and *ordinal threshold tuning* are kept distinct: the latter places decision boundaries to maximise QWK on the expected-grade score and says nothing about whether the probabilities are trustworthy.

### 5.4 Ordinal Threshold Tuning (Decision Boundary, Not Calibration)

A single additive bias $b$ is applied to all $K-1$ CORN threshold logits and the
result is decoded by the same `corn_predict_probas` the evaluation pipeline
uses:

$$
\ell'_k = \ell_k + b,\qquad
\hat{y} = \arg\max_c \; \mathrm{CORN}\!\left(\boldsymbol{\ell}'\right)_c
$$

Only the decision rule changes — no logits, no weights, no temperature, no
calibration. That is the point of separating §5.3 from §7: a gain here is a
*placement* result, and says nothing about whether the probabilities are
trustworthy.

- **Search:** $b \in \{-2.00, -1.99, \dots, +2.00\}$ (401 points), maximising
  QWK. The grid was widened twice from August's $\pm 0.4$ after the first two
  passes put aptos exactly on the boundary at both $\pm 0.40$ and $\pm 1.00$ —
  a truncated search reports a lower bound. A boundary hit is recorded as
  `bias_at_boundary` and flagged in `docs/results.md` §7.
- **Honest reporting:** the held-out test set is split 50/50, stratified on the
  ground-truth label, `numpy.random.default_rng(0)`. $b$ is chosen on the *fit*
  half and the headline QWK is measured on the untouched *evaluation* half
  (`qwk_tuned_ev` vs `qwk_baseline_ev` in
  `saved/logs/threshold_tuning_new.json`). The full-set optimum is also
  recorded, explicitly labelled `qwk_in_sample`, and is never the number quoted.
- **Cost:** purely post-hoc, per (variant, fold); nothing is retrained.

### 5.5 Statistical Significance

- Per-fold QWK differences: paired bootstrap on the held-out test set (1,000 resamples).
- Across-fold QWK differences: mean ± SD over the four folds, one-sample $t$-test of per-fold deltas against zero.
- Per-fold per-threshold ECE differences: paired bootstrap per threshold.
- A single pre-registered significance threshold, applied uniformly, not adjusted post-hoc.

## 6. Lesion-Segmentation Auxiliary Model

### 6.1 Architecture and Training

- **Architecture:** U-Net with an **EfficientNet-B4 encoder** (`UNetVessel`, `build_unet_vessel`), ImageNet-pretrained encoder, sigmoid output. B4 over B0 for receptive field and capacity; the ~4× parameter cost is acceptable because segmentation runs **once, offline**, over 106,630 images.
- **Heads:** `out_channels = 5` → `[MA, HE, EX, SE, UNION]`. Per-head BCE+Dice with a per-head `pos_weight` derived from training prevalence. Output shape `(N, 5, 384, 384)`.
- **Union-only control:** an identical U-Net with `out_channels = 1` trained on **the same 2,244 images with the same seed, schedule and early-stopping rule**. This control exists so that "4 separate masks vs 1 fused mask" cannot be confounded by training-set size or by the multi-head parameter budget.
- **Schedule:** 30 epochs, `batch_size 16`, AdamW, LR $10^{-4}$, early stop on validation Dice with patience 8. (`batch_size 32` OOMs on the 16 GB card; the runbook halves the batch on OOM and gives up below 4.)
- **Seed:** 42 throughout.

Wall time, measured: multi-head 1,204 s; union-only 1,110 s; mask generation over all 106,630 images, 1,067 s.

### 6.2 Held-Out Segmentation Results

Evaluated on the **436-image test pool** (DDR-test 225 + FGADR holdout 184 + IDRiD-test 27), which was never trained on:

| Model | mean Dice | UNION | MA | HE | EX | SE |
|---|---:|---:|---:|---:|---:|---:|
| 5-head multi-task U-Net | 0.1291 | 0.2438 | 0.0288 | 0.1582 | 0.1564 | 0.0582 |
| **Union-only control** | **0.2947** | 0.2947 | – | – | – | – |

UNION Dice by source:

| Model | FGADR holdout (184) | DDR-test (225) | IDRiD-test (27) |
|---|---:|---:|---:|
| 5-head multi | 0.2725 | 0.2146 | 0.2929 |
| Union-only control | 0.3152 | **0.2702** | **0.3607** |

Two observations, both reported because they bound what the grading experiment can claim:

1. The union-only control beats the multi-head model's UNION slice on every source. Splitting a fixed parameter budget across five heads costs segmentation quality on the fused task — exactly the trade-off the control was built to expose.
2. The per-lesion heads (especially MA and SE) are weak. MA Dice 0.0288 and SE Dice 0.0582 are close to unusable as *hard* masks. This is the evidence behind the representation decision in §6.4.

These numbers are **not** directly comparable to the August pilot's 0.272 (DDR) / 0.470 (IDRiD): different training pool, different schedule, and in August's case a model that trained on IDRiD itself.

### 6.3 Mask Pools

One forward pass per image writes five uint8 PNG pools, **flat** (not per-source) under `data/processed/segmentation_pooled_{ma,he,ex,se,union}/`:

```
ma     106,630 files   mean 0.1013
he     106,630 files   mean 0.1535
ex     106,630 files   mean 0.0792
se     106,630 files   mean 0.0978
union  106,630 files   mean 0.1255
```

**Flat is a hard requirement, not a layout preference.** `DRDataset` resolves a mask only as `<seg_dir>/<basename>` or `<seg_dir>/<stem>.png`; writing into `<source>/` subdirectories would make every lookup miss and the zero-fallback would then feed all-zero channels to the 4ch and 7ch models *silently*. The coverage gate therefore resolves masks through `DRDataset`'s own rules rather than assuming a layout.

### 6.4 Representation: Soft, Not 0.5-Binarised

The pools are `uint8(prob × 255)` — graded maps, not binary masks. This was decided **before any grading job ran**, on measured evidence (`saved/logs/_runbook/probe_heads.json`, 64 held-out seg-test images):

| Head | GT pixel fraction | Predicted fraction @0.5 | ratio | Dice @0.5 |
|---|---:|---:|---:|---:|
| MA | 0.00037 | 0.0237 | 63× | 0.018 |
| HE | 0.00342 | 0.0197 | 5.8× | 0.188 |
| EX | 0.00435 | 0.0224 | 5.2× | 0.296 |
| SE | 0.000038 | 0.0096 | 251× | 0.005 |
| UNION | 0.00809 | 0.0344 | 4.2× | 0.306 |

The segmenter **over**-predicts lesion area, so a 0.5-threshold mask would be dense but largely unselected for MA and SE. The graded map keeps whatever ranking the logits do carry, needs no threshold hyper-parameter, and matches the representation the August pilot used for its best four-channel variant. `DRDataset` decodes uint8 as `mask/255`, i.e. it is already a soft channel. Quantisation is 8-bit here versus 16-bit in August's pools (≤ 1/255 per pixel) because ~98 GB of free disk cannot hold five uint16 pools; binarising later is a cheap post-hoc pass over already-written files.

### 6.5 One Segmentation Model, All Four Folds

The segmenter is trained **once** and reused across all four DR-grading source domains (EyePACS, APTOS, Messidor-2, DDR). It is never retrained per fold, so the auxiliary channels are identical across folds and the 4ch/7ch delta cannot be an artifact of fold-specific segmentation.

## 7. Experimental Design

### 7.1 Blocks

| Block | Question | Cells |
|---|---|---|
| **A** | Does *per-lesion separation* help? (the supervisor's ask) | {3ch, 4ch-union, 7ch} × 5 backbones × 4 folds, balanced arm |
| **B** | Which class-balancing arm is right? | arms A/B/C × `convnext_tiny` (and `deit3_small` if time allows) × 4 folds, 3ch |
| **C** | Is the result seed-dependent? | seeds {42, 43, 44} × 4 folds, 3ch balanced + 7ch |

The matrix is 92 jobs in total (`scripts/matrix_jobs.py`), executed in strict priority order so that a budget overrun drops drop-targets rather than headline results: A/3ch evaluations → A/4ch+7ch ConvNeXt-Tiny → DeiT-3 → Block B → DeiT-3 arms → ConvNeXt-Small → SwinV2-Base → MaxViT → Block C seeds.

### 7.2 LODO Folds

Four folds, one per held-out source. Every cell of every block is one training run, evaluated on the fixed test surface of §2.2.

### 7.3 Backbone Comparison

The 3-channel baseline is run on all five backbones to characterize the architectural effect on cross-domain generalization independently of the auxiliary-channel question.

### 7.4 Class-Balancing Ablation

Three arms as specified in §3.3, judged on **per-class F1 / recall first, QWK second** — the minority classes are the clinically interesting ones and a balancing scheme that lifts QWK by collapsing Mild is not an improvement.

### 7.5 Reproducibility

- **Seed 42** is pre-registered for every job. Seeds 43 and 44 are the sensitivity set (Block C) and are isolated by a distinct `run_name` suffix so they can never resolve to the seed-42 checkpoint.
- Checkpoint paths are derived per (variant, backbone, fold, seed); the run verifies **all 92 jobs have distinct checkpoint paths** before starting.
- `saved/logs/eval_results.jsonl` and `saved/logs/matrix_results.jsonl` are append-only; no record is ever rewritten.
- The whole run is driven by `scripts/runbook.sh` with per-step completion markers under `saved/logs/_runbook/done/`, so a crash, Ctrl-C or power outage resumes from the first unfinished step. `scripts/watchdog.sh` relaunches it if it dies. Every step skips work already on disk (segmentation checkpoints, mask pools, training checkpoints, evaluation records), so resumption is idempotent.
- Failures are non-fatal by design: soft steps log to `saved/logs/_runbook/<step>.log`, per-job failures append to `matrix_failures.jsonl` (cap 10), and the runbook always reaches the analysis stage.

### 7.6 What Is *Not* Claimed

No new generalization method is proposed. No claim is made beyond the four grading sources. No claim is made about clinical deployment.

## 8. Related Work Positioning

- **GDRNet / GDRBench (Che et al., 2023) and DRGen (Atwany & Yaqub, 2022):** establish that LODO-style cross-domain evaluation is a populated line of work on this dataset pool. This work uses LODO as a strict evaluation protocol but does not propose a method to close the gap. GDRBench's own eight-dataset pool includes FGADR, which is used here only as an annotation source.
- **DECO (Xia et al., 2024):** representation-disentanglement approach to the cross-domain gap, benchmarked on GDRBench. Same positioning as DRGen and GDRNet.
- **El Bellaj et al. (2026):** closest prior work on the calibration question. Evidential ordinal regression head, single pooled train/val/test split, one aggregate uncertainty number. This work differs in (a) strict LODO, (b) CORN's independent-binary decomposition rather than a joint Dirichlet, (c) calibration reported per threshold.
- **ORDER-DR (Sheng et al., 2026):** reports a single scalar ECE on a binarized referable-DR endpoint rising 0.049 → 0.160 from in-distribution to external validation. Their "ordinal thresholds" are decision-boundary placements, not per-threshold probability calibration. Cited as motivation.
- **Poyrazer, Yağcı & Erten (2026):** demonstrates that global temperature scaling fails under DR cross-dataset shift and independently reproduces the Mild-grade collapse. Convergent prior evidence, not a methodological competitor.
- **PRISM-DR (2026)** uses a CORAL ordinal head; the CORN-vs-CORAL decision is documented in §4.3.

## 9. Threats to Validity

- **Segmentation quality bounds the 4ch/7ch claim.** Per-lesion Dice on held-out data is 0.029–0.158 (§6.2). If the 7-channel variant does not beat 3 channels, the result is a statement about *these* weak per-lesion channels, not about lesion-specific evidence in general. The union-only control and the soft representation are the two mitigations available within budget.
- **A-vs-C is not a clean ratio comparison** — the two arms differ in epoch length as well as data volume (§3.3). B-vs-C is the clean one.
- **Source coverage:** four grading sources only; the four-source pool is a strict subset of GDRBench's eight.
- **Image resolution:** everything is resampled to 384×384; resolution-induced information loss is not separately characterized.
- **Grading-scheme reconciliation:** the published correspondence is assumed.
- **Seeds:** 42 is primary; only two additional seeds are affordable.
- **Soft vs binary representation:** pre-registered on measured evidence (§6.4) but not itself ablated under budget.
- **Calibration reporting** is computed for all variants but is diagnostic; the primary axis is QWK.
- **Phase-1 versus phase-2 sampling:** the `sampler` override applies to phase 2 only, so arms A/B/C share an identical frozen-backbone phase and differ only in how phase 2 draws samples.

## 10. Ethics and Data Use

All four grading sources are publicly available for research use under their respective licenses. No patient-identifying information is included in the released data. This work does not constitute a clinical-grade diagnostic system.

**FGADR licence.** The FGADR Seg-set (`data/FGADR-Seg-set_Release/Readme.txt`) is available **for non-commercial research purposes only**; most images originate from UAE hospitals, property of the Inception Institute of Artificial Intelligence, Abu Dhabi; the licensee may not reproduce, duplicate, copy, sell, trade, resell or exploit any portion of the images *or of derived data* for commercial purposes, and may not further copy, publish or distribute any portion of the database (internal single-site copies within the same organization are permitted). Any paper or public text using FGADR **must cite**:

> Yi Zhou, Boyang Wang, Lei Huang, Shanshan Cui, Ling Shao.
> *A Benchmark for Studying Diabetic Retinopathy: Segmentation, Grading, and Transferability.*
> arXiv:2008.09772.

Accordingly, FGADR images and the FGADR-derived `segmentation_pooled_*` pools are **not** uploaded to any public host. Whether grading checkpoints trained on those channels count as "derived data" under clause 3 is an open question recorded in `docs/todo.md` §9; the conservative default is to keep them off public hosts as well.
