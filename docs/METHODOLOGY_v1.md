# Methodology — Leave-One-Dataset-Out Diabetic Retinopathy Grading and Conditional Ordinal Calibration

*This document specifies the complete experimental methodology of the GradeEye pipeline and is structured for direct reuse as a thesis methods chapter. Every dataset count and code behaviour stated below is verified from disk and unit-tested unless explicitly marked **UNVERIFIED**.*

---

## 1. Pipeline Overview

The pipeline is organized into ten numbered scripts (`scripts/00_preprocess.py` through `scripts/09_report.py`) driven by declarative YAML configurations (`configs/data.yaml`, `configs/train.yaml`, `configs/segmentation.yaml`, and `configs/archs/<arch>.yaml`) with command-line `--set key=value` overrides:

1. **Neutral Preprocessing & Pre-Decoded Cache (`00_preprocess.py`):** Crops the circular retinal field of view, pads to a square aspect ratio, resizes once to $384 \times 384$, computes 256-bit DCT perceptual hashes (`phash256`), and writes contiguous `uint8` memory-mapped arrays (`<dataset>_rgb.npy`) so training never decodes compressed image files on the fly.
2. **Grouped Stratified Splitting & LODO Fold Construction (`00_preprocess.py`):** Pools each grading dataset, groups images by patient identifier and within-dataset perceptual duplicates, splits each dataset **once** into $80\% / 10\% / 10\%$ (`train` / `val` / `test`) with fixed `split_seed = 1234`, removes cross-dataset duplicates according to `cross_dup_policy`, and constructs four Leave-One-Dataset-Out (LODO) folds (`eyepacs`, `aptos`, `messidor2`, `ddr`).
3. **Class-Balanced Pool Generation (`01_make_balanced.py`):** Computes deterministic per-sample sampling weights (or downsampled manifests) from each fold's training pool only, leaving `val`, `id_test`, and `ood_test` untouched.
4. **Multi-Task Lesion Segmentation & Soft-Mask Pools (`02_train_segmentation.py`):** Trains a single 5-head U-Net (`MA`, `HE`, `EX`, `SE`, `UNION`) on `FGADR` and `IDRiD` segmentation masks only (never `DDR`) and writes `uint8` soft-probability mask caches (`round(sigmoid(z) * 255)`) for all grading datasets.
5. **Two-Phase Step-Based CORN Grading (`03`..`06`):** Trains 3-channel RGB on **both** pools — `unbalanced` (`03_train_unbalanced.py`) and `balanced` (`04_train_balanced.py`), the paired pool-comparison arm — then 4-channel RGB + union lesion mask (`05_train_4ch.py`) and 7-channel RGB + four lesion masks (`06_train_7ch.py`) on the pool $W$ selected by the pre-registered val-only rule (§10.1), all using Conditional Ordinal Regression for Neural Networks (CORN), GPU-side raw-pixel augmentation, exponential moving average (EMA) weights, and an atomic `DONE.json` completion-token protocol.
6. **Post-Hoc Evaluation, Calibration & Reporting (`07`..`09`):** Computes in-domain (`id_test`) and out-of-distribution (`ood_test`) grading metrics, generalization gaps, and patient-clustered bootstrap confidence intervals (`07_evaluate.py`); fits conditional CORN temperature and bias calibrators on validation data only (`08_calibration.py`); and compiles completeness-checked CSV/LaTeX tables and figures (`09_report.py`).

---

## 2. Datasets and ICDR Label Mapping

All grading datasets use the 5-class International Clinical Diabetic Retinopathy (ICDR) ordinal severity scale:
- **0:** No DR
- **1:** Mild Non-Proliferative DR (NPDR)
- **2:** Moderate NPDR
- **3:** Severe NPDR
- **4:** Proliferative DR (PDR)

Referable DR is defined clinically as ICDR grade $\ge 2$ (equivalently $y > 1$).

### 2.1 Grading Datasets (LODO Folds)

| Dataset | Raw Files under `data/raw/` | Total Raw Rows | Gradable Rows Kept (0–4) | Excluded / Ungradable Handling | Patient / Exam Grouping Key |
|---|---|---:|---:|---|---|
| **EyePACS** (`eyepacs`) | `trainLabels.csv` (35,126) + `testLabels.csv.csv` (53,576) | 88,702 | **88,702** | All rows carry integer labels $0..4$. | Prefix before `_left` / `_right` (pairs both eyes of each patient). |
| **APTOS 2019** (`aptos`) | `train.csv` (`train_images/*.png`; `test.csv` has no labels) | 3,662 | **3,662** | All rows in `train.csv` carry integer labels $0..4$. | Image ID (one image per row; no patient ID shipped). |
| **Messidor-2** (`messidor2`) | `messidor_data.csv` (`messidor-2/images/`) | 1,748 | **1,744** | 4 rows with `adjudicated_gradable == 0` dropped; label is Krause et al. adjudicated ICDR grade `adjudicated_dr_grade`. | Acquisition date prefix `YYYYMMDD` (`messidor2_group: date`, conservative grouping; `none` selectable). |
| **DDR** (`ddr`) | `DDR-dataset/DR_grading/{train,valid,test}.txt` | 13,673 | **12,522** | **1,151** rows with grade `5` (ungradable) dropped. | First two filename tokens `NNN-NNNN` when `ddr_group_from_filename: true` (**UNVERIFIED** whether tokens denote patient/visit). |

### 2.2 Auxiliary Grading and Lesion Segmentation Datasets

| Dataset | Role | Raw Files | Count | Notes |
|---|---|---|---|---|
| **FGADR** (`fgadr`) | Segmentation training (`02`) & optional extra grading train pool (`extra_grading_sets`) | `FGADR-Seg-set_Release/Seg-set/` (`DR_Seg_Grading_Label.csv` + 4 lesion mask folders) | **1,842** | Pixel-level binary masks for Microaneurysms (`MA`), Haemorrhages (`HE`), Hard Exudates (`EX`), and Soft Exudates (`SE`), plus ICDR grades $0..4$. Subject to non-commercial research licence (Zhou et al., arXiv:2008.09772; never uploaded to public hosts). |
| **IDRiD Segmentation** (`idrid_seg`) | Segmentation training/test (`02`) & pHash duplicate check | `A. Segmentation/` (`1. Original Images/{a. Training Set, b. Testing Set}`) | **81** (54 train, 27 test) | Pixel-level binary masks for `MA`, `HE`, `EX`, `SE`. |
| **IDRiD Grading** (`idrid`) | Optional extra grading train pool (`extra_grading_sets`) & pHash check | `B. Disease Grading/` (`a. Training Set` 413, `b. Testing Set` 103) | **516** | ICDR grades $0..4$. |

---

## 3. Neutral Preprocessing, Pre-Decoded Cache, and Duplicate Policy

### 3.1 Why Neutral Preprocessing?
In the legacy pipeline (`src/data/_01_preprocess.py`), border cropping, square padding, Ben Graham local-average colour subtraction, green-channel CLAHE, and circular FOV masking were all permanently baked into the saved PNG files on disk. Consequently, any ablation over illumination normalization or contrast enhancement required re-decoding and rewriting $>100{,}000$ images.

In the refactored pipeline ([src/data/imaging.py](file:///home/ahmed-farhanur-rashid/my-projects/gradeeye/src/data/imaging.py)):
1. **Border Crop:** A threshold at `crop_thresh_ratio = 0.08` of the maximum grayscale intensity isolates the bounding box of the retinal disc (falling back to the full frame if the bounding box is degenerate).
2. **Aspect-Preserving Square Pad (`square_mode: pad`):** Zero-pads the shorter dimension symmetrically to form a square without geometric distortion (`stretch` remains selectable).
3. **Single Resize:** Resizes to `image_size = 384` using `cv2.INTER_AREA` when downsampling and `cv2.INTER_LINEAR` when upsampling.
4. **Online Photometric Modes (`data.preprocess_mode`):** `none` (default), `ben_graham`, `clahe`, and `ben_graham_clahe` are computed on the fly in [src/data/loader.py](file:///home/ahmed-farhanur-rashid/my-projects/gradeeye/src/data/loader.py) without modifying the on-disk cache.

### 3.2 Pre-Decoded Memory-Mapped Cache
For each dataset $d$ with $N_d$ images, `00_preprocess.py` allocates:
- `data/processed/cache/<d>_rgb.npy`: shape $(N_d, H, W, 3)$, dtype `uint8` ($384 \times 384 \times 3 = 442{,}368\text{ B} \approx 0.422\text{ MiB}$ per image; $\approx 45.2\text{ GiB}$ across all 108,426 grading + extra images).
- `data/processed/cache/<d>_phash.npy`: shape $(N_d, 32)$, dtype `uint8` (256-bit DCT perceptual hash per image).
- `data/processed/cache/<d>_status.npy`: shape $(N_d,)$, dtype `uint8` (`1 = ok`, `2 = failed`), flushed and `fsync`-ed every `chunk = 1024` rows so interrupted runs resume cleanly.

By default (`write_png: false` in [configs/data.yaml](file:///home/ahmed-farhanur-rashid/my-projects/gradeeye/configs/data.yaml)), redundant archival PNGs are not written. Before allocating any cache file, `00_preprocess.py` prints the exact byte requirement per dataset and available disk space, and requires `--yes` to proceed.

### 3.3 Perceptual-Hash Duplicate Detection (`phash256`)
Each resized RGB image is converted to $64 \times 64$ grayscale, transformed via a 2D Discrete Cosine Transform (`cv2.dct`), and the top-left $16 \times 16$ low-frequency AC/DC block is thresholded at its median to form a 256-bit fingerprint. Pairwise Hamming distances $d_H \in [0, 256]$ are computed across all datasets (including `fgadr`, `idrid`, and `idrid_seg`). Pairs with $d_H \le \text{phash.threshold}$ (default `8`; **UNVERIFIED** optimal visual threshold until `dup_sample_pairs.csv` is inspected on the full cache) are classified as:
- **Within-dataset duplicates:** Linked via Union-Find (`UnionFind`) with the patient/exam group key prior to splitting, guaranteeing that near-duplicate images within a dataset never straddle `train`, `val`, and `test`.
- **Cross-dataset duplicates (`cross_dup_policy`):**
  - `flag_only`: Logged in `dup_pairs.csv` without removal.
  - `exclude_train`: Any image in dataset $A \ne F$ that is a cross-dataset duplicate of an image in the held-out dataset $F$ is removed from fold $F$'s `train` manifest.
  - `exclude_all` (default): Removes cross-dataset duplicates of held-out dataset $F$ from fold $F$'s `train`, `val`, and `id_test` manifests, and also removes the evaluation-side member of any cross-dataset duplicate straddling `train` vs `val`/`id_test` between two source datasets in the pool.

---

## 4. Splits and Leave-One-Dataset-Out (LODO) Definition

### 4.1 Per-Dataset One-Time $80/10/10$ Split
Each of the four LODO grading datasets (`eyepacs`, `aptos`, `messidor2`, `ddr`) is pooled across its official splits and partitioned **once** into $80\%$ `train`, $10\%$ `val`, and $10\%$ `test` using `split_seed = 1234` (kept strictly separate from training seeds `42, 43, 44`).

The partitioning algorithm ([`grouped_stratified_split`](file:///home/ahmed-farhanur-rashid/my-projects/gradeeye/src/data/splits.py#L43-L79)) sorts connected patient/duplicate groups by descending size (breaking ties deterministically with a dataset-specific RNG seeded from `(split_seed, dataset_name)`) and assigns each group greedily to the split with the largest deficit in the group's rarest label class. This guarantees:
1. Every image belongs to exactly one split (`train`, `val`, or `test`).
2. Zero patient or within-dataset duplicate overlap across splits.
3. Class proportions in every split match the whole-dataset distribution within tight stratification tolerance.

### 4.2 LODO Fold Construction
For each held-out dataset $F \in \{\text{eyepacs}, \text{aptos}, \text{messidor2}, \text{ddr}\}$, let $\mathcal{P}_F = \{\text{eyepacs}, \text{aptos}, \text{messidor2}, \text{ddr}\} \setminus \{F\}$ denote the three source datasets:
- **`train`:** Union of the $80\%$ `train` splits of $d \in \mathcal{P}_F$ (minus cross-dataset duplicate exclusions).
- **`val`:** Union of the $10\%$ `val` splits of $d \in \mathcal{P}_F$ (minus exclusions), stratified-subsampled to at most `val_max_images = 4000` with a deterministic fold seed so validation overhead remains bounded when EyePACS is in $\mathcal{P}_F$.
- **`id_test` (In-Domain Test):** Union of the $10\%$ `test` splits of $d \in \mathcal{P}_F$ (minus exclusions). Measures in-distribution generalization on the training domains.
- **`ood_test` (Out-of-Distribution Test):** **$100\%$ of held-out dataset $F$** (all gradable images of $F$ pooled, never re-split). Measures cross-dataset domain generalization.

At no point during training, hyperparameter selection, early stopping, or post-hoc calibration is `ood_test` (or `id_test`) ever used for model or threshold selection.

---

## 5. Training Pools, Imbalance Handling, and Configurable Flags

The matrix runs the 3ch pool comparison on **both** pools — `unbalanced` (natural proportions) and `balanced` (class-balanced resampling) — as a paired 48 + 48-run arm; the winner pool $W$ (selected by the val-only rule of §10.1 after `03` and `04` complete) is then used for the 4ch (`05`) and 7ch (`06`) arms. **Class weights are OFF by default (`imbalance_fix: none`) for both pools**, so the pool comparison isolates natural-proportion sampling vs. class-balanced sampling under the exact same plain CORN loss; per-threshold class weights (`class_weights`) and `sqrt_sampler` remain optional flags that are not part of the comparison matrix:

| Pool Name | Script | Training Images Used | Sampling Distribution | CORN Loss Weighting (`imbalance_fix`) | Optional Flags (OFF by default) |
|---|---|---|---|---|---|
| **`unbalanced`** | `03_train_unbalanced.py` | $100\%$ of fold `train` pool | Natural dataset & class proportions (uniform permutation per epoch) | **Plain CORN (`none`) by default** | `imbalance_fix: class_weights` (default method `inverse_sqrt`) or `sqrt_sampler` ($p_i \propto 1/\sqrt{n_{y_i}}$) |
| **`balanced`** | `04_train_balanced.py` | $100\%$ of fold `train` pool (`method: sampler`, default) | Class-balanced with replacement (`max_ratio: 1.0` draws all 5 classes equally; `num_samples = len(train)`) | **Plain CORN (`none`)** (combining `balanced` with `imbalance_fix != none` raises `ValueError`) | `balanced.max_ratio: 3.0` (caps oversampling ratio at $3\times$ rarest class); `balanced.method: downsample` |

### 5.1 Why `inverse_sqrt` Is the Default When `class_weights` Is Enabled
For CORN threshold $k \in \{0, 1, 2, 3\}$, let $n_{\text{neg}, k} = |\{i \in \text{train} : y_i = k\}|$ and $n_{\text{pos}, k} = |\{i \in \text{train} : y_i > k\}|$ denote the negative and positive counts within the eligible training subset $\{i : y_i \ge k\}$.
- Under Cui et al.'s effective number of samples $E_n = (1 - \beta^n)/(1 - \beta)$ with $\beta = 0.999$, the effective horizon is $1/(1 - \beta) = 1{,}000$ samples. Because LODO training pools contain $69{,}000+$ images when EyePACS is in the pool, $\beta^n \approx 0$ for both $n_{\text{neg}, k}$ and $n_{\text{pos}, k}$, causing `effective_number` weights to saturate near $[1.0, 1.0]$ (nearly a no-op).
- Under `inverse_sqrt` (the default when `imbalance_fix: class_weights` is selected):
  $$\tilde{w}_{\text{neg}, k} = \frac{1}{\sqrt{n_{\text{neg}, k}}}, \quad \tilde{w}_{\text{pos}, k} = \frac{1}{\sqrt{n_{\text{pos}, k}}}, \quad w_{\cdot, k} = \frac{2 \tilde{w}_{\cdot, k}}{\tilde{w}_{\text{neg}, k} + \tilde{w}_{\text{pos}, k}}$$
  Both the $(4, 2)$ table $[w_{\text{neg}, k}, w_{\text{pos}, k}]$ and the positive-to-negative ratios $r_k = w_{\text{pos}, k} / w_{\text{neg}, k}$ are recorded in the run's `meta.json` and used in `08_calibration.py` for analytic prior shift correction.

### 5.2 Validation Selection Metric (`schedule.select_metric`)
When EyePACS ($88{,}702$ images) is one of the three training-pool datasets alongside smaller cohorts such as APTOS ($3{,}662$) and Messidor-2 ($1{,}744$), ~85% of the pooled validation set comes from EyePACS. Two validation selection criteria are therefore supported in [configs/train.yaml](file:///home/ahmed-farhanur-rashid/my-projects/gradeeye/configs/train.yaml):
- `select_metric: qwk` (default): overall validation QWK across the validation split.
- `select_metric: qwk_per_source_mean`: unweighted mean of validation QWK computed separately on each of the three source datasets in `val`, preventing the largest source dataset from dominating checkpoint selection.
Both metrics (`val_qwk` and `val_qwk_per_source_mean`) are logged at every validation step in `train_log.csv`.

---

## 6. Multi-Task Lesion Segmentation and Stem Adaptation (`02`, `05`, `06`)

### 6.1 5-Head U-Net Training (`02_train_segmentation.py`)
A single U-Net with an ImageNet-pretrained `efficientnet_b4` encoder ([`UNetVessel`](file:///home/ahmed-farhanur-rashid/my-projects/gradeeye/src/models/segmentation.py)) and 5 output channels (`MA`, `HE`, `EX`, `SE`, `UNION`) is trained exclusively on `FGADR` ($80/10/10$ split) and `IDRiD Segmentation` ($54$ train split into $85\%$ train / $15\%$ val; $27$ official test). `DDR` segmentation masks are intentionally excluded because prior audits revealed severe ground-truth sparsity incompatibilities with FGADR.
- **Loss:** $0.5 \cdot \text{BCEWithLogits}(\text{pos\_weight}) + 0.5 \cdot \text{SoftDice}$, averaged over the 5 heads, where per-head `pos_weight` is estimated from training pixel prevalence (capped at $1000$).
- **Resolutions:** Default `seg.train_size = 384` (`seg.infer_size: null` inherits `train_size`) and `pool.mask_cache_size = 384`. Higher-resolution segmentation (`--set seg.train_size=512`) or a smaller cache (`pool.mask_cache_size = 192`, bilinearly upsampled on the GPU) is selectable without code changes. Changing `mask_cache_size` against an existing pool cache is rejected with a shape error — it requires an explicit `02 --stages pools --yes --force-cache` after review (arrays are never silently overwritten).
- **Segmenter Input Enhancement (grading input stays neutral):** `seg.input_enhance: green_clahe` (default) applies green-channel CLAHE (clip 2.0, $8\times8$ tiles) **online to the segmenter's input only**; grading images are never preprocessed (`data.preprocess_mode: none`). The segmenter ablation (§10) compares `green_clahe` vs. `none`.
- **Soft-Mask Pool Representation:** Because a lesion U-Net trained with positive-weighted BCE over-predicts binary area at threshold $0.5$, masks are stored as **un-thresholded soft probabilities** quantized to `uint8`:
  $$M_{i, h}(u, v) = \text{round}\!\left(255 \cdot \sigma(z_{i, h}(u, v))\right) \in \{0, \dots, 255\}$$
  At $384 \times 384$, all 5 pools over all six cached datasets ($108{,}988$ rows: the four grading sources + `fgadr` + `idrid`) require $\approx 74.8\text{ GiB}$ (measured by `02 --dry-run`); `pool.mask_cache_size = 192` would require $\approx 18.7\text{ GiB}$.

### 6.2 Zero-Init Stem Adaptation for 4-Channel and 7-Channel Grading
In [`GradingModel`](file:///home/ahmed-farhanur-rashid/my-projects/gradeeye/src/models/grader.py#L61-L90), the backbone is instantiated with `in_chans = 3` so pretrained RGB weights load verbatim. For `4ch` (`RGB + union`) and `7ch` (`RGB + MA, HE, EX, SE`), the first `Conv2d` layer's weight tensor $W \in \mathbb{R}^{C_{\text{out}} \times 3 \times k_H \times k_W}$ is extended in place to $C_{\text{in}} \in \{4, 7\}$:
- $W_{:, :3} \leftarrow W_{\text{RGB}}$ (exact copy, avoiding `timm`'s repeat-and-rescale stem initialization),
- $W_{:, 3:} \leftarrow 0$ (`extra_chan_init: zero`, default; `small` $\mathcal{N}(0, 10^{-6})$ optional).
With zero initialization, the 4ch/7ch network is functionally identical to the 3ch network at step 0, isolating the causal contribution of the lesion channels while still propagating non-zero gradients into $W_{:, 3:}$ from step 1 onward.

---

## 7. Model Architecture, Hyperparameters, and Step-Based Schedule

### 7.1 Projection Head and Two-Phase Freezing
Every backbone outputs a global-pooled feature vector $h \in \mathbb{R}^{D}$ into a unified projection head:
$$\text{BatchNorm1d}(D) \to \text{Dropout}(p) \to \text{Linear}(D, d_{\text{hid}}) \to \text{Mish}() \to \text{BatchNorm1d}(d_{\text{hid}}) \to \text{Dropout}(p) \to \text{Linear}(d_{\text{hid}}, 4)$$
- **Phase 1 (Linear Probe, 5 epochs per fold via `steps_by_fold`, warmup `30`):** [`model.set_backbone_frozen(True)`](file:///home/ahmed-farhanur-rashid/my-projects/gradeeye/src/models/grader.py#L123-L133) sets `requires_grad = False` on all backbone parameters and forces the backbone submodule into `.eval()` mode even when `model.train()` is active, ensuring pretrained BatchNorm/LayerNorm running statistics and stochastic depth cannot drift while the randomly initialized head warms up at `head_lr_phase1 = 1.0e-3`.
- **Phase 2 (Full Fine-Tuning, 30 epochs per fold via `steps_by_fold`, warmup `200`):** At the Phase $1 \to 2$ boundary, [`ema.reset(model)`](file:///home/ahmed-farhanur-rashid/my-projects/gradeeye/src/training/engine.py#L430) resets the EMA buffer (`ema_decay = 0.999`) so Phase 1 weights do not lag fine-tuning, unfreezes the backbone, and applies cosine decay with per-backbone square-root-scaled learning rates. Early stopping (`patience = 26` validation intervals $\approx$ 5 epochs on the 82k/84k folds, matching the old protocol's `overfitting_patience: 5`; window $26 \times 250 = 6{,}500$ steps) trims the budget when validation QWK stops improving; `min_phase2_steps: 1500` is the floor.

### 7.2 Effective Batch Size and Square-Root Learning-Rate Scaling
All architectures are trained at an identical **effective batch size** $B_{\text{eff}} = 64$ via gradient accumulation (`micro_batch * accum == 64`, where `micro_batch` is measured on the target GPU by `tools/find_batch_size.py`). Phase 2 learning rates are scaled from each architecture's reference batch size $B_{\text{ref}}$ via the square-root rule $\text{LR}(B_{\text{eff}}) = \text{LR}(B_{\text{ref}}) \sqrt{B_{\text{eff}} / B_{\text{ref}}}$:

| Architecture (`arch`) | `timm` Model Identifier | Default Enabled | Head Dim / Dropout | Ref. Batch $B_{\text{ref}}$ | Base Head / Backbone LR @ $B_{\text{ref}}$ | Scale $\sqrt{64 / B_{\text{ref}}}$ | Scaled Head / Backbone LR @ $B_{\text{eff}}=64$ |
|---|---|---|---|---:|---|---:|---|
| `convnext_tiny` | `convnext_tiny` | **Yes** | $512 / 0.4$ | 24 | $1.22\times 10^{-4} \;/\; 1.22\times 10^{-5}$ | $1.633$ | $1.99\times 10^{-4} \;/\; 1.99\times 10^{-5}$ |
| `deit3_small_patch16_384` | `deit3_small_patch16_384.fb_in1k` | **Yes** | $512 / 0.3$ | 16 | $5.00\times 10^{-5} \;/\; 5.00\times 10^{-6}$ | $2.000$ | $1.00\times 10^{-4} \;/\; 1.00\times 10^{-5}$ |
| `convnext_small` | `convnext_small.fb_in22k_ft_in1k` | **Yes** | $512 / 0.4$ | 24 | $1.22\times 10^{-4} \;/\; 1.22\times 10^{-5}$ | $1.633$ | $1.99\times 10^{-4} \;/\; 1.99\times 10^{-5}$ |
| `maxvit_tiny_tf_384` | `maxvit_tiny_tf_384` | **Yes** | $512 / 0.4$ | 8 | $1.22\times 10^{-4} \;/\; 1.22\times 10^{-5}$ | $2.828$ | $3.45\times 10^{-4} \;/\; 3.45\times 10^{-5}$ |

### 7.3 Step-Based Schedule and GPU Augmentation
Because LODO training pool sizes vary by $\sim 6\times$ depending on whether EyePACS ($88{,}702$ images) is held out ($N_{\text{train}} = 14{,}338$) or in the training pool ($N_{\text{train}} = 83{,}910$), schedules are *stated* in epochs (phase 1: 5 epochs head-only; phase 2: 30 epochs full fine-tune) and *executed* in optimizer steps: `schedule.steps_by_fold` converts each budget exactly via $\lceil N_{\text{train}} / 64 \rceil$ steps/epoch (225 / 1,288 / 1,312 / 1,177 for `eyepacs` / `aptos` / `messidor2` / `ddr`), and the engine applies the per-fold override at run time (`sch.update(steps_by_fold[fold])`, [src/training/engine.py:281](file:///home/ahmed-farhanur-rashid/my-projects/gradeeye/src/training/engine.py)). `eval_every: 250`, `patience: 26` validation intervals ($\approx$ 5 epochs of no improvement on the large folds, equal to the legacy `overfitting_patience: 5` epochs), and `min_phase2_steps: 1500` are shared across folds. The scalar `phase1_steps: 300` / `phase2_max_steps: 6000` values remain only as fallbacks and never apply to the four LODO folds. The final `phase2` budget is confirmed on validation curves via validation-only `--pilot` runs before the matrix (§10.2).

In [`GPUAugment`](file:///home/ahmed-farhanur-rashid/my-projects/gradeeye/src/training/augment.py), geometric transforms ($\pm 180^\circ$ rotation, horizontal/vertical flips, $[0.95, 1.05]$ zoom, $\pm 3\%$ translation) are applied via a **single batched `affine_grid` + `grid_sample`** on the concatenated tensor $[\text{RGB} \mid \text{masks}]$, ensuring lesion masks move identically with the retina. Photometric transforms (per-channel gain, brightness, contrast, gamma $[0.85, 1.15]$, saturation, and mild Gaussian blur) act **only on the RGB channels on the raw $[0, 255]$ pixel scale** masked to the non-black retinal disc, leaving lesion masks photometrically untouched prior to ImageNet normalization.

---

## 8. Evaluation and Calibration Metrics (`07`, `08`, `09`)

### 8.1 Conditional vs. Cumulative CORN Probabilities
Given raw CORN logits $z = (z_0, z_1, z_2, z_3) \in \mathbb{R}^4$:
1. **Conditional Probability (`cond` view):**
   $$p_k = \sigma(z_k) = \frac{1}{1 + e^{-z_k}} = \hat{P}(y > k \mid y \ge k), \quad k \in \{0, 1, 2, 3\}$$
   This is the quantity directly trained by the CORN loss on the eligible subset $S_k = \{i : y_i \ge k\}$ against binary target $t_{i, k} = \mathbf{1}[y_i > k]$.
2. **Cumulative Exceedance Probability (`cum` view):**
   $$\hat{P}(y > k) = \prod_{j=0}^{k} \sigma(z_j) = \prod_{j=0}^{k} p_j, \quad k \in \{0, 1, 2, 3\}$$
   Evaluated on all $N$ images against binary target $t_{i, k} = \mathbf{1}[y_i > k]$. By construction, $\hat{P}(y > 0) \ge \hat{P}(y > 1) \ge \hat{P}(y > 2) \ge \hat{P}(y > 3)$.
   - **Ordinal Decoding Rule:** $\hat{y} = \sum_{k=0}^{3} \mathbf{1}[\hat{P}(y > k) > 0.5] \in \{0, 1, 2, 3, 4\}$.
   - **5-Class Distribution:** $\hat{P}(y = 0) = 1 - \hat{P}(y > 0)$, $\hat{P}(y = c) = \hat{P}(y > c - 1) - \hat{P}(y > c)$ for $c \in \{1, 2, 3\}$, and $\hat{P}(y = 4) = \hat{P}(y > 3)$.

### 8.2 Post-Hoc Calibration Methods (`08_calibration.py`)
All parametric calibrators are fitted on the **validation split (`val`) only** by minimizing conditional binary negative log-likelihood on $S_k^{\text{val}} = \{i \in \text{val} : y_i \ge k\}$ (when $S_k^{\text{val}}$ contains at least `min_per_class = 20` positives and negatives; otherwise the identity transform is retained):
1. **`raw`:** $z_k' = z_k$.
2. **`global_temperature`:** Single scalar $T_{\text{global}} \in [0.05, 20]$ shared across all four thresholds, $z_k' = z_k / T_{\text{global}}$.
3. **`temperature`:** Per-threshold temperature $T_k \in [0.05, 20]$, $z_k' = z_k / T_k$.
4. **`bias` (Empirical Prior Correction):** Per-threshold additive logit shift $b_k \in [-10, 10]$, $z_k' = z_k + b_k$. Because `val` has natural class proportions, $b_k$ empirically corrects the effective prior distortion induced by class-balanced sampling (`balanced`) or weighted loss (`unbalanced + class_weights`), and unlike pure temperature scaling on a single binary classifier, shifting $z_k$ changes the cumulative product $\prod_{j \le k} \sigma(z_j')$ and therefore can also improve decoded QWK and macro-F1.
5. **`analytic_prior` (Class-Weighted Runs):** For any run trained with `imbalance_fix: class_weights`, subtracting the exact log weight ratio recorded in `meta.json`,
   $$z_k' = z_k - \log\!\left(\frac{w_{\text{pos}, k}}{w_{\text{neg}, k}}\right),$$
   analytically inverts the training weight shift without fitting any parameter on validation data.

### 8.3 Calibration Metrics and Why Prevalence Is Always Reported Next to ECE
For rare thresholds (especially $y > 3$, where PDR prevalence is $\sim 1\text{–}3\%$ in screening populations), standard equal-width Expected Calibration Error (ECE) places $>95\%$ of samples into the lowest confidence bin near $0$, making ECE appear deceptively small ($\text{ECE} \lesssim 0.01$) even for a constant or poorly calibrated predictor. Therefore, `08_calibration.py` and `09_report.py` report **threshold prevalence** $\bar{t}_k = \frac{1}{|S|} \sum_{i \in S} t_{i, k}$ immediately alongside:
- **Equal-Width ECE (`ece`):** $M = 15$ equal-width bins on $[0, 1]$.
- **Adaptive / Equal-Mass ECE (`adaptive_ece`):** $M = 15$ quantile bins containing $\approx |S|/M$ samples each.
- **Brier Score (`brier`):** $\frac{1}{|S|} \sum_{i \in S} (\hat{p}_i - t_i)^2$.
- **Brier Skill Score vs. Prevalence (`brier_skill_score`):** $\text{BSS} = 1 - \frac{\text{Brier}}{\bar{t}_k (1 - \bar{t}_k)}$, which measures relative improvement over a naive predictor that always outputs the threshold prevalence $\bar{t}_k$.
- **Binary NLL (`nll`)** and **5-Class Class-Wise ECE (`classwise_ece_per_class`, `classwise_ece_mean`)** paired with `class_prevalences`.

---

## 9. Completion-Token (`DONE.json`) and Locking Protocol

Every training run writes into an isolated directory `runs/<stage>/<arch>/<fold>/seed_<seed>/` managed by [`src/training/runfolder.py`](file:///home/ahmed-farhanur-rashid/my-projects/gradeeye/src/training/runfolder.py):
1. **Kernel-Owned Advisory Lock (`RunLock`):** Acquires a non-blocking `fcntl.flock(LOCK_EX | LOCK_NB)` on `<run_dir>/.lock`. If another live process holds the lock, `RunLocked` is raised and the run is skipped. If a process dies or power is lost, the OS kernel automatically releases the lock descriptor, so stale `.lock` files never block recovery.
2. **Partial Folder Quarantine (`runs/_discarded/`):** If `<run_dir>` contains files but lacks a valid `DONE.json`, all contents (except `.lock`) are moved to `runs/_discarded/<timestamp>/<relative_path>/` with a `DISCARD_REASON.txt` note before retraining from scratch. Nothing is ever overwritten in place or deleted.
3. **Natural-End Token (`DONE.json`):** Written atomically (`temp + fsync + os.replace`) **only** when `train_run` returns a natural termination code (`"early_stop"` or `"max_steps"`). `DONE.json` records the exact byte size and SHA-256 hash of every output file (`best.pt`, `metrics.json`, `meta.json`, `config.json`, `train_log.csv`, `{val,id_test,ood_test}_logits.npz`). Any `SIGINT` (Ctrl+C), `SIGTERM`, or exception exits before `write_done`, guaranteeing that interrupted runs are never mistaken for completed runs.
4. **Refusal to Average Partial Rows (`09_report.py`):** The reporting script verifies `DONE.json` hashes on every run and refuses to compute a 4-fold LODO average if any of the four folds (`eyepacs`, `aptos`, `messidor2`, `ddr`) or expected seeds is missing, outputting `INCOMPLETE (k/4 folds)` instead.

---

## 10. Pre-Registered Decision Rules (Written Before Any Run)

To prevent post-hoc selection bias or test-set leakage, the following decision rules are locked prior to executing the training matrix:

1. **Pool Selection for the Channel Arms (`05`, `06`) — pre-stated 2026-11-16, before `04` completed:**
   - The 3ch arm trains on **both** pools as a paired 48 + 48-run comparison — `03` (`unbalanced`, natural proportions) and `04` (`balanced`, class-balanced resampling) — both with plain CORN (`imbalance_fix: none`), no class weights, and no photometric preprocessing (`data.preprocess_mode: none`). This rule was fixed while `04` was still incomplete (5/48 runs); no `id_test` or `ood_test` result of either pool informed it.
   - After all 48 `04` runs complete, the pool $W$ used by `05` (4ch) and `06` (7ch) is chosen by a three-stage **validation-only** rule (never `id_test`, never `ood_test`):
     1. **Mean val QWK:** the pool with the higher mean validation QWK over its 48 runs wins outright if $|\Delta| \ge 0.005$. The threshold is grounded in seed noise measured on the completed `unbalanced` 3ch runs (2026-11-16): the median within-arch×fold seed SD of val QWK is $0.0034$ (mean within-cell seed range $0.0064$), so $0.005 \approx 1.5\times$ the typical seed noise — a sub-threshold gap is attributable to seed choice rather than a pool effect.
     2. **Cell majority (practical tie):** if $|\Delta| < 0.005$, each of the 16 arch×fold cells goes to the pool with the higher 3-seed mean val QWK; the pool winning more than 8 cells takes $W$. This is framed as practical equivalence, not a significance test ($n = 3$ seeds/cell cannot support one; cf. §10.3).
     3. **Default:** an exact 8–8 cell tie resolves to $W =$ `unbalanced` (natural prevalence; the conservative default).
   - Basis for caring about the comparison at all (fixed before any new-protocol run): (i) an independent literature rationale — resampling to handle EyePACS class imbalance has been reported not to help grading metrics (Huang et al.; verify details in the paper before citing), and the calibration literature motivates training under the natural class prior rather than a reweighted one; (ii) a preliminary legacy-protocol pilot pointed the same way (deleting majority-class images to balance cost QWK). The pilot is cited only as *motivation* in a single sentence — its numbers are never mixed with new-protocol results, because it differs in preprocessing (Ben Graham + CLAHE baked into images), splits, schedule, batch sizes, class weighting, seed count, and segmenter. The 3ch arm nevertheless runs **both** pools so the effect is *measured* under the new protocol rather than assumed; the channel arms then follow the measured winner under the rule above.
   - `class_weights` and `sqrt_sampler` remain available as explicitly labelled extras and are never part of the matrix. The channel×pool interaction (whether the 4ch/7ch mask channels help differently under each pool) is out of scope: `05`/`06` run on $W$ only.
   - **Decision (applied 2026-11-18, after `04` completed 48/48):** mean val QWK over the 48 runs per pool — `unbalanced` **0.84814** vs `balanced` **0.81561** ($\Delta_{\text{B-U}} = -0.03252$, $|\Delta| \ge 0.005$) → **stage 1 decides: $W =$ `unbalanced`**. Cell majority, recorded for the record only: 16–0 `unbalanced` (stage 2 not reached). `05` and `06` therefore run with `--pool unbalanced`.
2. **Confirming the Step Schedule via `--pilot`:**
   - Before running the full 4-fold matrix, run `--pilot` (validation-only, `folds: [aptos]`, `patience: 100000`, `id_test`/`ood_test` never opened).
   - If the validation QWK curve peaks near `phase2_max_steps`, increase `phase2_max_steps`; if it plateaus early, set `phase2_max_steps` to $\sim 1.5\times$ the peak step on `val`.
3. **What Counts as a Meaningful Difference Given Seed Noise:**
   - For single-seed (`seeds: [42]`) comparisons, a difference between two configurations/methods on a single fold is considered meaningful only if its 95% patient-clustered bootstrap confidence interval on the paired prediction difference excludes zero, and across the 4-fold LODO average only if the unweighted 4-fold mean QWK differs by $\ge 0.010$ with consistent sign on at least $3/4$ folds.
   - When multi-seed runs (`--seeds 42 43 44`) are executed, a difference between two configurations is considered meaningful only if the difference in 4-fold mean QWK exceeds $2 \times \text{SD}_{\text{seed}}$ (twice the between-seed standard deviation). Single-model seed means/SDs (`seed_summary.csv`) and multi-seed probability ensembles (`seed_ensemble_metrics.csv`) are always reported in separate tables and never mixed.
4. **Segmenter Ablation Before Generating Pools:**
   - A $2 \times 2$ comparison — `seg.input_enhance` $\in$ \{`green_clahe`, `none`\} $\times$ `seg.train_size` $\in$ \{`384`, `512`\}, all other settings at their `configs/segmentation.yaml` defaults — is trained on FGADR + IDRiD only and judged **exclusively on the segmentation validation split**: primary criterion = mean of the five per-head val Dice values ($MA$, $HE$, $EX$, $SE$, `UNION`); a difference $< 0.01$ is a tie, resolved in favour of the cheaper config ($384$, `green_clahe`). Grading `val`/`id_test`/`ood_test` are never consulted.
   - The winning config is then trained once into the canonical folder `runs/segmentation/unet/fgadr_idrid/seed_42`, and only that checkpoint generates the `seg_v1` soft-mask pools. Each ablation run uses an isolated `runs_root` so configs cannot silently SKIP each other.

---

## 11. Limitations and Unverified Claims

### 11.1 Methodological Limitations
1. **Non-Official Pooled Splits for Source Datasets:** Because LODO holds out an entire external dataset $F$ as `ood_test` and pools the remaining three datasets to form `train` / `val` / `id_test`, each dataset's official train/val/test split is replaced by a unified $80/10/10$ grouped-stratified split (`split_seed = 1234`). Consequently, `id_test` numbers are not directly comparable to papers evaluating on a single dataset's official test split.
2. **Source Dataset Size Imbalance:** EyePACS ($88{,}702$ images) is $\sim 7\times$ larger than DDR ($12{,}522$), $\sim 24\times$ larger than APTOS ($3{,}662$), and $\sim 51\times$ larger than Messidor-2 ($1{,}744$). Unless `dataset_balanced_sampling: true` or `select_metric: qwk_per_source_mean` is enabled, pooled training and validation on the three non-EyePACS folds are heavily weighted toward EyePACS camera characteristics and grading conventions.
3. **Prior Shift Across Clinical Cohorts:** Screening cohorts (EyePACS: $\sim 73.5\%$ No DR) and clinical/referral cohorts (APTOS: $\sim 49\%$ No DR; DDR: $\sim 50\%$ No DR) exhibit strong label prior shift. While `bias` calibration corrects shift between the training pool and the pooled validation set (`val`), it cannot observe the held-out `ood_test` prior without target labels.
4. **Segmentation Training Set Size and Cross-Dataset Domain Shift:** The 5-head U-Net is trained only on FGADR + IDRiD lesion annotations (roughly $1.5$k training images after their splits; DDR segmentation is deliberately excluded to prevent LODO leakage), so its masks for a held-out grading domain come from a segmenter that has never seen that domain. Masks are cached at $384 \times 384$ (`uint8`) by default; if a smaller cache (`192`) is selected, tiny microaneurysms (`MA`, often $< 5\text{ px}$ wide at $384 \times 384$) can be blurred by the GPU upsampling.
5. **Training Seeds:** The main matrix runs three seeds (`--seeds 42 43 44` on every `03`/`04`/`05`/`06` command). `configs/train.yaml` keeps `seeds: [42]` as its default only so `--smoke` / `--pilot` / `--profile` stay single-seed; every matrix invocation passes the three seeds explicitly, and §10.3 governs what counts as a meaningful difference once seed variance exists.
6. **DeiT-III Final-LayerNorm Pretraining Gap (timm, `global_pool='avg'`):** The backbone is built via `timm.create_model(..., num_classes=0, global_pool='avg')`. In this configuration the model's `norm` slot is `Identity` and the learnable final LayerNorm lives in `fc_norm`; the pretrained checkpoint exposes its final LayerNorm as `norm.weight` / `norm.bias`, so timm reports `Unexpected keys (norm.bias, norm.weight)` and the **pretrained final-LN affine is not transferred** — `fc_norm` starts at the default (weight $= 1$, bias $= 0$), is frozen during phase 1, and is learned during phase 2. All transformer blocks, patch embedding, position embedding, and CLS token load normally (no other keys are dropped). This applies to every run in this environment; the pre-reset feature-extractor path (`features_only=True`) likewise never applied a pretrained final LayerNorm to deit3 features, so the effect does not confound old-vs-new or arch-vs-arch comparisons. No manual key remap is attempted, because the checkpoint's `norm` is a pre-pooling LayerNorm while `fc_norm` operates post-pooling ($\text{mean}(\text{LN}(x)) \neq \text{LN}(\text{mean}(x))$).

### 11.2 Explicit List of Items Marked `UNVERIFIED` Until Full Execution
- **`phash.threshold: 8` (`configs/data.yaml`):** **UNVERIFIED** on the full 108,426-image cache; inspect `data/processed/reports/dup_sample_pairs.csv` after running `00_preprocess.py` to confirm that Hamming distance $\le 8$ captures true near-duplicates without false-positive retinal matches.
- **`ddr_group_from_filename: true` (`configs/data.yaml`):** **UNVERIFIED** whether the first two hyphen-separated tokens (`NNN-NNNN`) in DDR filenames correspond to a patient/visit identifier; if not, it acts as a conservative over-grouping.
- **Phase-2 Step Budget (`schedule.steps_by_fold` in `configs/train.yaml`):** **CONFIRMED by validation-only `--pilot` runs — 2026-11-07 (`convnext_tiny`, `deit3_small_patch16_384`) and 2026-11-13 (`maxvit_tiny_tf_384`, `convnext_small`); kept at 30 epochs for all four backbones.** Each pilot ran the full `aptos` budget (5 epochs head-only + 30 epochs fine-tune = 45,080 steps, patience disabled, `touched_test_sets: false`): `convnext_tiny` peaked at `val.qwk = 0.8547` on step 29,750, `deit3_small_patch16_384` at `0.8106` on step 32,000 (2026-11-07); `maxvit_tiny_tf_384` at `0.8530` on step 20,000 and `convnext_small` at `0.8480` on step 29,000 (2026-11-13), all four drifting down by the end. The pre-registered trim rule (§10.2, $\sim 1.5 \times$ peak **phase-2** step) yields 34,965 (cn_t), 38,340 (deit3), 33,840 (cn_s), 20,340 (maxvit) — every value $\le 38{,}640$ = the configured 30 epochs, so the schedule is unchanged for every backbone (`patience: 26` additionally trims the post-peak tail during real matrix runs, which do early-stop). Pilot artifacts: `runs/_pilot/unbalanced/<arch>/aptos/seed_42/pilot_summary.json`.
- **Non-Native Input Resolutions (`data.resolution_override`) on ViT/MaxViT Backbones:** **UNVERIFIED** by a full training run.

