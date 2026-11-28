# Per-Threshold Calibration of Ordinal Diabetic Retinopathy Grading Under Dataset Shift

## Research question and contribution

A diabetic retinopathy (DR) grader can assign the correct severity grade and still misstate the probability of disease. For example, among images assigned a 20% probability of referable DR, a calibrated model should find referable DR in approximately one in five. The study examined whether a separate post-hoc adjustment at each ordinal severity boundary improves probability estimates over a single adjustment shared by all boundaries, and how well either approach transfers from the source datasets to a held-out dataset.

The study contributes a paired evaluation of threshold-specific calibration across four grading datasets, four model architectures, and three training seeds. Its distinguishing feature is the evaluation of two related quantities: the conditional probabilities learned by an ordinal grader and the cumulative probabilities used to express the risk of reaching a given severity. An error in an early conditional probability propagates to every higher cumulative risk. Measuring both quantities makes it possible to examine where calibration errors arise and whether correcting individual model outputs improves the resulting risk estimates. A global temperature provides a one-parameter baseline against which to assess the value of threshold-specific flexibility.

## Study design

Color fundus photographs were assigned to five ordered grades: no DR (0), mild (1), moderate (2), severe nonproliferative (3), and proliferative DR (4). The grading cohorts comprised 106,630 labeled images from EyePACS, APTOS, Messidor-2, and DDR. Adjudicated five-point grades were used for Messidor-2. Ungradable records were excluded from Messidor-2 and DDR. The unit of prediction was an image.

### Cohort assembly and event frequencies

EyePACS grades were obtained from both labeled competition partitions (35,126 and 53,576 images). For APTOS, the 3,662 labeled training images were included. Four Messidor-2 records with missing grades and an ungradable flag were excluded. In DDR, the official training, validation, and test lists were combined and 1,151 grade-5 entries, denoting ungradable images, were excluded. Images from the auxiliary lesion-annotation datasets were used for segmenter development and were excluded from every grading training pool.

| Dataset | No DR | Mild | Moderate | Severe | Proliferative | Grade ≥2 |
|---|---:|---:|---:|---:|---:|---:|
| EyePACS | 65,343 | 6,205 | 13,153 | 2,087 | 1,914 | 19.34% |
| APTOS | 1,805 | 370 | 999 | 193 | 295 | 40.61% |
| Messidor-2 | 1,017 | 270 | 347 | 75 | 35 | 26.20% |
| DDR | 6,266 | 630 | 4,477 | 236 | 913 | 44.93% |

These frequencies determine the baseline risk against which a probability forecast is evaluated. In particular, the probability of referable DR at a given level of model confidence can change between cohorts. Holding out a whole dataset allows that transfer to be measured under the cohort's observed mix of disease severities. The design estimates transfer across these four collections; differences in case mix, acquisition, and grading practice cannot be individually attributed from these experiments.

### Partitioning, checkpoint selection, and calibration

Each dataset was held out in turn. Within each of the other three sources, a fixed, approximately grade-stratified 80/10/10 partition supplied training, validation, and in-domain test images. These source partitions were drawn once with seed 1234 and reused across graders. Within-source perceptual-hash matches and available patient or acquisition group keys were kept together when forming partitions. EyePACS supplied bilateral patient identifiers. The remaining sources used available acquisition-date or filename proxies and image-level identifiers. Pooled validation sets were stratified by grade and capped at approximately 4,000 images. The held-out test set comprised every graded image in the fourth dataset.

| Held-out dataset | Pooled training | Pooled validation | In-domain test | Held-out test |
|---|---:|---:|---:|---:|
| EyePACS | 14,338 | 1,793 | 1,797 | 88,702 |
| APTOS | 82,372 | 4,001 | 10,299 | 3,662 |
| Messidor-2 | 83,910 | 4,001 | 10,487 | 1,744 |
| DDR | 75,286 | 4,000 | 9,412 | 12,522 |

For grouping, within-dataset pairs flagged by a 256-bit perceptual hash at Hamming distance ≤8 were joined with the available patient or acquisition keys. The resulting connected groups were allocated as units. Larger groups were assigned first; allocation favored the split that minimized normalized squared deviation from its per-grade targets. EyePACS records were grouped by the shared left/right filename prefix. In Messidor-2 a date prefix was used where available, and in DDR a two-token filename prefix was used where recognized. APTOS supplied image identifiers. These rules define the identifiable grouping unit for each source. Validation subsampling was applied after allocation, in proportion to grade counts; per-grade rounding accounts for the 4,001-image validation sets. A fold's external test set retained the original class proportions shown above.

The original source-specific official splits were pooled before repartitioning. Accordingly, in-domain scores correspond to the study's pooled-source test protocol. Overall validation QWK was calculated across all validation images, giving more influence to the larger contributing sources. The same folds and validation images were used for all arms and seeds, so changes in the calibration method were evaluated with an identical case mix within each comparison.

For each grader, pooled source validation served two sequential purposes: checkpoint selection and fitting the calibration parameters to that checkpoint’s logits. In-domain test performance measured calibration on new images from the source datasets. Held-out test performance measured transfer to a different dataset with the fitted parameters fixed. This design preserves the target dataset’s observed grade distribution and requires no target labels for fitting. Validation calibration scores describe performance on the fitting sample.

## Ordinal graders and training conditions

### Image preparation and augmentation

The retinal field was localized by thresholding grayscale intensity at 20 on the 8-bit scale, applying a 5 × 5 morphological opening and closing, and taking the bounding box of the largest external contour. The original frame was retained when a suitable contour was unavailable. The crop was centered on a black square, resized by area interpolation to 384 × 384 pixels, and cached as unsigned 8-bit RGB. During grading, RGB values were scaled to [0,1] and normalized using ImageNet means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225).

During training, rotation up to ±180°, independent horizontal and vertical flips, zoom from 0.95 to 1.05, and translations up to 3% of image size were sampled. A common affine transform was applied to all input channels with bilinear interpolation. RGB intensities were perturbed through per-channel gain, brightness, contrast, gamma (0.85–1.15), saturation, and Gaussian blur (probability 0.20). Photometric augmentation preceded ImageNet normalization, and black background pixels were masked. For checkpoint evaluation and calibration, the neutral, unaugmented image was used.

### Ordinal output and loss

Four ImageNet-pretrained backbones (ConvNeXt-Tiny, ConvNeXt-Small, DeiT-III-Small, and MaxViT-Tiny) fed a projection head with four output logits. Training used conditional ordinal regression for neural networks (CORN). For boundary index k = 0, 1, 2, 3, the binary target was whether the observed grade Y exceeded k. An image contributed to head k only when Y ≥ k. Within each microbatch, binary cross-entropy was averaged over eligible images for each head, then across heads having eligible observations.

For a microbatch, write (S_k={i:Y_ige k}), (t_{ik}=mathbf{1}(Y_i>k)), and (K_*={k:|S_k|>0}). With (ell(z,t)=log(1+exp z)-tz), the optimized grading loss was

$$
L_{mathrm{grade}}=rac{1}{|K_*|}sum_{kin K_*}
rac{1}{|S_k|}sum_{iin S_k}ell(z_{ik},t_{ik}).
$$

For a grade-2 image, the first two heads received positive targets, the third received a negative target, and the fourth contributed no loss. Averaging first within an eligible head gave equal weight to each active boundary in the microbatch. Eligibility was determined from the reference grade during training. All four logits were generated from the image at inference.

### Sampling policies and input conditions

Four grading conditions were included to examine calibration across models trained under different grade frequencies and input representations. Two RGB conditions used either natural sampling or class-balanced sampling with replacement. The latter retained all training images and gave each grade equal expected draws. Both used the same unweighted CORN loss. The remaining two conditions added a union lesion mask or four lesion-specific masks to RGB. They used natural sampling, which had higher mean source-validation quadratic weighted kappa (QWK) in the RGB comparison (0.84814 versus 0.81561). Crossing the four conditions with four backbones, four held-out datasets, and seeds 42, 43, and 44 yielded 192 graders. Each grader received every calibration treatment.

In the balanced arm, an image of grade c received sampling weight proportional to the reciprocal of the number of training images of grade c. One training-pool length of draws with replacement therefore gave equal expected counts for the five grades, with individual examples potentially drawn more than once. In the natural arm, the training images were permuted. Validation and both test sets retained their observed distributions in every arm. The pool policy for the subsequent channel experiments was chosen by mean validation QWK over 48 runs per RGB arm when the absolute difference reached 0.005. A smaller difference was to be resolved by the majority across 16 backbone–fold cells, with a tie assigned to natural sampling. The observed difference of 0.03252 resolved the choice at the first step. Consequently, the channel comparisons characterize one sampling policy; the effect of changing the pool for mask-assisted graders was outside the design.

### Auxiliary lesion representation

Soft masks for microaneurysms, haemorrhages, hard exudates, soft exudates, and their union were generated with a U-Net using an ImageNet-pretrained EfficientNet-B4 encoder. A two-by-two ablation was conducted on FGADR and IDRiD annotations at seed 42: training at 384 or 512 pixels was crossed with neutral RGB or green-channel contrast-limited adaptive histogram equalization (clip limit 2.0, 8 × 8 tiles).

Segmentation training, validation, and test sets contained 1,519, 193, and 211 images. FGADR contributed 1,473/185/184 and IDRiD contributed 46/8/27. The IDRiD official test partition was retained. The union target was formed by a pixelwise OR of the four lesion masks. A common retinal crop was applied to the image and annotations. The objective combined positive-weighted binary cross-entropy and per-image soft Dice loss with coefficients of 0.5 each; positive weights were estimated separately from training pixels for each head and capped at 1,000. The segmenter was trained with AdamW (learning rate and weight decay both 0.0001), batch size 12, two warmup epochs, and per-step cosine decay. EMA weights were evaluated after each epoch. The limit was 100 epochs, with stopping permitted from epoch 20 after 15 epochs without improvement in mean validation Dice.

Candidate checkpoints were scored after binarizing the predicted masks at 0.5. For each head, Dice was averaged over images with a nonempty prediction or reference, and the five head means received equal weight. The validation means for enhanced input were 0.1996 at 384 and 0.2097 at 512; those for neutral input were 0.2082 and 0.2222. The selected configuration was retrained at seed 42; its best validation mean was 0.2178 at epoch 75 and its test mean was 0.2068. These Dice values describe segmentation evaluation at the retrained model's 512-pixel resolution. For grading, each 384-pixel soft probability map was encoded as round(255 × probability) and rescaled to [0,1] when loaded. The same frozen mask generator was used across grader architectures and seeds.

### Backbone-specific optimization

Training used AdamW, an effective batch size of 64, weight decay 0.01, gradient clipping at 1.0, and exponential moving average weights with a decay setting of 0.999. The head trained for five epoch-equivalents with the backbone frozen and an initial phase base learning rate of 0.001. Full fine-tuning then used a cosine schedule for up to 30 epoch-equivalents. Each fold used a fixed optimizer-step budget based on its training size. Source-validation QWK was evaluated every 250 steps and at phase boundaries, with early stopping after 26 validation intervals without improvement and a minimum of 1,500 fine-tuning steps. The best validation-QWK checkpoint supplied the saved single-model logits for calibration. All calibration comparisons below use those logits before any test-time augmentation or seed ensembling.

The globally pooled feature vector was passed through batch normalization, dropout, a hidden linear layer, Mish activation, a second batch normalization and dropout, and a four-unit linear output. For additional mask channels the original RGB stem weights were copied and new channel weights were initialized to zero. The backbone, including the stem and its normalization state, was frozen during phase 1 and fine-tuned during phase 2. Phase-2 head and backbone base learning rates were scaled by the square root of the ratio of effective batch size to the backbone's reference batch size. The rates below are rounded.

| Backbone | Hidden units | Dropout | Microbatch × accumulation | Phase-2 head LR | Phase-2 backbone LR |
|---|---:|---:|---:|---:|---:|
| ConvNeXt-Tiny | 512 | 0.4 | 64 × 1 | 1.9923 × 10⁻⁴ | 1.9923 × 10⁻⁵ |
| ConvNeXt-Small | 512 | 0.5 | 32 × 2 | 1.9923 × 10⁻⁴ | 1.9923 × 10⁻⁵ |
| DeiT-III-Small | 384 | 0.3 | 64 × 1 | 1.0000 × 10⁻⁴ | 1.0000 × 10⁻⁵ |
| MaxViT-Tiny | 512 | 0.4 | 32 × 2 | 3.4507 × 10⁻⁴ | 3.4507 × 10⁻⁵ |

Optimizer steps per epoch-equivalent were calculated as the training image count divided by 64, rounded up. In held-out order EyePACS, APTOS, Messidor-2, DDR, the phase-1 budgets were 1,125, 6,440, 6,560, and 5,885 steps; the respective phase-2 ceilings were 6,750, 38,640, 39,360, and 35,310. Linear warmup lasted 30 steps in phase 1 and 200 in phase 2. AdamW used β₁ = 0.9 and β₂ = 0.999, with normalization parameters and biases exempted from weight decay. EMA was reset at the phase transition. Validation-only pilots on the APTOS fold at seed 42 informed the common 30-epoch fine-tuning ceiling. Across the 48 runs in each arm, early stopping was recorded for 36 natural RGB, 36 balanced RGB, 33 four-channel, and 35 seven-channel graders. The remaining runs reached the step ceiling.

## Calibration methods

Let σ denote the logistic sigmoid and zₖ the logit at boundary k. Calibration parameters were fitted separately for each grader on its pooled source-validation data by minimizing binary negative log-likelihood (NLL). Four treatments were compared.

| Treatment | Adjusted logit at boundary k | Fitting procedure |
|---|---|---|
| Raw | zₖ | Identity transformation, providing the uncalibrated baseline |
| Global temperature | zₖ / T | One positive temperature for this grader, shared across its four heads. The objective pooled all eligible image–boundary observations, so a boundary contributed in proportion to its eligible sample count. |
| Per-threshold temperature | zₖ / Tₖ | One positive temperature per boundary, fitted independently on that boundary’s eligible validation images |
| Per-threshold bias | zₖ + bₖ | One additive log-odds offset per boundary, fitted independently on the same eligible images |

Temperature changes the scale of the logit, and hence the confidence assigned to a prediction. An additive bias shifts the log-odds at a boundary and can accommodate systematic over- or underprediction on the source validation set. Temperatures were fitted over [0.05, 20] by bounded scalar optimization in log-temperature space. Biases were fitted over [−10, 10]. A per-threshold fit required at least 20 positive and 20 negative eligible validation observations. The fallback was the identity transformation. Each treatment was applied to the same checkpoint and images, preserving pairing throughout the comparison.

### Fitting objective and available observations

For a given checkpoint, let (V_k) be the set of eligible source-validation images for boundary (k), and let (a_k(z)) denote the logit transformation. For the shared temperature the numerical objective was

$$
L(T)=rac{sum_{k=0}^3sum_{iin V_k}ell(z_{ik}/T,t_{ik})}
{sum_{k=0}^3 |V_k|}.
$$

For threshold-specific scaling, a separate scalar minimization was performed for each (k), using the mean of (ell(z_{ik}/T_k,t_{ik})) over (V_k). For threshold-specific bias the same loss was minimized with argument (z_{ik}+b_k). A bounded scalar solver was used with tolerance (10^{-4}) in log-temperature or bias coordinates. Parameters were fitted exclusively to **conditional** outcomes. The cumulative scores were calculated from those fitted heads; improvement in a cumulative score was therefore an empirical transfer of the adjustment to a different prediction target. The shared-temperature objective weights each eligible image–boundary observation equally, whereas the grader training loss weights active boundaries equally within a microbatch.

The validation counts below give positive / negative observations for each fit. They are shared across all graders within a fold because the splits were fixed. All 768 grader–boundary combinations satisfied the 20-per-class criterion.

| Held-out source | Any DR, k=0 | Moderate or worse, k=1 | Severe or worse, k=2 | Proliferative, k=3 |
|---|---:|---:|---:|---:|
| EyePACS | 884 / 909 | 757 / 127 | 174 / 583 | 124 / 50 |
| APTOS | 1,179 / 2,822 | 903 / 276 | 204 / 699 | 111 / 93 |
| Messidor-2 | 1,201 / 2,800 | 926 / 275 | 215 / 711 | 119 / 96 |
| DDR | 1,102 / 2,898 | 811 / 291 | 194 / 617 | 95 / 99 |

For example, in the natural-RGB ConvNeXt-Tiny run with APTOS held out at seed 42, the fitted global temperature was 1.468. The four independently fitted temperatures, from the lowest to the highest boundary, were 1.058, 2.040, 2.452, and 4.119. The first fit used 4,001 validation observations and the last used 204. Dividing by a temperature above one contracts logits toward zero, pulling the conditional probability toward 0.5. This example illustrates both the flexibility of the per-head adjustment and the smaller sample available at the later boundaries. A fitted offset instead multiplies the conditional odds by (exp(b_k)); it permits a systematic directional shift. [Fitted example and reliability bins](../results/calibration/unbalanced/convnext_tiny/aptos/seed_42.json)

## Conditional probabilities and cumulative risk

For an image x, let z′ₖ denote the adjusted logit. The conditional probability at boundary k is

$$
q_k(x)=\sigma(z'_k(x))=\widehat P(Y>k\mid Y\ge k,x).
$$

This probability was evaluated among images whose reference grade satisfied Y ≥ k. The cumulative risk of exceeding the same boundary is

$$
r_k(x)=\prod_{j=0}^{k}q_j(x)=\widehat P(Y>k\mid x).
$$

This risk was evaluated over every image in the split. The four cumulative events are any DR (grade ≥1), referable DR (grade ≥2), severe nonproliferative DR or worse (grade ≥3), and proliferative DR (grade 4). The product preserves their ordering after calibration.

Referable DR illustrates the difference. The second head estimates the probability of at least moderate disease among images known to have some DR. For an unselected screening image, the estimated probability of referable DR is the probability of any DR multiplied by that second conditional probability. The reference event is grade ≥2 in both evaluations, but the eligible populations and event prevalences differ. Conditional and cumulative probabilities coincide at the first boundary.

In the held-out APTOS cohort, 1,857 of 3,662 images had some DR and 1,487 reached grade 2 or higher. Thus the observed event rate for the second conditional output was 1,487/1,857 (80.08%), while that for cumulative referable risk was 1,487/3,662 (40.61%). Reference grades were used to define the conditional evaluation population after prediction. At deployment the cumulative risk can be computed from the image alone.

The five mutually exclusive grade probabilities used in classwise evaluation were obtained as
$$
(1-r_0, r_0-r_1, r_1-r_2, r_2-r_3, r_3).
$$
Every adjusted conditional output lies in [0,1], so successive products are nonincreasing and the derived grade probabilities sum to one. A change in the first head can affect every cumulative probability. A change confined to the fourth head affects the estimated grade-4 risk while leaving the risks of reaching grades 1, 2, and 3 unchanged.

## Scoring and statistical summaries

For each grader, method, split, and boundary, the eligible population size and observed event prevalence were recorded alongside the forecasts. Brier score and binary NLL were used to assess overall probabilistic accuracy. NLL assigns a particularly large penalty when very low probability is assigned to an event that occurs. Agreement between forecast probability and observed frequency was examined with reliability diagrams and ECE. QWK, accuracy, and macro-F1 were used to characterize the consequences of calibration for discrete grade assignment.

### Calculation of the calibration metrics

For an evaluation subset of size (n), with forecast (p_i) and event indicator (t_i), the two probability scores were calculated as
$$
mathrm{Brier}=rac{1}{n}sum_i(p_i-t_i)^2,qquad
mathrm{NLL}=-rac{1}{n}sum_i[t_ilog p_i+(1-t_i)log(1-p_i)].
$$
A probability floor of (10^{-12}) was applied inside each logarithm during scoring. Brier skill was (1-mathrm{Brier}/[pi(1-pi)]), with prevalence (pi) calculated for the same split, boundary, and eligible population. Positive skill denotes a lower Brier score than the constant prevalence forecast on that population. When the reference variance vanishes the skill score is undefined. Because absolute Brier scores depend on prevalence, method differences were calculated on the same cases within a target cohort before aggregation.

For a bin (B_j), the reliability diagram coordinates were the mean forecast and observed event fraction. The estimated calibration error was (sum_j (|B_j|/n)|ar p_j-ar t_j|). Empty equal-width bins received zero weight. In the adaptive version, forecasts were sorted and divided into up to 15 nearly equal-sized groups. This provides observations in each occupied group even when rare-event predictions are concentrated near zero. The estimates depend on the binning procedure, so both variants and the event prevalence were retained. For classwise ECE each of the five grade probabilities was evaluated against membership in that grade, and the five ECE values were also averaged with equal weight.

### Uncertainty and secondary grading outcomes

For each test split of a grader, a common set of 200 bootstrap draws (random seed 0) was used across calibration treatments. Groups were sampled with replacement, and each image in a sampled group inherited that group's multiplicity. EyePACS used its bilateral patient identifiers. Where a patient identifier was unavailable, the stored image identifier was used, giving image-level resampling on the APTOS, Messidor-2, and DDR held-out folds. For a conditional score the bootstrap weights were restricted to the eligible subset. Percentile endpoints at 2.5% and 97.5% were recorded for equal-width ECE, Brier, Brier skill, binary NLL, decoded QWK, accuracy, and macro-F1 where defined. The intervals quantify test-sample uncertainty conditional on the trained checkpoint and fitted calibration parameters. Adaptive and classwise ECE were reported as point estimates. No interval was estimated on the calibration fitting sample.

For secondary classification assessment, the four cumulative probabilities were compared to 0.5 and the number exceeding that value was used as the decoded grade. Accuracy and macro-F1 complemented QWK. For the uncalibrated grading evaluation, each cumulative probability was also used as a continuous score for its corresponding threshold AUROC, including referable-DR AUROC at (k=1). The calibration comparison was conducted on individual unaugmented checkpoints. Four-view flip predictions and probability ensembles across training seeds were assessed separately in the grading evaluation.

A seed is a repeated training realization on a fixed partition. Different graders in one fold share their test images, and the four folds share source datasets. Per-run bootstrap intervals therefore address a different uncertainty question from variation across seeds or across target cohorts. The paired heatmap below summarizes observed score differences; significance tests or confidence intervals for its averaged differences were not calculated.

## Transfer across datasets and severity boundaries

For each held-out dataset and each cumulative event, the global-temperature Brier score was subtracted from the per-threshold-temperature Brier score **within the same grader**. The 48 paired differences were then averaged with equal weight (four grading conditions × four backbones × three seeds). This produces a descriptive comparison within each target cohort. It preserves differences across severity boundaries that would disappear in a single pooled score.

![Four-by-four heatmap of paired Brier-score differences on held-out datasets. Numerical values are given in the table below.](figures/calibration_transfer_brier.png)

**Figure 1. Transfer of threshold-specific temperature scaling.** Each cell shows the mean paired change in cumulative Brier score on the named held-out dataset. Negative values favor per-threshold temperature scaling and positive values favor global temperature scaling. All cells use the same zero-centered color scale. The 48 paired graders in each cell share one evaluation cohort.

| Held-out dataset | Grade ≥1 | Grade ≥2 (referable) | Grade ≥3 | Grade 4 |
|---|---:|---:|---:|---:|
| EyePACS | +0.01190 | +0.00216 | −0.00088 | −0.00035 |
| APTOS | −0.00343 | −0.00088 | −0.00414 | −0.00335 |
| Messidor-2 | +0.00055 | −0.00004 | +0.00041 | +0.00080 |
| DDR | −0.00321 | −0.00016 | −0.00157 | −0.00295 |

At the referable boundary, per-threshold temperature scaling yielded lower mean held-out Brier scores on APTOS, Messidor-2, and DDR. The larger difference in the opposite direction on EyePACS gave global scaling a small advantage when all four cohorts received equal weight. Across all 192 graders, mean held-out referable Brier scores were 0.09287 for raw predictions, 0.08734 for global temperature, 0.08762 for per-threshold temperature, and 0.09093 for per-threshold bias. The corresponding NLL values were 0.35701, 0.30973, 0.30780, and 0.34745. These descriptive results support examining transfer by both clinical boundary and dataset. The preferred temperature model depends on the scoring rule and target cohort.

### Reproducing the comparison from the shared results

The unit required for a matched analysis is identified by the tuple (training arm, backbone, held-out source, training seed). In the calibration summary, `cond_1` denotes the conditional referable event among images with grade ≥1 and `cum_1` denotes referable risk over all images. For example, an in-domain versus held-out comparison of calibrated referable risk can be reconstructed by selecting the same run and method and extracting `brier_cum_1`, `nll_cum_1`, `ece_cum_1`, and `prevalence_cum_1` on `id_test` and `ood_test`. The associated columns with `_lo` and `_hi` give within-run percentile endpoints where computed. The temperature parameters, fitted biases, and validation support counts can be retrieved from the corresponding JSON record under `results/calibration/<stage>/<arch>/<fold>/seed_<seed>.json`.

The completed calibration summary contains 2,304 rows, one for each grader, calibration treatment, and split. Its method identifiers are `raw`, `global_temperature`, `temperature` (per-threshold), and `bias`. Figure 1 can be recovered from the paper calibration table by selecting `split=ood_test`, `view=cum`, and the two temperature methods. Match rows by `stage`, `arch`, `fold`, `seed`, and `threshold`, subtract the two `brier` values in the order defined above, and average within fold and threshold. The stored threshold labels `y>0` through `y>3` correspond to the four figure columns from left to right. The per-run JSON files also contain fitted parameters, eligibility counts, and reliability bins. These outputs suffice to reproduce the tabulated calibration comparisons without access to photographs or model weights. [Calibration summary](../results/calibration/calibration_summary.csv) · [Paper calibration table](../results/paper/calibration_table.csv)
