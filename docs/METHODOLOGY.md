# Per-Threshold Calibration of Ordinal Diabetic Retinopathy Grading Under Dataset Shift

## Research question and contribution

A diabetic retinopathy (DR) grader can assign the correct severity grade and still misstate the probability of disease. For example, among images assigned a 20% probability of referable DR, a calibrated model should find referable DR in approximately one in five. We asked whether a separate post-hoc adjustment at each ordinal severity boundary improves probability estimates over a single adjustment shared by all boundaries, and how well either approach transfers from the source datasets to a held-out dataset.

The study contributes a paired evaluation of threshold-specific calibration across four grading datasets, four model architectures, and three training seeds. Its distinguishing feature is the evaluation of two related quantities: the conditional probabilities learned by an ordinal grader and the cumulative probabilities used to express the risk of reaching a given severity. An error in an early conditional probability propagates to every higher cumulative risk. Measuring both quantities makes it possible to examine where calibration errors arise and whether correcting individual model outputs improves the resulting risk estimates. A global temperature provides a one-parameter baseline against which to assess the value of threshold-specific flexibility.

## Study design

We used color fundus photographs with five ordered grades: no DR (0), mild (1), moderate (2), severe nonproliferative (3), and proliferative DR (4). The grading cohorts comprised 106,630 labeled images from EyePACS, APTOS, Messidor-2, and DDR. We used the adjudicated five-point grades for Messidor-2 and excluded ungradable records from Messidor-2 and DDR. The unit of prediction was an image.

We held out each dataset in turn. Within each of the other three sources, a fixed, approximately grade-stratified 80/10/10 partition supplied training, validation, and in-domain test images. These source partitions were drawn once with seed 1234 and reused across graders. Within-source perceptual-hash matches and available patient or acquisition group keys were kept together when forming partitions. EyePACS supplied bilateral patient identifiers. The remaining sources used available acquisition-date or filename proxies and image-level identifiers. Pooled validation sets were stratified by grade and capped at approximately 4,000 images. The held-out test set comprised every graded image in the fourth dataset.

| Held-out dataset | Pooled training | Pooled validation | In-domain test | Held-out test |
|---|---:|---:|---:|---:|
| EyePACS | 14,338 | 1,793 | 1,797 | 88,702 |
| APTOS | 82,372 | 4,001 | 10,299 | 3,662 |
| Messidor-2 | 83,910 | 4,001 | 10,487 | 1,744 |
| DDR | 75,286 | 4,000 | 9,412 | 12,522 |

For each grader, pooled source validation served two sequential purposes: checkpoint selection and fitting the calibration parameters to that checkpoint’s logits. In-domain test performance measured calibration on new images from the source datasets. Held-out test performance measured transfer to a different dataset with the fitted parameters fixed. This design preserves the target dataset’s observed grade distribution and requires no target labels for fitting. Validation calibration scores describe performance on the fitting sample.

## Ordinal graders and training conditions

We cropped the retinal field, padded to a square, and resized each image to 384 × 384 pixels. Four ImageNet-pretrained backbones (ConvNeXt-Tiny, ConvNeXt-Small, DeiT-III-Small, and MaxViT-Tiny) fed a projection head with four output logits. Training used conditional ordinal regression for neural networks (CORN). For boundary index k = 0, 1, 2, 3, the binary target was whether the observed grade Y exceeded k. An image contributed to head k only when Y ≥ k. Within each microbatch, we averaged binary cross-entropy over eligible images separately for each head, then averaged over heads having eligible observations.

We included four grading conditions to examine calibration across models trained under different grade frequencies and input representations. Two RGB conditions used either natural sampling or class-balanced sampling with replacement. The latter retained all training images and gave each grade equal expected draws. Both used the same unweighted CORN loss. The remaining two conditions added a union lesion mask or four lesion-specific masks to RGB. They used natural sampling, which had higher mean source-validation quadratic weighted kappa (QWK) in the RGB comparison (0.84814 versus 0.81561). Crossing the four conditions with four backbones, four held-out datasets, and seeds 42, 43, and 44 yielded 192 graders. Each grader received every calibration treatment.

A U-Net with an EfficientNet-B4 encoder produced soft masks for microaneurysms, haemorrhages, hard exudates, soft exudates, and their union. We compared two training sizes (384 and 512 pixels) and two input treatments (neutral RGB and green-channel contrast-limited adaptive histogram equalization) using FGADR and IDRiD segmentation annotations. We selected the configuration with the highest mean validation Dice across the five heads. Neutral RGB at 512 pixels scored 0.2222. We retrained this configuration and used its best validation checkpoint to predict masks at 384 × 384 for both grading conditions. We stored sigmoid outputs as 8-bit soft masks. The additional grading input channels had zero-initialized stem weights. Geometric augmentation transformed images and masks together, while photometric augmentation applied to RGB alone.

Training used AdamW, an effective batch size of 64, weight decay 0.01, gradient clipping at 1.0, and exponential moving average weights with a decay setting of 0.999. The head trained for five epoch-equivalents with the backbone frozen and an initial phase base learning rate of 0.001. Full fine-tuning then used a cosine schedule for up to 30 epoch-equivalents. Each fold used a fixed optimizer-step budget based on its training size. We evaluated source-validation QWK every 250 steps and at phase boundaries, with early stopping after 26 validation intervals without improvement and a minimum of 1,500 fine-tuning steps. The best validation-QWK checkpoint supplied the saved single-model logits for calibration. All calibration comparisons below use those logits before any test-time augmentation or seed ensembling.

## Calibration methods

Let σ denote the logistic sigmoid and zₖ the logit at boundary k. For each grader, we fitted calibration parameters on its own pooled validation data by minimizing binary negative log-likelihood (NLL). We considered four treatments.

| Treatment | Adjusted logit at boundary k | Fitting procedure |
|---|---|---|
| Raw | zₖ | Identity transformation, providing the uncalibrated baseline |
| Global temperature | zₖ / T | One positive temperature for this grader, shared across its four heads. The objective pooled all eligible image–boundary observations, so a boundary contributed in proportion to its eligible sample count. |
| Per-threshold temperature | zₖ / Tₖ | One positive temperature per boundary, fitted independently on that boundary’s eligible validation images |
| Per-threshold bias | zₖ + bₖ | One additive log-odds offset per boundary, fitted independently on the same eligible images |

Temperature changes the scale of the logit, and hence the confidence assigned to a prediction. An additive bias shifts the log-odds at a boundary and can accommodate systematic over- or underprediction on the source validation set. We fitted temperatures over [0.05, 20] by bounded scalar optimization in log-temperature space and biases over [−10, 10]. A per-threshold fit required at least 20 positive and 20 negative eligible validation observations. The fallback was the identity transformation. Each treatment was applied to the same checkpoint and images, preserving pairing throughout the comparison.

## Conditional probabilities and cumulative risk

For an image x, let z′ₖ denote the adjusted logit. The conditional probability at boundary k is

$$
q_k(x)=\sigma(z'_k(x))=\widehat P(Y>k\mid Y\ge k,x).
$$

We evaluated this probability among images whose reference grade satisfied Y ≥ k. The cumulative risk of exceeding the same boundary is

$$
r_k(x)=\prod_{j=0}^{k}q_j(x)=\widehat P(Y>k\mid x).
$$

We evaluated this risk over every image in the split. The four cumulative events are any DR (grade ≥1), referable DR (grade ≥2), severe nonproliferative DR or worse (grade ≥3), and proliferative DR (grade 4). The product preserves their ordering after calibration.

Referable DR illustrates the difference. The second head estimates the probability of at least moderate disease among images known to have some DR. For an unselected screening image, the estimated probability of referable DR is the probability of any DR multiplied by that second conditional probability. The reference event is grade ≥2 in both evaluations, but the eligible populations and event prevalences differ. Conditional and cumulative probabilities coincide at the first boundary.

## Scoring and statistical summaries

For each grader, method, split, and boundary, we reported event prevalence and assessed each probability against its binary outcome. The Brier score is the mean squared difference between predicted probability and outcome. Binary NLL gives greater penalties to confident errors. Both are proper scoring rules and reflect the overall quality of probabilistic predictions. Reliability diagrams and expected calibration error (ECE) more directly describe agreement between predicted and observed frequencies. We calculated ECE as the sample-weighted mean absolute difference between binwise mean probability and event rate, using 15 equal-width bins and, separately, 15 approximately equal-count bins. Reporting prevalence and both binning schemes aids interpretation at rare, high-severity boundaries. Brier skill was calculated relative to a constant predictor set to the evaluation subset’s prevalence, with reference Brier score π(1−π).

We also recovered five grade probabilities by differencing adjacent cumulative risks and calculated one-versus-rest classwise ECE. For secondary grading metrics, the predicted grade was the number of cumulative probabilities exceeding 0.5. QWK assessed agreement with greater penalties for larger grade discrepancies. For selected per-run test metrics, 95% percentile intervals used 200 bootstrap resamples with the model and calibrator fixed. Resampling used patient identifiers when available and image identifiers otherwise. All graders evaluated in a given held-out fold shared the same target images.

## Transfer across datasets and severity boundaries

For each held-out dataset and each cumulative event, we subtracted the global-temperature Brier score from the per-threshold-temperature Brier score **within the same grader**. We then averaged those 48 paired differences with equal weight (four grading conditions × four backbones × three seeds). This produces a descriptive comparison within each target cohort. It preserves differences across severity boundaries that would disappear in a single pooled score.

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

The completed calibration summary contains 2,304 rows, one for each grader, calibration treatment, and split. Its method identifiers are `raw`, `global_temperature`, `temperature` (per-threshold), and `bias`. Figure 1 can be recovered from the paper calibration table by selecting `split=ood_test`, `view=cum`, and the two temperature methods. Match rows by `stage`, `arch`, `fold`, `seed`, and `threshold`, subtract the two `brier` values in the order defined above, and average within fold and threshold. The stored threshold labels `y>0` through `y>3` correspond to the four figure columns from left to right. The per-run JSON files also contain fitted parameters, eligibility counts, and reliability bins. These outputs suffice to reproduce the tabulated calibration comparisons without access to photographs or model weights. [Calibration summary](../results/calibration/calibration_summary.csv) · [Paper calibration table](../results/paper/calibration_table.csv)
