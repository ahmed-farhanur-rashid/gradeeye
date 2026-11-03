# Redo experiment — generated tables

_generated 2026-09-28T14:50:33.227618 from `saved/logs/matrix_results.jsonl`_

## Block A — segmentation-channel delta (balanced splits)

| variant | arch | split | seed | folds | QWK mean±std | min | max | acc | macro-F1 | AUC |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline_3ch | convnext_small | balanced | 42 | 4 | 0.6398±0.1884 | 0.3228 | 0.8144 | 0.5163 | 0.4114 | 0.8100 |
| baseline_3ch | convnext_tiny | balanced | 42 | 4 | 0.6860±0.1476 | 0.4401 | 0.8324 | 0.6408 | 0.4514 | 0.8148 |
| baseline_3ch | deit3_small_patch16_384 | balanced | 42 | 4 | 0.6529±0.1613 | 0.4107 | 0.8643 | 0.6056 | 0.4345 | 0.8237 |
| four_ch_union | convnext_small | balanced | 42 | 4 | 0.6269±0.1508 | 0.3903 | 0.8030 | 0.6533 | 0.4053 | 0.8156 |
| four_ch_union | convnext_tiny | balanced | 42 | 4 | 0.6863±0.1480 | 0.4406 | 0.8369 | 0.6398 | 0.4567 | 0.8320 |
| four_ch_union | deit3_small_patch16_384 | balanced | 42 | 4 | 0.6420±0.1716 | 0.3659 | 0.8367 | 0.5938 | 0.4219 | 0.8069 |
| seven_ch_lesions | convnext_small | balanced | 42 | 4 | 0.5764±0.1845 | 0.3157 | 0.8249 | 0.5700 | 0.3860 | 0.8064 |
| seven_ch_lesions | convnext_tiny | balanced | 42 | 4 | 0.6432±0.1484 | 0.4204 | 0.8374 | 0.6078 | 0.4370 | 0.8207 |
| seven_ch_lesions | deit3_small_patch16_384 | balanced | 42 | 4 | 0.5143±0.1427 | 0.3430 | 0.7309 | 0.5971 | 0.3709 | 0.7893 |

## Block B — class-imbalance arms (arm A = balanced 3ch rows above)

| variant | arch | split | seed | folds | QWK mean±std | min | max | acc | macro-F1 | AUC |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| arm_c_capped_sampler | convnext_tiny | unbalanced | 42 | 4 | 0.7069±0.1454 | 0.4671 | 0.8592 | 0.6590 | 0.4740 | 0.8169 |
| arm_c_capped_sampler | deit3_small_patch16_384 | unbalanced | 42 | 4 | 0.6545±0.1676 | 0.4130 | 0.8769 | 0.6412 | 0.4548 | 0.8161 |
| baseline_3ch | convnext_tiny | unbalanced | 42 | 4 | 0.7130±0.1567 | 0.4491 | 0.8607 | 0.6798 | 0.4400 | 0.8072 |
| baseline_3ch | deit3_small_patch16_384 | unbalanced | 42 | 4 | 0.6576±0.1452 | 0.4558 | 0.8628 | 0.6608 | 0.4494 | 0.8254 |

## Block C — seed sensitivity

| variant | arch | split | seed | folds | QWK mean±std | min | max | acc | macro-F1 | AUC |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|

## Per-fold detail

| id | variant | arch | fold | seed | n | QWK | acc | macro-F1 | AUC |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| A_3ch_cn_s_aptos | baseline_3ch | convnext_small | aptos | 42 | 3662 | 0.8144 | 0.5249 | 0.3919 | 0.7784 |
| A_3ch_cn_s_ddr | baseline_3ch | convnext_small | ddr | 42 | 12522 | 0.7317 | 0.6346 | 0.4482 | 0.8474 |
| A_3ch_cn_s_eyepacs | baseline_3ch | convnext_small | eyepacs | 42 | 88702 | 0.3228 | 0.2049 | 0.2665 | 0.7631 |
| A_3ch_cn_s_messidor2 | baseline_3ch | convnext_small | messidor2 | 42 | 1744 | 0.6903 | 0.7007 | 0.5390 | 0.8511 |
| A_4ch_cn_s_aptos | four_ch_union | convnext_small | aptos | 42 | 3662 | 0.8030 | 0.6619 | 0.4502 | 0.8355 |
| A_4ch_cn_s_ddr | four_ch_union | convnext_small | ddr | 42 | 12522 | 0.6896 | 0.6345 | 0.4159 | 0.8353 |
| A_4ch_cn_s_eyepacs | four_ch_union | convnext_small | eyepacs | 42 | 88702 | 0.3903 | 0.6655 | 0.3215 | 0.7517 |
| A_4ch_cn_s_messidor2 | four_ch_union | convnext_small | messidor2 | 42 | 1744 | 0.6248 | 0.6514 | 0.4335 | 0.8398 |
| A_7ch_cn_s_aptos | seven_ch_lesions | convnext_small | aptos | 42 | 3662 | 0.8249 | 0.6739 | 0.4450 | 0.8457 |
| A_7ch_cn_s_ddr | seven_ch_lesions | convnext_small | ddr | 42 | 12522 | 0.6385 | 0.6123 | 0.4145 | 0.8286 |
| A_7ch_cn_s_eyepacs | seven_ch_lesions | convnext_small | eyepacs | 42 | 88702 | 0.3157 | 0.3624 | 0.2714 | 0.7358 |
| A_7ch_cn_s_messidor2 | seven_ch_lesions | convnext_small | messidor2 | 42 | 1744 | 0.5263 | 0.6313 | 0.4133 | 0.8154 |
| A_3ch_cn_t_aptos | baseline_3ch | convnext_tiny | aptos | 42 | 3662 | 0.8324 [0.822,0.843] | 0.6038 | 0.4192 | 0.7731 |
| A_3ch_cn_t_ddr | baseline_3ch | convnext_tiny | ddr | 42 | 12522 | 0.7466 [0.736,0.757] | 0.6830 | 0.4714 | 0.8712 |
| A_3ch_cn_t_eyepacs | baseline_3ch | convnext_tiny | eyepacs | 42 | 88702 | 0.4401 [0.432,0.448] | 0.5538 | 0.3445 | 0.7501 |
| A_3ch_cn_t_messidor2 | baseline_3ch | convnext_tiny | messidor2 | 42 | 1744 | 0.7250 [0.686,0.758] | 0.7225 | 0.5706 | 0.8648 |
| A_4ch_cn_t_aptos | four_ch_union | convnext_tiny | aptos | 42 | 3662 | 0.8369 [0.825,0.847] | 0.6969 | 0.5065 | 0.8337 |
| A_4ch_cn_t_ddr | four_ch_union | convnext_tiny | ddr | 42 | 12522 | 0.7302 [0.720,0.741] | 0.6374 | 0.4421 | 0.8544 |
| A_4ch_cn_t_eyepacs | four_ch_union | convnext_tiny | eyepacs | 42 | 88702 | 0.4406 [0.434,0.448] | 0.5028 | 0.3265 | 0.7736 |
| A_4ch_cn_t_messidor2 | four_ch_union | convnext_tiny | messidor2 | 42 | 1744 | 0.7374 [0.704,0.766] | 0.7219 | 0.5516 | 0.8665 |
| A_7ch_cn_t_aptos | seven_ch_lesions | convnext_tiny | aptos | 42 | 3662 | 0.8374 [0.825,0.849] | 0.7094 | 0.4977 | 0.8241 |
| A_7ch_cn_t_ddr | seven_ch_lesions | convnext_tiny | ddr | 42 | 12522 | 0.6687 [0.656,0.681] | 0.6493 | 0.4217 | 0.8481 |
| A_7ch_cn_t_eyepacs | seven_ch_lesions | convnext_tiny | eyepacs | 42 | 88702 | 0.4204 [0.413,0.427] | 0.3905 | 0.3145 | 0.7698 |
| A_7ch_cn_t_messidor2 | seven_ch_lesions | convnext_tiny | messidor2 | 42 | 1744 | 0.6464 [0.601,0.686] | 0.6818 | 0.5142 | 0.8408 |
| A_3ch_deit3_aptos | baseline_3ch | deit3_small_patch16_384 | aptos | 42 | 3662 | 0.8643 | 0.6936 | 0.4824 | 0.8489 |
| A_3ch_deit3_ddr | baseline_3ch | deit3_small_patch16_384 | ddr | 42 | 12522 | 0.6801 | 0.6410 | 0.4337 | 0.8393 |
| A_3ch_deit3_eyepacs | baseline_3ch | deit3_small_patch16_384 | eyepacs | 42 | 88702 | 0.4107 | 0.4045 | 0.3149 | 0.7721 |
| A_3ch_deit3_messidor2 | baseline_3ch | deit3_small_patch16_384 | messidor2 | 42 | 1744 | 0.6567 | 0.6835 | 0.5071 | 0.8346 |
| A_4ch_deit3_aptos | four_ch_union | deit3_small_patch16_384 | aptos | 42 | 3662 | 0.8367 | 0.6734 | 0.4462 | 0.8376 |
| A_4ch_deit3_ddr | four_ch_union | deit3_small_patch16_384 | ddr | 42 | 12522 | 0.6955 | 0.6419 | 0.4372 | 0.8291 |
| A_4ch_deit3_eyepacs | four_ch_union | deit3_small_patch16_384 | eyepacs | 42 | 88702 | 0.3659 | 0.3711 | 0.2892 | 0.7466 |
| A_4ch_deit3_messidor2 | four_ch_union | deit3_small_patch16_384 | messidor2 | 42 | 1744 | 0.6699 | 0.6886 | 0.5151 | 0.8143 |
| A_7ch_deit3_aptos | seven_ch_lesions | deit3_small_patch16_384 | aptos | 42 | 3662 | 0.7309 | 0.6496 | 0.4189 | 0.8312 |
| A_7ch_deit3_ddr | seven_ch_lesions | deit3_small_patch16_384 | ddr | 42 | 12522 | 0.5377 | 0.5846 | 0.3477 | 0.8169 |
| A_7ch_deit3_eyepacs | seven_ch_lesions | deit3_small_patch16_384 | eyepacs | 42 | 88702 | 0.3430 | 0.5233 | 0.3152 | 0.7140 |
| A_7ch_deit3_messidor2 | seven_ch_lesions | deit3_small_patch16_384 | messidor2 | 42 | 1744 | 0.4458 | 0.6307 | 0.4019 | 0.7951 |
| B_armC_cn_t_aptos | arm_c_capped_sampler | convnext_tiny | aptos | 42 | 3662 | 0.8592 | 0.7026 | 0.4724 | 0.7723 |
| B_armC_cn_t_ddr | arm_c_capped_sampler | convnext_tiny | ddr | 42 | 12522 | 0.7535 | 0.7436 | 0.5147 | 0.8532 |
| B_armC_cn_t_eyepacs | arm_c_capped_sampler | convnext_tiny | eyepacs | 42 | 88702 | 0.4671 | 0.5062 | 0.3707 | 0.7670 |
| B_armC_cn_t_messidor2 | arm_c_capped_sampler | convnext_tiny | messidor2 | 42 | 1744 | 0.7478 | 0.6835 | 0.5383 | 0.8752 |
| B_3ch_cn_t_aptos | baseline_3ch | convnext_tiny | aptos | 42 | 3662 | 0.8607 [0.822,0.843] | 0.6589 | 0.4403 | 0.7663 |
| B_3ch_cn_t_ddr | baseline_3ch | convnext_tiny | ddr | 42 | 12522 | 0.7759 [0.736,0.757] | 0.7524 | 0.4880 | 0.8610 |
| B_3ch_cn_t_eyepacs | baseline_3ch | convnext_tiny | eyepacs | 42 | 88702 | 0.4491 [0.432,0.448] | 0.5711 | 0.3412 | 0.7500 |
| B_3ch_cn_t_messidor2 | baseline_3ch | convnext_tiny | messidor2 | 42 | 1744 | 0.7661 [0.686,0.758] | 0.7368 | 0.4906 | 0.8516 |
| B_armC_deit3_aptos | arm_c_capped_sampler | deit3_small_patch16_384 | aptos | 42 | 3662 | 0.8769 | 0.7433 | 0.5256 | 0.8041 |
| B_armC_deit3_ddr | arm_c_capped_sampler | deit3_small_patch16_384 | ddr | 42 | 12522 | 0.7111 | 0.6828 | 0.4857 | 0.8567 |
| B_armC_deit3_eyepacs | arm_c_capped_sampler | deit3_small_patch16_384 | eyepacs | 42 | 88702 | 0.4130 | 0.4639 | 0.3309 | 0.7663 |
| B_armC_deit3_messidor2 | arm_c_capped_sampler | deit3_small_patch16_384 | messidor2 | 42 | 1744 | 0.6168 | 0.6749 | 0.4770 | 0.8374 |
| B_3ch_deit3_aptos | baseline_3ch | deit3_small_patch16_384 | aptos | 42 | 3662 | 0.8628 | 0.7247 | 0.5008 | 0.8438 |
| B_3ch_deit3_ddr | baseline_3ch | deit3_small_patch16_384 | ddr | 42 | 12522 | 0.6833 | 0.7023 | 0.4764 | 0.8560 |
| B_3ch_deit3_eyepacs | baseline_3ch | deit3_small_patch16_384 | eyepacs | 42 | 88702 | 0.4558 | 0.5372 | 0.3485 | 0.7721 |
| B_3ch_deit3_messidor2 | baseline_3ch | deit3_small_patch16_384 | messidor2 | 42 | 1744 | 0.6284 | 0.6789 | 0.4718 | 0.8298 |

## Headline contrasts

- **3ch (arm A, balanced)** (4/4 folds): QWK 0.6860±0.1476, macro-F1 0.4514±0.0823
- **4ch union** (4/4 folds): QWK 0.6863±0.1480, macro-F1 0.4567±0.0846
- **7ch per-lesion** (4/4 folds): QWK 0.6432±0.1484, macro-F1 0.4370±0.0789
- **3ch unbalanced (arm B)** (4/4 folds): QWK 0.7130±0.1567, macro-F1 0.4400±0.0605
- **arm C capped sampler** (4/4 folds): QWK 0.7069±0.1454, macro-F1 0.4740±0.0641
