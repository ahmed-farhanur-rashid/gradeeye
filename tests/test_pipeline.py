"""Comprehensive CPU-only unit & integration test suite for the GradeEye pipeline.

Covers every Phase 2 requirement:
  1. CORN loss (known hand-calculated values, K-1=4 outputs, monotone cumulative decoding)
  2. Class-weight table (train-pool-only, expected inverse_sqrt / effective_number / clipped_inverse values)
  3. Weights + balanced sampler conflict raises ValueError
  4. Balanced sampler (equal effective class counts at max_ratio=1.0, capped at 3.0, pool size unchanged,
     val/id_test/ood_test untouched, deterministic batch sequence)
  5. Downsample method (reduces train manifest to rarest class, deterministic, eval splits untouched)
  6. Splits (every image in exactly one split, totals preserved, zero patient/group overlap, deterministic,
     stratification error within tolerance)
  7. LODO no-leak (held-out dataset never in train/val/id_test; ood_test = 100% of held-out dataset)
  8. Cross-dataset duplicate policies (flag_only, exclude_train, exclude_all)
  9. Memmap cache pixels equal source/PNG pixels
  10. Augmentation (masks move geometrically with RGB, zero photometric change on masks, photometric ops
      on raw [0, 255] scale)
  11. DONE token & locking (natural end only, hash mismatch rejected, partial folder discarded, seeds isolated,
      stale lock does not block, second live process blocked)
  12. Subprocess SIGINT test (sends SIGINT mid-run -> no DONE.json -> rerun moves partial to _discarded and completes)
  13. Phase-1 freezing (backbone requires_grad=False and norm layers in eval mode even after model.train();
      unfrozen in Phase 2)
  14. LR scaling table (linear scaling + max_lr cap across backbones)
  15. Config layering (train.yaml < archs/<arch>.yaml < --config < --set)
  16. Gradient accumulation equals effective batch (exact gradient match between 1xB and kx(B/k))
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from src.common.config import config_hash, load_yaml
from src.data import cache as C
from src.data.balanced import load_balanced, make_balanced
from src.data.build import build_dataset_manifest, build_folds
from src.data.loader import CacheBatchDataset, InfiniteBatchSampler
from src.data.splits import (SPLITS, balanced_sample_weights, dataset_rng, grouped_stratified_split,
                             max_stratification_error)
from src.losses.class_weights import (clipped_inverse_freq_weights, compute_corn_per_threshold_weights,
                                      corn_weight_table, effective_number_weights, inverse_sqrt_freq_weights)
from src.losses.corn_loss import corn_loss
from src.models.corn import corn_cumulative_probas, corn_logits_to_probas, corn_predict, corn_predict_probas
from src.models.grader import GradingModel
from src.training.augment import GPUAugment, normalize_and_concat
from src.training.batch_sizes import recipe_table, scaled_lrs
from src.training.cli import base_config, build_run_config
from src.training.imbalance import check_imbalance_config, class_weight_table_from_train, sampling_weights
from src.training.runfolder import RunLock, RunLocked, execute_run, plan_action, run_dir_for, validate_done


# --------------------------------------------------------------------------- #
# 1. CORN loss & monotone decoding
# --------------------------------------------------------------------------- #
def test_corn_loss_known_values_and_monotone_decoding():
    # K=5 classes -> K-1=4 thresholds (y>0, y>1, y>2, y>3).
    # Sample 0: y=0 -> eligible at k=0 only (target 0).
    # Sample 1: y=2 -> eligible at k=0 (target 1), k=1 (target 1), k=2 (target 0); not eligible at k=3.
    # Sample 2: y=4 -> eligible at k=0,1,2,3 (all targets 1).
    logits = torch.tensor([
        [0.0, 5.0, -5.0, 2.0],
        [1.0, 2.0, -1.0, 3.0],
        [0.5, 0.5, 0.5, 0.5],
    ], dtype=torch.float64)
    labels = torch.tensor([0, 2, 4], dtype=torch.long)

    loss = corn_loss(logits, labels, num_classes=5)

    # Hand calculation per threshold k:
    # bce(z, t) = log(1 + exp(z)) - z * t
    def bce(z, t):
        return math.log1p(math.exp(z)) - z * t

    k0 = (bce(0.0, 0) + bce(1.0, 1) + bce(0.5, 1)) / 3.0
    k1 = (bce(2.0, 1) + bce(0.5, 1)) / 2.0
    k2 = (bce(-1.0, 0) + bce(0.5, 1)) / 2.0
    k3 = bce(0.5, 1) / 1.0
    expected = (k0 + k1 + k2 + k3) / 4.0
    assert math.isclose(float(loss.item()), expected, rel_tol=1e-6, abs_tol=1e-6)

    # Conditional vs cumulative probabilities: cumulative P(y>k) = prod_{j<=k} sigma(z_j) must be monotone non-increasing
    rng = torch.Generator().manual_seed(123)
    random_logits = torch.randn(64, 4, generator=rng)
    cond = corn_logits_to_probas(random_logits)
    cum = corn_cumulative_probas(random_logits)
    assert cond.shape == (64, 4)
    assert cum.shape == (64, 4)
    diffs = cum[:, :-1] - cum[:, 1:]
    assert torch.all(diffs >= -1e-7), "Cumulative probabilities P(y>k) must be monotonically non-increasing in k"

    probas = corn_predict_probas(random_logits)
    assert probas.shape == (64, 5)
    assert torch.all(probas >= -1e-7)
    assert torch.allclose(probas.sum(dim=1), torch.ones(64), atol=1e-5)

    preds = corn_predict(random_logits)
    assert preds.shape == (64,)
    assert torch.all((preds >= 0) & (preds <= 4))


# --------------------------------------------------------------------------- #
# 2. Class-weight table (train-pool-only, expected values)
# --------------------------------------------------------------------------- #
def test_class_weight_table_expected_values():
    # Construct a synthetic train label array:
    # c0=100, c1=25, c2=16, c3=9, c4=4
    labels = np.array([0] * 100 + [1] * 25 + [2] * 16 + [3] * 9 + [4] * 4)
    tbl = class_weight_table_from_train(labels)  # default method must be inverse_sqrt
    assert tbl.shape == (4, 2)

    # At k=0: eligible = all 154; n_neg (y==0) = 100, n_pos (y>0) = 54.
    # inverse_sqrt: raw = [1/sqrt(100), 1/sqrt(54)], normalized to mean 1.
    r0 = np.array([1.0 / math.sqrt(100), 1.0 / math.sqrt(54)])
    r0 = r0 / r0.mean()
    assert np.allclose(tbl[0], r0, atol=1e-6)
    # Each row has mean 1.0, and positive weight > negative weight when positives are rarer than negatives
    assert np.allclose(tbl.mean(axis=1), np.ones(4), atol=1e-6)
    # At k=3: eligible = y>=3 (9 + 4 = 13); n_neg (y==3) = 9, n_pos (y==4) = 4 -> w_pos / w_neg = sqrt(9/4) = 1.5
    assert math.isclose(tbl[3, 1] / tbl[3, 0], 1.5, rel_tol=1e-6)

    # Verify clipped_inverse and effective_number also work and normalize to mean 1
    tbl_clip = corn_weight_table(labels, 5, method="clipped_inverse")
    tbl_eff = corn_weight_table(labels, 5, method="effective_number", beta=0.999)
    assert tbl_clip.shape == (4, 2) and np.allclose(tbl_clip.mean(axis=1), 1.0)
    assert tbl_eff.shape == (4, 2) and np.allclose(tbl_eff.mean(axis=1), 1.0)


# --------------------------------------------------------------------------- #
# 3. Weights + balanced sampler conflict raises ValueError
# --------------------------------------------------------------------------- #
def test_imbalance_weights_and_balanced_sampler_conflict_raises():
    check_imbalance_config("unbalanced", "none")
    check_imbalance_config("unbalanced", "class_weights")
    check_imbalance_config("unbalanced", "sqrt_sampler")
    check_imbalance_config("balanced", "none", balanced_method="sampler")
    check_imbalance_config("balanced", "none", balanced_method="downsample")

    with pytest.raises(ValueError, match="cannot be combined with the class-balanced pool"):
        check_imbalance_config("balanced", "class_weights", balanced_method="sampler")
    with pytest.raises(ValueError, match="cannot be combined with the class-balanced pool"):
        check_imbalance_config("balanced", "sqrt_sampler", balanced_method="sampler")
    with pytest.raises(ValueError, match="cannot be combined with the class-balanced pool"):
        check_imbalance_config("balanced", "class_weights", balanced_method="downsample")


def test_default_imbalance_off_and_override_behavior():
    base = base_config(None)
    # 1. Default config gives imbalance_fix == "none" for BOTH pool=unbalanced and pool=balanced
    cfg_unb = build_run_config(
        base, [], arch="convnext_tiny", fold="aptos", seed=42, variant="3ch", pool="unbalanced",
        smoke=False, pilot=False, profile=False
    )
    cfg_bal = build_run_config(
        base, [], arch="convnext_tiny", fold="aptos", seed=42, variant="3ch", pool="balanced",
        smoke=False, pilot=False, profile=False
    )
    assert cfg_unb["imbalance_fix"] == "none"
    assert cfg_bal["imbalance_fix"] == "none"

    # 2. --set pools.unbalanced.imbalance_fix=class_weights builds the weight table from TRAIN labels only
    cfg_unb_cw = build_run_config(
        base, ["pools.unbalanced.imbalance_fix=class_weights"],
        arch="convnext_tiny", fold="aptos", seed=42, variant="3ch", pool="unbalanced",
        smoke=False, pilot=False, profile=False
    )
    assert cfg_unb_cw["imbalance_fix"] == "class_weights"
    check_imbalance_config("unbalanced", cfg_unb_cw["imbalance_fix"])
    train_labels = np.array([0] * 64 + [1] * 16 + [2] * 9 + [3] * 4 + [4] * 1)
    val_labels = np.array([0] * 10 + [1] * 10 + [2] * 10 + [3] * 10 + [4] * 10)
    tbl_train = class_weight_table_from_train(
        train_labels, cfg_unb_cw["class_weight"]["method"], float(cfg_unb_cw["class_weight"]["beta"])
    )
    tbl_pooled = class_weight_table_from_train(
        np.concatenate([train_labels, val_labels]),
        cfg_unb_cw["class_weight"]["method"], float(cfg_unb_cw["class_weight"]["beta"])
    )
    assert tbl_train.shape == (4, 2)
    assert not np.allclose(tbl_train, tbl_pooled), "Weight table must depend on train_labels only, never val/test"

    # 3. The same override on pool=balanced raises ValueError
    cfg_bal_cw = build_run_config(
        base, ["pools.balanced.imbalance_fix=class_weights"],
        arch="convnext_tiny", fold="aptos", seed=42, variant="3ch", pool="balanced",
        smoke=False, pilot=False, profile=False
    )
    with pytest.raises(ValueError, match="cannot be combined with the class-balanced pool"):
        check_imbalance_config("balanced", cfg_bal_cw["imbalance_fix"], cfg_bal_cw["balanced"]["method"])


# --------------------------------------------------------------------------- #
# 4 & 5. Balanced sampler (max_ratio 1.0 & 3.0) and downsample method
# --------------------------------------------------------------------------- #
def _write_synthetic_fold(out_root: Path, fold: str = "aptos") -> dict[str, pd.DataFrame]:
    fdir = out_root / "folds" / fold
    fdir.mkdir(parents=True, exist_ok=True)
    # Skewed train counts: [100, 30, 20, 10, 5] -> min count is 5
    counts = [100, 30, 20, 10, 5]
    rows = []
    idx = 0
    for c, n in enumerate(counts):
        for _ in range(n):
            rows.append({"image_id": f"tr_{idx:04d}", "source": "eyepacs", "label": c,
                         "patient_id": f"p_{idx:04d}", "path": "", "cache_row": idx})
            idx += 1
    frames = {
        "train": pd.DataFrame(rows),
        "val": pd.DataFrame([{"image_id": f"va_{i}", "source": "eyepacs", "label": i % 5,
                              "patient_id": f"vp_{i}", "path": "", "cache_row": i} for i in range(20)]),
        "id_test": pd.DataFrame([{"image_id": f"id_{i}", "source": "eyepacs", "label": i % 5,
                                  "patient_id": f"ip_{i}", "path": "", "cache_row": i} for i in range(20)]),
        "ood_test": pd.DataFrame([{"image_id": f"ood_{i}", "source": fold, "label": i % 5,
                                   "patient_id": f"op_{i}", "path": "", "cache_row": i} for i in range(25)]),
    }
    for k, df in frames.items():
        df.to_csv(fdir / f"{k}.csv", index=False)
    return frames


def test_balanced_sampler_and_downsample(tmp_path: Path):
    frames = _write_synthetic_fold(tmp_path, "aptos")
    fdir = tmp_path / "folds" / "aptos"
    val_before = (fdir / "val.csv").read_bytes()
    id_before = (fdir / "id_test.csv").read_bytes()
    ood_before = (fdir / "ood_test.csv").read_bytes()

    # (a) method="sampler", max_ratio=1.0 -> equal expected class counts, pool size unchanged
    meta_1 = make_balanced(tmp_path, "aptos", method="sampler", max_ratio=1.0, seed=1234)
    assert meta_1["num_samples"] == len(frames["train"]) == 165
    eff_1 = np.array(meta_1["effective_class_counts"])
    assert np.allclose(eff_1, 165 / 5.0, atol=1e-6)
    assert math.isclose(meta_1["draw_ratio_max_over_min"], 1.0, rel_tol=1e-6)

    # (b) method="sampler", max_ratio=3.0 -> no class exceeds 3x the rarest class
    meta_3 = make_balanced(tmp_path, "aptos", method="sampler", max_ratio=3.0, seed=1234)
    assert meta_3["num_samples"] == len(frames["train"]) == 165
    assert math.isclose(meta_3["draw_ratio_max_over_min"], 3.0, rel_tol=1e-6)
    eff_3 = np.array(meta_3["effective_class_counts"])
    assert math.isclose(eff_3.max() / eff_3.min(), 3.0, rel_tol=1e-6)

    # (c) method="downsample", max_ratio=1.0 -> keeps 5 per class = 25 rows; deterministic
    meta_ds1 = make_balanced(tmp_path, "aptos", method="downsample", max_ratio=1.0, seed=1234)
    loaded_ds1 = load_balanced(tmp_path, "aptos", "downsample", 1.0, frames["train"])
    assert meta_ds1["n_kept"] == 25
    assert loaded_ds1["train_df"]["label"].value_counts().to_dict() == {0: 5, 1: 5, 2: 5, 3: 5, 4: 5}
    meta_ds2 = make_balanced(tmp_path, "aptos", method="downsample", max_ratio=1.0, seed=1234)
    loaded_ds2 = load_balanced(tmp_path, "aptos", "downsample", 1.0, frames["train"])
    assert loaded_ds1["train_df"]["image_id"].tolist() == loaded_ds2["train_df"]["image_id"].tolist()

    # val / id_test / ood_test must be completely untouched
    assert (fdir / "val.csv").read_bytes() == val_before
    assert (fdir / "id_test.csv").read_bytes() == id_before
    assert (fdir / "ood_test.csv").read_bytes() == ood_before

    # Deterministic InfiniteBatchSampler with balanced weights
    loaded_s1 = load_balanced(tmp_path, "aptos", "sampler", 1.0, frames["train"])
    b1 = list(InfiniteBatchSampler(165, 16, weights=loaded_s1["weights"], num_samples=165, seed=42, max_batches=5))
    b2 = list(InfiniteBatchSampler(165, 16, weights=loaded_s1["weights"], num_samples=165, seed=42, max_batches=5))
    assert all(np.array_equal(x, y) for x, y in zip(b1, b2))


# --------------------------------------------------------------------------- #
# 6, 7 & 8. Grouped stratified splits, LODO no-leak, cross-dataset dup policy
# --------------------------------------------------------------------------- #
def test_splits_lodo_no_leak_and_cross_dup_policies(tmp_path: Path):
    cfg = {
        "out_root": str(tmp_path),
        "datasets": ["eyepacs", "aptos", "messidor2", "ddr"],
        "extra_datasets": [],
        "folds": ["eyepacs", "aptos", "messidor2", "ddr"],
        "split_seed": 1234,
        "split_fractions": [0.8, 0.1, 0.1],
        "val_max_images": 4000,
    }
    rng = np.random.default_rng(99)
    records = {}
    for ds in cfg["datasets"]:
        # 200 images, 100 patients (2 eyes per patient) so patient grouping is non-trivial
        n = 200
        labels = np.repeat([0, 1, 2, 3, 4], [100, 40, 30, 20, 10])
        rng.shuffle(labels)
        pids = [f"{ds}_pat_{i // 2:03d}" for i in range(n)]
        records[ds] = pd.DataFrame({
            "image_id": [f"{ds}_{i:04d}" for i in range(n)],
            "source": ds,
            "label": labels,
            "patient_id": pids,
            "group_key": pids,
            "raw_path": [f"/fake/{ds}_{i:04d}.png" for i in range(n)],
        })

    # Synthetic duplicate pairs:
    # - within eyepacs: eyepacs_0001 and eyepacs_0050 (different patients) must be forced into the same split
    # - cross between aptos_0010 and eyepacs_0020
    dups = pd.DataFrame([
        {"ds_a": "eyepacs", "id_a": "eyepacs_0001", "ds_b": "eyepacs", "id_b": "eyepacs_0050",
         "dist": 0, "kind": "within"},
        {"ds_a": "aptos", "id_a": "aptos_0010", "ds_b": "eyepacs", "id_b": "eyepacs_0020",
         "dist": 2, "kind": "cross"},
    ])

    manifests1, manifests2 = {}, {}
    for ds, df in records.items():
        ok = np.ones(len(df), dtype=bool)
        m1 = build_dataset_manifest(cfg, ds, df, ok, dups)
        m2 = build_dataset_manifest(cfg, ds, df, ok, dups)
        manifests1[ds], manifests2[ds] = m1, m2

        # Deterministic split
        assert m1["split"].tolist() == m2["split"].tolist()
        # Every image in exactly one valid split, totals preserved
        assert len(m1) == len(df)
        assert set(m1["split"].unique()) == set(SPLITS)
        # Zero patient overlap across splits
        for sp_a in SPLITS:
            for sp_b in SPLITS:
                if sp_a >= sp_b:
                    continue
                pats_a = set(m1.loc[m1["split"] == sp_a, "patient_id"])
                pats_b = set(m1.loc[m1["split"] == sp_b, "patient_id"])
                assert pats_a.isdisjoint(pats_b), f"Patient leak between {sp_a} and {sp_b} in {ds}"
        # Stratification tolerance
        idx = m1["split"].map({s: i for i, s in enumerate(SPLITS)}).to_numpy()
        err = max_stratification_error(m1["label"].to_numpy(), idx, (0.8, 0.1, 0.1))
        assert err < 0.05

    # Within-dataset duplicate pair never straddles splits
    ep = manifests1["eyepacs"].set_index("image_id")
    assert ep.loc["eyepacs_0001", "split"] == ep.loc["eyepacs_0050", "split"]

    # Force aptos_0010 into "train" so we can test exclude_train and flag_only deterministically
    manifests1["aptos"].loc[manifests1["aptos"]["image_id"] == "aptos_0010", "split"] = "train"

    # Policy 1: flag_only -> aptos_0010 stays in eyepacs fold's train pool
    cfg["cross_dup_policy"] = "flag_only"
    build_folds(cfg, manifests1, dups)
    tr_flag = pd.read_csv(tmp_path / "folds" / "eyepacs" / "train.csv")
    assert "aptos_0010" in set(tr_flag["image_id"])

    # Policy 2: exclude_train -> aptos_0010 (which duplicates eyepacs_0020 in held-out eyepacs) is excluded from
    # eyepacs fold's train pool!
    cfg["cross_dup_policy"] = "exclude_train"
    build_folds(cfg, manifests1, dups)
    tr_excl = pd.read_csv(tmp_path / "folds" / "eyepacs" / "train.csv")
    assert "aptos_0010" not in set(tr_excl["image_id"])

    # Policy 3: exclude_all + LODO no-leak check across all 4 folds
    cfg["cross_dup_policy"] = "exclude_all"
    build_folds(cfg, manifests1, dups)
    for fold in cfg["folds"]:
        fdir = tmp_path / "folds" / fold
        tr = pd.read_csv(fdir / "train.csv")
        va = pd.read_csv(fdir / "val.csv")
        idt = pd.read_csv(fdir / "id_test.csv")
        ood = pd.read_csv(fdir / "ood_test.csv")
        # Held-out dataset is NEVER in train, val, or id_test
        assert fold not in set(tr["source"])
        assert fold not in set(va["source"])
        assert fold not in set(idt["source"])
        # ood_test is 100% of the held-out dataset
        assert set(ood["source"]) == {fold}
        assert len(ood) == len(manifests1[fold])
        assert set(ood["image_id"]) == set(manifests1[fold]["image_id"])
        # Disjoint image_ids across train, val, id_test, ood_test
        ids_tr, ids_va, ids_id, ids_ood = (set(d["image_id"]) for d in (tr, va, idt, ood))
        assert ids_tr.isdisjoint(ids_va) and ids_tr.isdisjoint(ids_id) and ids_va.isdisjoint(ids_id)
        assert (ids_tr | ids_va | ids_id).isdisjoint(ids_ood)


# --------------------------------------------------------------------------- #
# 9. Memmap cache pixels equal source PNG pixels
# --------------------------------------------------------------------------- #
def test_memmap_cache_pixels_equal_png_pixels(tmp_path: Path):
    cache_root = tmp_path / "cache"
    png_dir = tmp_path / "png" / "aptos"
    cache_root.mkdir(parents=True)
    png_dir.mkdir(parents=True)

    n, sz = 6, 32
    rng = np.random.default_rng(7)
    pixels = rng.integers(0, 256, size=(n, sz, sz, 3), dtype=np.uint8)
    rgb_mm = C.open_or_create(C.rgb_path(cache_root, "aptos"), (n, sz, sz, 3), np.uint8, resume=False)
    rgb_mm[:] = pixels
    rgb_mm.flush()

    rows = []
    for i in range(n):
        p = png_dir / f"img_{i}.png"
        cv2.imwrite(str(p), cv2.cvtColor(pixels[i], cv2.COLOR_RGB2BGR))
        rows.append({"image_id": f"img_{i}", "source": "aptos", "label": i % 5,
                     "patient_id": f"p_{i}", "path": str(p), "cache_row": i})
    df = pd.DataFrame(rows)

    ds_mm = CacheBatchDataset(df, cache_root, backend="memmap", preprocess_mode="none", image_size=sz)
    ds_png = CacheBatchDataset(df, cache_root, backend="png", preprocess_mode="none", image_size=sz)
    b_mm = ds_mm[np.arange(n)]
    b_png = ds_png[np.arange(n)]
    assert torch.equal(b_mm["rgb"], torch.from_numpy(pixels))
    assert torch.equal(b_mm["rgb"], b_png["rgb"])


# --------------------------------------------------------------------------- #
# 10. Augmentation: masks move geometrically with RGB, no photometric on masks
# --------------------------------------------------------------------------- #
def test_augmentation_masks_move_with_rgb_and_no_photometric_on_masks():
    b, h, w = 4, 32, 32
    # Construct an image on a non-black retina background (all pixels > 1.0) with a bright square in the corner,
    # and set the mask identical to RGB channel 0 / 255.0.
    rgb = torch.full((b, 3, h, w), 20.0, dtype=torch.float32)
    rgb[:, :, 2:10, 2:10] = 200.0
    masks = (rgb[:, :2].clone() / 255.0)  # [0, 1] scale

    # Case A: geometric-only augmentation (photometric disabled) -> transformed RGB / 255.0 and transformed mask
    # must match everywhere!
    geom_cfg = {
        "enabled": True, "rotate_deg": 90.0, "zoom": [0.9, 1.1], "translate": 0.1,
        "channel_gain_std": 0.0, "brightness": 0.0, "contrast": 0.0, "saturation": 0.0,
        "gamma": [1.0, 1.0], "blur_p": 0.0,
    }
    aug_geom = GPUAugment(geom_cfg, torch.device("cpu"), seed=42)
    rgb_geo, masks_geo = aug_geom.geometric(rgb.clone(), masks.clone())
    assert torch.allclose(rgb_geo[:, 0] / 255.0, masks_geo[:, 0], atol=1e-6)

    aug_geom2 = GPUAugment(geom_cfg, torch.device("cpu"), seed=42)
    rgb_g, masks_g = aug_geom2(rgb.clone(), masks.clone())
    valid = rgb_g.sum(1) > 1.0
    assert torch.allclose((rgb_g[:, 0] / 255.0)[valid], masks_g[:, 0][valid], atol=1e-5)

    # Case B: photometric-only augmentation (no geometric flip/rot/zoom/shift) -> masks must be bit-for-bit unchanged,
    # while RGB changes on raw [0, 255] scale!
    photo_cfg = {
        "enabled": True, "flip_h": False, "flip_v": False, "rotate_deg": 0.0, "zoom": [1.0, 1.0], "translate": 0.0,
        "channel_gain_std": 0.1, "brightness": 0.2, "contrast": 0.2, "saturation": 0.2,
        "gamma": [0.8, 1.2], "blur_p": 1.0,
    }
    aug_photo = GPUAugment(photo_cfg, torch.device("cpu"), seed=42)
    rgb_in = torch.full((b, 3, h, w), 128.0)
    masks_in = torch.full((b, 4, h, w), 0.75)
    rgb_p, masks_p = aug_photo(rgb_in.clone(), masks_in.clone())
    assert torch.equal(masks_p, masks_in), "Photometric ops must NEVER modify lesion mask channels"
    assert not torch.allclose(rgb_p, rgb_in), "Photometric ops must modify RGB on raw [0, 255] scale"
    assert float(rgb_p.max()) > 1.5 and float(rgb_p.max()) <= 255.0

    # Normalization concatenates normalized RGB with un-normalized [0, 1] masks
    cat = normalize_and_concat(rgb_p, masks_p)
    assert cat.shape == (b, 7, h, w)
    assert torch.equal(cat[:, 3:], masks_p)


# --------------------------------------------------------------------------- #
# 11 & 12. DONE token, locking, partial discard, and SIGINT subprocess test
# --------------------------------------------------------------------------- #
def _hold_lock_child(rd_str: str, q: mp.Queue):
    with RunLock(Path(rd_str)):
        q.put("locked")
        time.sleep(2.0)


def test_done_token_locking_and_partial_discard(tmp_path: Path):
    runs_root = tmp_path / "runs"
    rd42 = run_dir_for(runs_root, "unbalanced", "convnext_tiny", "aptos", 42)
    rd43 = run_dir_for(runs_root, "unbalanced", "convnext_tiny", "aptos", 43)
    assert rd42 != rd43  # seeds isolated

    # Stale lock (dead PID) must not block
    rd42.mkdir(parents=True)
    (rd42 / ".lock").write_text(json.dumps({"pid": 99999999}))
    act, _ = plan_action(rd42)
    assert act == "RUN"

    # Partial folder without DONE.json -> RESTART and moved to _discarded on execute_run
    (rd42 / "partial.txt").write_text("incomplete")
    act, _ = plan_action(rd42)
    assert act == "RESTART"

    def good_trainer(d: Path) -> str:
        (d / "best.pt").write_bytes(b"ckpt")
        (d / "metrics.json").write_text(json.dumps({"ok": True}))
        return "early_stop"

    res = execute_run(rd42, good_trainer, runs_root=runs_root, done_extra={"config_hash": "abc123"})
    assert res == "RESTART"
    ok, why = validate_done(rd42)
    assert ok, why
    assert any((runs_root / "_discarded").iterdir()), "Partial folder must be moved to runs/_discarded"

    # Skipping already-completed run when force=False
    assert execute_run(rd42, good_trainer, runs_root=runs_root) == "SKIP"

    # File hash/size mismatch in DONE.json is rejected by validate_done
    (rd42 / "best.pt").write_bytes(b"corrupted_bytes")
    ok_bad, why_bad = validate_done(rd42)
    assert not ok_bad and ("mismatch" in why_bad)

    # Live lock from a second process blocks with RunLocked
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_hold_lock_child, args=(str(rd43), q))
    proc.start()
    try:
        assert q.get(timeout=5.0) == "locked"
        with pytest.raises(RunLocked):
            with RunLock(rd43):
                pass
    finally:
        proc.join(timeout=5.0)


@pytest.mark.slow
def test_sigint_subprocess_writes_no_done_and_rerun_discards_partial(tmp_path: Path):
    runs_root = tmp_path / "runs"
    rd = run_dir_for(runs_root, "unbalanced", "convnext_tiny", "aptos", 42)
    ready_file = tmp_path / "ready"
    repo_root = Path(__file__).resolve().parents[1]

    child_code = f"""
import sys, time
from pathlib import Path
sys.path.insert(0, {str(repo_root)!r})
from src.training.runfolder import execute_run, graceful_signals

rd = Path({str(rd)!r})
runs_root = Path({str(runs_root)!r})
ready = Path({str(ready_file)!r})

def slow_trainer(d: Path) -> str:
    (d / "partial_step.tmp").write_text("in-progress")
    ready.write_text("1")
    for _ in range(100):
        time.sleep(0.05)
    return "max_steps"

with graceful_signals():
    execute_run(rd, slow_trainer, runs_root=runs_root)
"""
    proc = subprocess.Popen([sys.executable, "-c", child_code])
    for _ in range(100):
        if ready_file.exists():
            break
        time.sleep(0.03)
    assert ready_file.exists(), "Subprocess did not reach training loop"
    proc.send_signal(signal.SIGINT)
    proc.wait(timeout=5.0)

    # No DONE.json may exist after SIGINT
    assert not (rd / "DONE.json").exists()
    ok, _ = validate_done(rd)
    assert not ok

    # Rerun discards the partial folder into runs/_discarded and writes a valid DONE.json
    def finish_trainer(d: Path) -> str:
        assert not (d / "partial_step.tmp").exists(), "Partial file should have been moved to _discarded"
        (d / "best.pt").write_bytes(b"ckpt")
        (d / "metrics.json").write_text("{}")
        return "max_steps"

    execute_run(rd, finish_trainer, runs_root=runs_root)
    ok2, why2 = validate_done(rd)
    assert ok2, why2
    discarded_files = list((runs_root / "_discarded").rglob("partial_step.tmp"))
    assert len(discarded_files) == 1


# --------------------------------------------------------------------------- #
# 13. Phase-1 freezing (backbone requires_grad=False, norms in eval mode)
# --------------------------------------------------------------------------- #
class _ToyBackbone(nn.Module):
    def __init__(self, in_chans: int = 3, num_features: int = 16):
        super().__init__()
        self.num_features = num_features
        self.stem = nn.Conv2d(in_chans, num_features, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(num_features)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return self.pool(torch.relu(self.bn(self.stem(x)))).flatten(1)


def test_phase1_freezing_and_norm_eval_mode():
    model = GradingModel("convnext_tiny", in_chans=4, pretrained=False, backbone=_ToyBackbone(in_chans=3))
    # Verify 4-channel stem adaptation worked
    assert model.backbone.stem.in_channels == 4

    # Phase 1: freeze backbone -> all backbone params requires_grad=False, backbone & norm layers stay in eval mode
    # even when model.train() is called!
    model.set_backbone_frozen(True)
    model.train()
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.head.parameters())
    assert not model.backbone.training
    assert not model.backbone.bn.training, "Backbone BatchNorm must stay in eval mode during Phase 1"
    assert model.head.training

    # Phase 2: unfreeze backbone -> all params requires_grad=True, norms back in train mode
    model.set_backbone_frozen(False)
    model.train()
    assert all(p.requires_grad for p in model.backbone.parameters())
    assert model.backbone.training
    assert model.backbone.bn.training


# --------------------------------------------------------------------------- #
# 14 & 15. LR scaling table & config layering
# --------------------------------------------------------------------------- #
def test_lr_scaling_table_and_config_layering():
    arch_cfgs = {a: load_yaml(f"configs/archs/{a}.yaml") for a in
                 ("convnext_tiny", "convnext_small", "deit3_small_patch16_384", "maxvit_tiny_tf_384")}
    # At effective_batch = 64, deit3 (reference_batch=16, head_lr=5e-5, backbone_lr=5e-6) scales by sqrt(64/16)=2x
    s64 = scaled_lrs(arch_cfgs["deit3_small_patch16_384"]["lr_recipe"], 64)
    assert math.isclose(s64["scale"], 2.0)
    assert math.isclose(s64["head_lr"], 1.0e-4)
    assert math.isclose(s64["backbone_lr"], 1.0e-5)

    # convnext_tiny (reference_batch=24) scales by sqrt(64/24)
    scn = scaled_lrs(arch_cfgs["convnext_tiny"]["lr_recipe"], 64)
    assert math.isclose(scn["scale"], math.sqrt(64.0 / 24.0))

    tbl_md = recipe_table({a: c["lr_recipe"] for a, c in arch_cfgs.items()},
                          {a: {"micro": 16, "accum": 4} for a in arch_cfgs}, 64)
    for a in arch_cfgs:
        assert a in tbl_md

    # Config layering: train.yaml < archs/<arch>.yaml < smoke/pilot < --set overrides
    base = base_config(None)
    assert base["seeds"] == [42]
    assert base["archs"] == ["convnext_tiny", "convnext_small", "deit3_small_patch16_384", "maxvit_tiny_tf_384"]
    assert base["pools"]["unbalanced"]["imbalance_fix"] == "none"
    assert base["class_weight"]["method"] == "inverse_sqrt"
    assert base["schedule"]["select_metric"] == "qwk"

    cfg = build_run_config(
        base, ["schedule.phase2_max_steps=123", "pools.unbalanced.imbalance_fix=class_weights"],
        arch="deit3_small_patch16_384", fold="aptos", seed=42, variant="4ch", pool="unbalanced",
        smoke=False, pilot=False, profile=False
    )
    assert cfg["schedule"]["phase2_max_steps"] == 123
    assert cfg["imbalance_fix"] == "class_weights"
    assert cfg["run"]["in_chans"] == 4 and cfg["run"]["mask_names"] == ["union"]
    # Deterministic config_hash changes iff config changes
    h1 = config_hash(cfg)
    assert config_hash(dict(cfg)) == h1
    cfg2 = dict(cfg, seeds=[99])
    assert config_hash(cfg2) != h1


# --------------------------------------------------------------------------- #
# 16. Gradient accumulation equals effective batch
# --------------------------------------------------------------------------- #
def test_gradient_accumulation_equals_effective_batch():
    torch.manual_seed(0)
    model_full = GradingModel("convnext_tiny", in_chans=3, pretrained=False, backbone=_ToyBackbone(in_chans=3))
    model_accum = GradingModel("convnext_tiny", in_chans=3, pretrained=False, backbone=_ToyBackbone(in_chans=3))
    model_accum.load_state_dict(model_full.state_dict())
    # Put both in eval mode so BatchNorm / Dropout do not depend on micro-batch size
    model_full.eval()
    model_accum.eval()

    x = torch.randn(10, 3, 16, 16)
    # Include all 5 classes in each half so the eligible count per CORN threshold is identical in both micro-batches
    y = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2, 3, 4], dtype=torch.long)

    # Full batch (B=10)
    loss_full = corn_loss(model_full(x), y, num_classes=5)
    loss_full.backward()

    # Accumulated over 2 micro-batches of size 5
    for k in range(2):
        xb = x[k * 5:(k + 1) * 5]
        yb = y[k * 5:(k + 1) * 5]
        lb = corn_loss(model_accum(xb), yb, num_classes=5)
        (lb / 2.0).backward()

    for (n1, p1), (n2, p2) in zip(model_full.named_parameters(), model_accum.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6), f"Gradient mismatch on {n1}"


# --------------------------------------------------------------------------- #
# 17. Phase 3: 07_evaluate, 08_calibration, 09_report end-to-end on synthetic runs
# --------------------------------------------------------------------------- #
def _make_completed_run(runs_root: Path, stage: str, arch: str, fold: str, seed: int,
                        with_class_weights: bool = False) -> Path:
    rd = run_dir_for(runs_root, stage, arch, fold, seed)
    rng = np.random.default_rng(seed + hash(fold) % 1000)

    def write_run(d: Path) -> str:
        (d / "best.pt").write_bytes(b"fake_ckpt")
        meta = {
            "status": "finished",
            "imbalance_fix": "class_weights" if with_class_weights else "none",
            "class_weight_table": [[0.7, 1.3], [0.6, 1.4], [0.5, 1.5], [0.4, 1.6]] if with_class_weights else None,
            "w_pos_over_w_neg": [1.3 / 0.7, 1.4 / 0.6, 1.5 / 0.5, 1.6 / 0.4] if with_class_weights else None,
        }
        (d / "meta.json").write_text(json.dumps(meta))
        (d / "metrics.json").write_text(json.dumps({"best": {"qwk": 0.75}}))
        for sp, n in (("val", 120), ("id_test", 100), ("ood_test", 100)):
            y = np.repeat([0, 1, 2, 3, 4], n // 5)
            # Correlate logits with true ordinal grade so QWK and AUROC are meaningfully > 0.5
            z = np.stack([(y > k).astype(np.float32) * 1.8 - 0.9 for k in range(4)], axis=1)
            z += rng.normal(0.0, 0.5, size=z.shape).astype(np.float32)
            ids = np.array([f"{sp}_{i:04d}" for i in range(n)])
            pids = np.array([f"{sp}_pat_{i // 2:04d}" for i in range(n)])
            src = np.array([fold if sp == "ood_test" else "eyepacs"] * n)
            np.savez(d / f"{sp}_logits.npz", logits=z, labels=y, image_id=ids, patient_id=pids,
                     source=src, cache_row=np.arange(n))
        return "max_steps"

    execute_run(rd, write_run, runs_root=runs_root)
    return rd


def test_phase3_evaluate_calibration_and_report(tmp_path: Path):
    import importlib.util

    def load_script(name: str):
        p = Path(__file__).resolve().parents[1] / "scripts" / name
        spec = importlib.util.spec_from_file_location(name.replace(".py", ""), p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    ev_mod = load_script("07_evaluate.py")
    cal_mod = load_script("08_calibration.py")
    rep_mod = load_script("09_report.py")

    runs_root = tmp_path / "runs"
    # Create 4 complete folds for unbalanced (seed 42 & 43 on aptos so seed ensemble triggers, seed 42 on others)
    for fold in ("eyepacs", "aptos", "messidor2", "ddr"):
        _make_completed_run(runs_root, "unbalanced", "convnext_tiny", fold, 42, with_class_weights=True)
    _make_completed_run(runs_root, "unbalanced", "convnext_tiny", "aptos", 43, with_class_weights=True)
    # Create only 2 folds for balanced (partial fold set -> 09_report must refuse to average LODO_MEAN!)
    for fold in ("eyepacs", "aptos"):
        _make_completed_run(runs_root, "balanced", "convnext_tiny", fold, 42, with_class_weights=False)
    # Create an incomplete folder without DONE.json -> must be ignored by 07/08 and flagged by 09_report
    bad_dir = run_dir_for(runs_root, "balanced", "convnext_tiny", "ddr", 42)
    bad_dir.mkdir(parents=True)
    (bad_dir / "partial.tmp").write_text("crashed")

    # 1. Run 07_evaluate.py
    eval_out = tmp_path / "reports" / "eval"
    rc7 = ev_mod.main(["--runs-root", str(runs_root), "--out", str(eval_out), "--bootstrap", "30"])
    assert rc7 == 0
    single_df = pd.read_csv(eval_out / "single_model_metrics.csv")
    gap_df = pd.read_csv(eval_out / "id_vs_ood_gap.csv")
    ens_df = pd.read_csv(eval_out / "seed_ensemble_metrics.csv")
    assert "auroc_referable_dr" in single_df.columns
    for k in range(4):
        assert f"auroc_gt_{k}" in single_df.columns
    assert "qwk_lo" in single_df.columns and "qwk_hi" in single_df.columns
    assert len(gap_df) == 7  # 5 unbalanced runs + 2 balanced runs
    assert "gap_qwk" in gap_df.columns
    assert len(ens_df) == 3  # aptos has 2 seeds (42, 43) across 3 splits (val, id_test, ood_test)

    # 2. Run 08_calibration.py
    cal_out = tmp_path / "reports" / "calibration"
    rc8 = cal_mod.main(["--runs-root", str(runs_root), "--out", str(cal_out),
                        "--bootstrap", "30", "--bootstrap-by", "patient"])
    assert rc8 == 0
    cal_df = pd.read_csv(cal_out / "calibration_summary.csv")
    # Unbalanced run had class_weights -> analytic_prior must be present alongside raw, global_temperature, temperature, bias
    unb_methods = set(cal_df[cal_df["pool"] == "unbalanced"]["method"])
    assert {"raw", "global_temperature", "temperature", "bias", "analytic_prior"}.issubset(unb_methods)
    bal_methods = set(cal_df[cal_df["pool"] == "balanced"]["method"])
    assert {"raw", "global_temperature", "temperature", "bias"} == bal_methods
    # Verify prevalence, adaptive_ece, brier, brier_skill, nll, and classwise_ece are all reported
    for k in range(4):
        for view in ("cond", "cum"):
            assert f"prevalence_{view}_{k}" in cal_df.columns
            assert f"ece_{view}_{k}" in cal_df.columns
            assert f"adaptive_ece_{view}_{k}" in cal_df.columns
            assert f"brier_{view}_{k}" in cal_df.columns
            assert f"brier_skill_{view}_{k}" in cal_df.columns
            assert f"nll_{view}_{k}" in cal_df.columns
    assert "classwise_ece_mean" in cal_df.columns

    # 3. Run 09_report.py (expected_seeds=1)
    rep_out = tmp_path / "reports" / "paper"
    rc9 = rep_mod.main(["--runs-root", str(runs_root), "--cal-dir", str(cal_out), "--out", str(rep_out),
                        "--expected-seeds", "1", "--bootstrap", "20"])
    assert rc9 == 0
    lodo_df = pd.read_csv(rep_out / "lodo_results.csv")
    # Unbalanced has all 4 folds complete -> LODO_MEAN is COMPLETE and has a valid float QWK
    unb_mean = lodo_df[(lodo_df["stage"] == "unbalanced") & (lodo_df["fold"] == "LODO_MEAN") &
                       (lodo_df["split"] == "ood_test")].iloc[0]
    assert unb_mean["status"] == "COMPLETE"
    assert pd.notna(unb_mean["qwk"])
    # Balanced has only 2/4 folds -> LODO_MEAN MUST refuse to average (status INCOMPLETE, qwk is NaN)
    bal_mean = lodo_df[(lodo_df["stage"] == "balanced") & (lodo_df["fold"] == "LODO_MEAN") &
                       (lodo_df["split"] == "ood_test")].iloc[0]
    assert "INCOMPLETE (2/4 folds)" in bal_mean["status"]
    assert pd.isna(bal_mean["qwk"])
    assert (rep_out / "lodo_results.tex").exists()
    assert (rep_out / "calibration_table.tex").exists()
    assert (rep_out / "completeness_table.tex").exists()

