"""Segmentation training data: FGADR Seg-set + IDRiD part A ONLY (DDR is NOT used).

Geometry is the SAME neutral crop + pad + resize used for the grading cache
(``src.data.imaging.crop_square_resize``): the retina bbox is detected on the IMAGE and the identical bbox is
applied to every lesion mask, so a mask predicted on a cached grading image lines up with what the segmenter saw
in training. Masks are resized with INTER_AREA and binarised with ``> 0`` (keeps tiny microaneurysms; same
operator for train and eval targets, so Dice is self-consistent).

Online segmenter-only input enhancement (``seg.input_enhance``):
  * ``none``        : neutral cropped RGB as-is
  * ``green_clahe`` : CLAHE on the green channel only (clipLimit=2.0, tileGridSize=(8, 8))

Heads (channel order everywhere): MA, HE, EX, SE, UNION  (UNION = OR of the four).

Splits (seeded, ``seg.split_seed``):
  FGADR  1842 images, ships no split -> grouped/stratified 80/10/10 by the image-level grade
  IDRiD  official train (54) -> train/val by ``idrid_val_frac``; official test (27) -> test
IRMA / Neovascularisation masks of FGADR are not binary lesion masks and are not used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from src.data.imaging import clahe_green_rgb, crop_square_resize
from src.data.registry import read_csv_rows
from src.data.splits import dataset_rng, grouped_stratified_split

LESIONS = ("MA", "HE", "EX", "SE")
HEAD_NAMES = LESIONS + ("UNION",)
MASK_CACHE_NAMES = ("ma", "he", "ex", "se", "union")          # cache/masks/<tag>/<ds>_<name>.npy
SEG_DATASETS = ("fgadr", "idrid")
INPUT_ENHANCE_MODES = ("none", "green_clahe")

FGADR_MASK_DIRS = {"MA": "Microaneurysms_Masks", "HE": "Hemohedge_Masks",
                   "EX": "HardExudate_Masks", "SE": "SoftExudate_Masks"}
IDRID_FOLDERS = {"MA": "1. Microaneurysms", "HE": "2. Haemorrhages", "EX": "3. Hard Exudates", "SE": "4. Soft Exudates"}


@dataclass
class SegSample:
    image_path: str
    stem: str
    source: str                       # "fgadr" | "idrid"
    split: str = "train"              # train | val | test
    masks: dict[str, str] = field(default_factory=dict)   # lesion -> path (missing key == empty mask)


def validate_seg_datasets(datasets: Sequence[str]) -> list[str]:
    ds_list = [str(d) for d in datasets]
    if not ds_list:
        raise ValueError("seg.datasets must not be empty")
    bad = [d for d in ds_list if d not in SEG_DATASETS]
    if bad:
        raise ValueError(
            f"seg.datasets may only contain {SEG_DATASETS} (DDR is forbidden to prevent LODO leakage); got {ds_list!r}"
        )
    return ds_list


def enhance_seg_rgb(rgb_u8: np.ndarray, mode: str = "green_clahe") -> np.ndarray:
    """Apply segmenter-only online enhancement to a single uint8 RGB image (H, W, 3)."""
    if mode == "none":
        return rgb_u8
    if mode == "green_clahe":
        return clahe_green_rgb(rgb_u8, clip_limit=2.0, tiles=8)
    raise ValueError(f"seg.input_enhance must be one of {INPUT_ENHANCE_MODES}, got {mode!r}")


def enhance_seg_rgb_batch(rgb_batch_u8: np.ndarray, mode: str = "green_clahe") -> np.ndarray:
    """Apply segmenter-only online enhancement to a batch of uint8 RGB images (B, H, W, 3)."""
    if mode == "none":
        return np.asarray(rgb_batch_u8)
    if mode == "green_clahe":
        arr = np.asarray(rgb_batch_u8)
        return np.stack([clahe_green_rgb(arr[i], clip_limit=2.0, tiles=8) for i in range(len(arr))], axis=0)
    raise ValueError(f"seg.input_enhance must be one of {INPUT_ENHANCE_MODES}, got {mode!r}")


def collect_fgadr(raw_root: str) -> list[tuple[SegSample, int]]:
    root = Path(raw_root) / "FGADR-Seg-set_Release" / "Seg-set"
    grades = {}
    for r in read_csv_rows(root / "DR_Seg_Grading_Label.csv"):
        if len(r) >= 2 and r[1].isdigit():
            grades[Path(r[0]).stem] = int(r[1])
    out = []
    for p in sorted((root / "Original_Images").glob("*.png")):
        masks = {les: str(root / d / f"{p.stem}.png") for les, d in FGADR_MASK_DIRS.items()
                 if (root / d / f"{p.stem}.png").exists()}
        if len(masks) == len(LESIONS):
            out.append((SegSample(str(p), p.stem, "fgadr", "train", masks), grades.get(p.stem, 0)))
    if not out:
        raise RuntimeError(f"no FGADR samples under {root}")
    return out


def collect_idrid(raw_root: str) -> list[SegSample]:
    base = Path(raw_root) / "A. Segmentation"
    out = []
    for split, folder in (("train", "a. Training Set"), ("test", "b. Testing Set")):
        img_dir = base / "1. Original Images" / folder
        gt = base / "2. All Segmentation Groundtruths" / folder
        for p in sorted(img_dir.glob("*.jpg")):
            masks = {les: str(gt / IDRID_FOLDERS[les] / f"{p.stem}_{les}.tif") for les in LESIONS
                     if (gt / IDRID_FOLDERS[les] / f"{p.stem}_{les}.tif").exists()}
            if masks:        # IDRiD omits a file when a lesion type has zero pixels -> missing == empty mask
                out.append(SegSample(str(p), p.stem, "idrid", split, masks))
    return out


def make_splits(raw_root: str, split_seed: int, fgadr_fractions=(0.8, 0.1, 0.1),
                idrid_val_frac: float = 0.15,
                datasets: Sequence[str] = SEG_DATASETS) -> dict[str, list[SegSample]]:
    ds_list = validate_seg_datasets(datasets)
    names = ("train", "val", "test")
    out: dict[str, list[SegSample]] = {n: [] for n in names}
    if "fgadr" in ds_list:
        fg = collect_fgadr(raw_root)
        labels = np.array([g for _, g in fg])
        idx = grouped_stratified_split(labels, np.arange(len(fg)).astype(str), fgadr_fractions,
                                       dataset_rng(split_seed, "seg_fgadr"), num_classes=5)
        for (s, _), i in zip(fg, idx):
            s.split = names[i]
            out[s.split].append(s)
    if "idrid" in ds_list:
        idr = collect_idrid(raw_root)
        rng = dataset_rng(split_seed, "seg_idrid")
        tr = [s for s in idr if s.split == "train"]
        perm = rng.permutation(len(tr))
        n_val = max(1, int(round(len(tr) * idrid_val_frac)))
        for k, j in enumerate(perm):
            tr[j].split = "val" if k < n_val else "train"
        for s in idr:
            out[s.split].append(s)
    for n in names:
        out[n].sort(key=lambda s: (s.source, s.stem))
    return out


def load_sample(s: SegSample, size: int, thresh_ratio: float = 0.08, square_mode: str = "pad",
                input_enhance: str = "green_clahe"):
    """-> (rgb uint8 (S,S,3), targets uint8 (5,S,S) in {0,1} ordered MA,HE,EX,SE,UNION) or None if unreadable."""
    img = cv2.imread(s.image_path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    out, bbox = crop_square_resize(img, size, thresh_ratio, square_mode)
    rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    rgb = enhance_seg_rgb(rgb, input_enhance)
    tg = np.zeros((5, size, size), np.uint8)
    for k, les in enumerate(LESIONS):
        p = s.masks.get(les)
        if p is None:
            continue
        m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        if m.shape != img.shape[:2]:
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        mm, _ = crop_square_resize(m, size, thresh_ratio, square_mode, bbox=bbox, interpolation=cv2.INTER_AREA)
        tg[k] = (mm > 0).astype(np.uint8)
    tg[4] = tg[:4].max(0)
    return rgb, tg


def load_split(samples: list[SegSample], size: int, thresh_ratio: float, square_mode: str,
               input_enhance: str = "green_clahe"):
    imgs, tgts, srcs = [], [], []
    for s in samples:
        r = load_sample(s, size, thresh_ratio, square_mode, input_enhance=input_enhance)
        if r is None:
            continue
        imgs.append(r[0]); tgts.append(r[1]); srcs.append(s.source)
    return np.stack(imgs), np.stack(tgts), np.array(srcs)
