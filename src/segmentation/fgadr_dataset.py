"""FGADR-Seg-set loader and the unified per-lesion segmentation sample set.

FGADR (`data/FGADR-Seg-set_Release/Seg-set`) is the new, much larger
lesion-annotation source for this run:

    Original_Images/               1842 images, 1280x1280 RGB, <stem>.png
    Microaneurysms_Masks/          1842 masks, {0,255} RGB   -> MA
    Hemohedge_Masks/               1842 masks, {0,255} RGB   -> HE
    HardExudate_Masks/             1842 masks, {0,255} RGB   -> EX
    SoftExudate_Masks/             1842 masks, {0,255} RGB   -> SE
    IRMA_Masks/                     159 masks, NON-binary     -> EXCLUDED
    Neovascularization_Masks/       49 masks, NON-binary      -> EXCLUDED
    DR_Seg_Grading_Label.csv       1842 rows: <stem>,<grade 0-4>

Only the four binary lesion channels are used here (IRMA and
Neovascularization are intensity/structure masks, not binary lesion
labels, and cover only 159 / 49 of the 1842 images).

Geometry convention
-------------------
Everything downstream of the grader is 384x384, and
`src.segmentation.generate_masks.InferenceDataset` letterboxes
(longest side -> 384, pad to square with black).  We use the SAME
letterbox here for training so the segmenter sees exactly the geometry it
will be asked to predict at pool-generation time.  For FGADR (already
square) letterboxing is a pure downscale.

Mask downsampling uses ``INTER_AREA`` followed by a strict ``> 0``
threshold.  Compared with ``INTER_NEAREST`` this retains 13-21% more
positive pixels at 1280 -> 384 (measured over a 300-image sample), i.e. it
does not silently erase small microaneurysms, at a small cost in
dilation.  GT for evaluation is produced with the identical operator, so
Dice is self-consistent.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

LESION_TYPES = ("MA", "HE", "EX", "SE")

FGADR_SEG_ROOT = Path("data/FGADR-Seg-set_Release/Seg-set")
FGADR_IMG_DIR = FGADR_SEG_ROOT / "Original_Images"
FGADR_MASK_DIRS: dict[str, str] = {
    "MA": "Microaneurysms_Masks",
    "HE": "Hemohedge_Masks",
    "EX": "HardExudate_Masks",
    "SE": "SoftExudate_Masks",
}
# Intensity/structure masks — deliberately NOT part of the 4-channel delta.
FGADR_EXCLUDED_DIRS = ("IRMA_Masks", "Neovascularization_Masks")

IMG_SIZE = 384


@dataclass(frozen=True)
class SegSample:
    """One fundus image with its four per-lesion ground-truth masks.

    ``per_lesion_mask_paths`` keys are always a subset of LESION_TYPES.
    The union head target is computed in memory as OR of the four, so no
    on-disk union cache is needed.
    """
    image_path: str
    stem: str
    source: str           # "fgadr" | "ddr" | "idrid"
    split: str            # "train" | "test"
    per_lesion_mask_paths: dict[str, str] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# Geometry helpers (shared by train / eval so they cannot drift)
# ─────────────────────────────────────────────────────────────────────────────

def letterbox(img: np.ndarray, size: int = IMG_SIZE,
              interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Scale longest side to `size` and pad with black to size x size."""
    h, w = img.shape[:2]
    if h == size and w == size:
        return img
    scale = size / float(max(h, w))
    new_h, new_w = int(round(h * scale)), int(round(w * scale))
    img = cv2.resize(img, (new_w, new_h), interpolation=interpolation)
    pad_h, pad_w = size - new_h, size - new_w
    top, left = pad_h // 2, pad_w // 2
    bottom, right = pad_h - top, pad_w - left
    return cv2.copyMakeBorder(img, top, bottom, left, right,
                              borderType=cv2.BORDER_CONSTANT, value=0)


def resize_image(img: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    return letterbox(img, size, cv2.INTER_LINEAR)


def resize_mask(mask: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Letterbox + strict >0. See module docstring for the INTER_AREA choice."""
    return letterbox(mask, size, cv2.INTER_AREA)


# ─────────────────────────────────────────────────────────────────────────────
# FGADR
# ─────────────────────────────────────────────────────────────────────────────

def collect_fgadr_samples(holdout_frac: float = 0.1,
                          seed: int = 42) -> tuple[list[SegSample], list[SegSample]]:
    """Return (train, test) FGADR samples with a fixed stratified holdout.

    FGADR ships no segmentation train/test split, so we reserve
    `holdout_frac` of images as a held-out eval set, stratified by the
    image-level ICDR grade from DR_Seg_Grading_Label.csv (grades are
    unbalanced: {0:101, 1:212, 2:595, 3:647, 4:287}).
    """
    if not FGADR_IMG_DIR.is_dir():
        raise FileNotFoundError(f"FGADR not found at {FGADR_SEG_ROOT}")

    grades: dict[str, int] = {}
    csv_path = FGADR_SEG_ROOT / "DR_Seg_Grading_Label.csv"
    if csv_path.is_file():
        for line in csv_path.read_text().splitlines()[1:]:
            parts = line.strip().split(",")
            if len(parts) >= 2 and parts[1].strip().isdigit():
                grades[parts[0].strip()] = int(parts[1])

    mask_dirs = {les: FGADR_SEG_ROOT / d for les, d in FGADR_MASK_DIRS.items()}
    for les, d in mask_dirs.items():
        if not d.is_dir():
            raise FileNotFoundError(f"FGADR {les} masks not found at {d}")

    by_grade: dict[int, list[SegSample]] = {}
    for img_path in sorted(FGADR_IMG_DIR.glob("*.png")):
        stem = img_path.stem
        per_lesion = {}
        ok = True
        for les, d in mask_dirs.items():
            p = d / f"{stem}.png"
            if not p.exists():
                ok = False
                break
            per_lesion[les] = str(p)
        if not ok:
            continue
        g = grades.get(stem, -1)
        by_grade.setdefault(g, []).append(SegSample(
            image_path=str(img_path), stem=stem, source="fgadr",
            split="train", per_lesion_mask_paths=per_lesion,
        ))

    if not by_grade:
        raise RuntimeError(f"No FGADR samples found under {FGADR_IMG_DIR}")

    rng = np.random.default_rng(seed)
    train, test = [], []
    for g, samples in sorted(by_grade.items()):
        idx = np.arange(len(samples))
        rng.shuffle(idx)
        n_test = max(1, int(round(len(samples) * holdout_frac)))
        for i, pos in enumerate(idx):
            s = samples[pos]
            if i < n_test:
                test.append(SegSample(s.image_path, s.stem, s.source, "test",
                                      s.per_lesion_mask_paths))
            else:
                train.append(SegSample(s.image_path, s.stem, s.source, "train",
                                       s.per_lesion_mask_paths))
    train.sort(key=lambda s: s.stem)
    test.sort(key=lambda s: s.stem)
    return train, test


# ─────────────────────────────────────────────────────────────────────────────
# DDR / IDRiD (per-lesion paths only — no union file)
# ─────────────────────────────────────────────────────────────────────────────

def collect_ddr_samples() -> list[SegSample]:
    """DDR lesion_segmentation, all three splits, per-lesion mask paths.

    train (383) + valid (149) + test (225) = 757 images.
    """
    root = Path("data/raw/DDR-dataset/lesion_segmentation")
    if not root.is_dir():
        raise FileNotFoundError(f"DDR lesion segmentation not found at {root}")

    layout = {
        "train": (root / "train/image", root / "train/label", "train"),
        "valid": (root / "valid/image", root / "valid/segmentation label", "train"),
        "test":  (root / "test/image",  root / "test/label",  "test"),
    }
    out: list[SegSample] = []
    for _, (img_dir, lab_root, split) in layout.items():
        if not img_dir.is_dir():
            continue
        for img_path in sorted(img_dir.glob("*.jpg")):
            stem = img_path.stem
            per_lesion = {}
            for les in LESION_TYPES:
                p = lab_root / les / f"{stem}.tif"
                if p.exists():
                    per_lesion[les] = str(p)
            if len(per_lesion) == len(LESION_TYPES):
                out.append(SegSample(str(img_path), stem, "ddr", split, per_lesion))
    return out


def collect_idrid_samples() -> list[SegSample]:
    """IDRiD train (54) + test (27) images with per-lesion masks.

    IDRiD omits a ``<stem>_<lesion>.tif`` file when that image has zero
    pixels of that lesion type, so a missing file means *empty mask*, not
    *missing sample*.  Measured: train {4 lesions: 26, 3: 27, 2: 1},
    test {4: 14, 3: 13}.  We keep a sample if >=1 lesion mask exists and
    let :func:`load_pair` fill the absent ones with zeros.
    """
    folder = {"MA": "1. Microaneurysms", "HE": "2. Haemorrhages",
              "EX": "3. Hard Exudates", "SE": "4. Soft Exudates"}
    roots = [
        (Path("data/raw/A. Segmentation/1. Original Images/a. Training Set"),
         Path("data/raw/A. Segmentation/2. All Segmentation Groundtruths/a. Training Set"),
         "train"),
        (Path("data/raw/A. Segmentation/1. Original Images/b. Testing Set"),
         Path("data/raw/A. Segmentation/2. All Segmentation Groundtruths/b. Testing Set"),
         "test"),
    ]
    out: list[SegSample] = []
    for img_dir, lab_dir, split in roots:
        if not img_dir.is_dir():
            continue
        for img_path in sorted(img_dir.glob("*.jpg")):
            stem = img_path.stem
            per_lesion = {}
            for les in LESION_TYPES:
                p = lab_dir / folder[les] / f"{stem}_{les}.tif"
                if p.exists():
                    per_lesion[les] = str(p)
            if per_lesion:
                out.append(SegSample(str(img_path), stem, "idrid", split, per_lesion))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Unified sample set + batch loading
# ─────────────────────────────────────────────────────────────────────────────

def collect_seg_samples(holdout_frac: float = 0.1,
                        seed: int = 42,
                        include_fgadr: bool = True) -> dict[str, list[SegSample]]:
    """Build {"train": [...], "test": [...]} across FGADR + DDR + IDRiD.

    Splits that are held out for evaluation (never trained on):
      - DDR ``test`` split (225)
      - IDRiD ``test`` split (27)
      - FGADR stratified holdout (~184 with holdout_frac=0.1)

    Training pool with holdout_frac=0.1:
      FGADR 1658 + DDR 532 (train+valid) + IDRiD 54 = **2244**
    versus the August pool of 437 (DDR-train 383 + IDRiD-train 54).
    """
    train: list[SegSample] = []
    test: list[SegSample] = []

    ddr = collect_ddr_samples()
    train += [s for s in ddr if s.split == "train"]
    test += [s for s in ddr if s.split == "test"]

    idrid = collect_idrid_samples()
    train += [s for s in idrid if s.split == "train"]
    test += [s for s in idrid if s.split == "test"]

    if include_fgadr:
        fg_train, fg_test = collect_fgadr_samples(holdout_frac=holdout_frac, seed=seed)
        train += fg_train
        test += fg_test

    train.sort(key=lambda s: (s.source, s.stem))
    test.sort(key=lambda s: (s.source, s.stem))
    return {"train": train, "test": test}


def load_pair(sample: SegSample, size: int = IMG_SIZE,
              heads: int = 5) -> tuple[np.ndarray, np.ndarray] | None:
    """Load (image, targets) for one sample.

    image  : float32 (3, H, W) ImageNet-normalized RGB
    targets: float32 (heads, H, W) in {0,1}
             heads == 5 -> [MA, HE, EX, SE, UNION]
             heads == 1 -> [UNION]
    """
    img = cv2.imread(sample.image_path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = resize_image(img, size).astype(np.float32) / 255.0
    img = (img - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / \
          np.array([0.229, 0.224, 0.225], dtype=np.float32)

    masks = []
    union = np.zeros((size, size), dtype=np.uint8)
    for les in LESION_TYPES:
        path = sample.per_lesion_mask_paths.get(les)
        m = np.zeros((size, size), dtype=np.uint8)
        if path is not None:
            raw = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if raw is not None:
                m = (resize_mask(raw, size) > 0).astype(np.uint8)
        masks.append(m)
        union = np.maximum(union, m)

    if heads == 5:
        target = np.stack(masks + [union], axis=0)
    elif heads == 1:
        target = union[None, ...]
    else:
        raise ValueError(f"heads must be 1 or 5, got {heads}")

    return (img.transpose(2, 0, 1).astype(np.float32),
            target.astype(np.float32))
