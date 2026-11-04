"""
_03_segmentation: fine-tune U-Net on DRIVE+IDRiD and pre-compute vessel
masks for the DR datasets.

Library code only — no argparse / CLI. The CLI entry point is
`python -m src.data.cli segmentation --datasets <sources>`.

Pipeline:
  1. `finetune_unet(checkpoint_path, epochs=10)` — fine-tunes a U-Net on
     DRIVE (vessels) + IDRiD (lesions: MA + HE + EX + SE unioned) so the
     model learns "where there is anything notable in the retina" rather
     than just vessels. Output: a state_dict saved to `checkpoint_path`.

  2. `infer_masks_for_source(model, source, manifest_dir, ...)` — runs
     inference over one source's preprocessed images and writes masks
     to `data/processed/segmentation/<source>/`.

Together these enable the 4-channel RGB+Vessel grader (Option A
segmentation in the reimplementation plan).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.models.segmentation import build_unet_vessel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Standard ImageNet normalization (RGB, [0,1]) for the U-Net input.
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def _normalize_for_unet(img: np.ndarray) -> torch.Tensor:
    """ImageNet-normalize (RGB, [0,1]) and convert to CHW float tensor."""
    img = img.astype(np.float32) / 255.0
    img = (img - _IMAGENET_MEAN) / _IMAGENET_STD
    return torch.from_numpy(img.transpose(2, 0, 1)).float()


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

class _MaskDataset(Dataset):
    """Loads preprocessed RGB PNGs for inference."""

    def __init__(self, paths: list[str], size: int):
        self.paths = paths
        self.size = size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        img = cv2.imread(path)
        if img is None:
            return torch.zeros(3, self.size, self.size), path
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return _normalize_for_unet(img), path


@torch.no_grad()
def infer_masks_for_source(
    model,
    source: str,
    manifest_dir: str = "data/processed",
    out_root: str = "data/processed/segmentation",
    size: int = 384,
    batch_size: int = 16,
) -> int:
    """Run U-Net inference over one source's preprocessed images.

    Returns the number of masks written.
    """
    manifest_csv = os.path.join(manifest_dir, f"{source}_manifest.csv")
    if not os.path.exists(manifest_csv):
        print(f"  [{source}] manifest missing: {manifest_csv}, skipping.")
        return 0
    df = pd.read_csv(manifest_csv)
    out_dir = os.path.join(out_root, source)
    os.makedirs(out_dir, exist_ok=True)
    print(f"\nProcessing {source}: {len(df)} images -> {out_dir}")

    dataset = _MaskDataset(df["image_path"].tolist(), size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    model.eval()
    out_size = size
    n_written = 0
    for batch in tqdm(loader, desc=f"infer -> {Path(out_dir).name}"):
        imgs, paths = batch
        imgs = imgs.to(DEVICE, non_blocking=True)
        with torch.autocast(
            device_type="cuda" if "cuda" in DEVICE else "cpu",
            dtype=torch.bfloat16,
        ):
            logits = model(imgs)
        # U-Net output is downsampled by 32 (192x192 from 384x384 input).
        # Bilinearly upsample to full res for downstream consumption.
        if logits.shape[-1] != out_size:
            logits = F.interpolate(
                logits, size=(out_size, out_size), mode="bilinear", align_corners=False,
            )
        probs = torch.sigmoid(logits.float()).squeeze(1).cpu().numpy()
        for prob, src_path in zip(probs, paths):
            mask = (prob * 255).astype(np.uint8)
            out_path = os.path.join(out_dir, os.path.basename(src_path))
            cv2.imwrite(out_path, mask)
            n_written += 1
    print(f"  Wrote {n_written} masks to {out_dir}")
    return n_written


def infer_masks_for_sources(
    model,
    sources: Iterable[str],
    **kwargs,
) -> dict[str, int]:
    """Run inference over multiple sources."""
    return {s: infer_masks_for_source(model, s, **kwargs) for s in sources}


# ─────────────────────────────────────────────────────────────────────────────
# Fine-tuning on DRIVE + IDRiD
# ─────────────────────────────────────────────────────────────────────────────

def _collect_drive_idrid_pairs() -> list[tuple[str, str, str | None]]:
    """Return [(image_path, mask_path, fov_path_or_None)] for DRIVE + IDRiD.

    DRIVE: 20 train images, *_training.tif + *_manual1.gif vessels + FOV mask.
    IDRiD: 54 train images, IDRiD_NN.jpg + per-lesion TIFFs (MA / HE / EX / SE
           unioned into one combined mask per image).
    """
    pairs: list[tuple[str, str, str | None]] = []

    # DRIVE
    drive_dir = "data/raw/drive"
    if os.path.isdir(drive_dir):
        img_dir = os.path.join(drive_dir, "training", "images")
        lab_dir = os.path.join(drive_dir, "training", "1st_manual")
        fov_dir = os.path.join(drive_dir, "training", "mask")
        if os.path.isdir(img_dir) and os.path.isdir(lab_dir):
            for img_name in sorted(os.listdir(img_dir)):
                ip = os.path.join(img_dir, img_name)
                lab_name = img_name.replace("_training.tif", "_manual1.gif")
                mp = os.path.join(lab_dir, lab_name)
                fov_name = img_name.replace("_training.tif", "_training_mask.gif")
                fp = os.path.join(fov_dir, fov_name)
                if os.path.exists(mp):
                    pairs.append((ip, mp, fp))
        print(f"  DRIVE: {len(pairs)} train images")

    # IDRiD: union of all lesion types into a single combined mask.
    idrid_root = "data/raw/A. Segmentation/1. Original Images/a. Training Set"
    idrid_lab_root = "data/raw/A. Segmentation/2. All Segmentation Groundtruths/a. Training Set"
    n_idrid = 0
    if os.path.isdir(idrid_root) and os.path.isdir(idrid_lab_root):
        lesion_folders = {
            "1. Microaneurysms": "_MA.tif",
            "2. Haemorrhages":   "_HE.tif",
            "3. Hard Exudates":  "_EX.tif",
            "4. Soft Exudates":  "_SE.tif",
        }
        for img_name in sorted(os.listdir(idrid_root)):
            ip = os.path.join(idrid_root, img_name)
            stem = img_name.replace(".jpg", "")
            combined = None
            for folder, suffix in lesion_folders.items():
                lab_path = os.path.join(idrid_lab_root, folder, stem + suffix)
                if os.path.exists(lab_path):
                    m = cv2.imread(lab_path, cv2.IMREAD_GRAYSCALE)
                    if m is not None:
                        combined = m if combined is None else np.maximum(combined, m)
            if combined is not None:
                all_dir = os.path.join(idrid_lab_root, "0_all")
                os.makedirs(all_dir, exist_ok=True)
                all_path = os.path.join(all_dir, stem + "_ALL.png")
                if not os.path.exists(all_path):
                    cv2.imwrite(all_path, combined)
                pairs.append((ip, all_path, None))  # no FOV for IDRiD
                n_idrid += 1
        print(f"  IDRiD: {n_idrid} train images")

    return pairs


def _dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Soft Dice loss on binary masks. Used for extremely imbalanced vessel masks."""
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum(dim=(1, 2, 3))
    den = (p + target).sum(dim=(1, 2, 3)) + eps
    return (1 - (num / den)).mean()


def finetune_unet(
    checkpoint_path: str,
    epochs: int = 5,
    batch_size: int = 8,
    lr: float = 1e-4,
) -> nn.Module:
    """Fine-tune U-Net on DRIVE + IDRiD. Saves the state_dict to `checkpoint_path`.

    Returns the trained model on `DEVICE`.
    """
    train_pairs = _collect_drive_idrid_pairs()

    if not train_pairs:
        print("  [WARN] No segmentation datasets found. Falling back to random-init "
              "weights (masks will be useless).")
        model = build_unet_vessel(pretrained=True)
        os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
        torch.save(model.state_dict(), checkpoint_path)
        return model

    bce = nn.BCEWithLogitsLoss()
    model = build_unet_vessel(pretrained=True).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for epoch in range(epochs):
        model.train()
        running = 0.0
        n_steps = 0
        rng = np.random.default_rng(epoch)
        perm = rng.permutation(len(train_pairs))
        train_ep = [train_pairs[i] for i in perm]
        for i in range(0, len(train_ep), batch_size):
            batch = train_ep[i:i + batch_size]
            xs, ys = [], []
            for ip, mp, fp in batch:
                img = cv2.imread(ip)
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (384, 384), interpolation=cv2.INTER_AREA)
                mask = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    continue
                # U-Net downsamples by 32 (encoder strides). Resize to model
                # output resolution so loss matches.
                mask = cv2.resize(mask, (192, 192), interpolation=cv2.INTER_NEAREST)
                # Restrict loss to inside-FOV (DRIVE only)
                if fp is not None and os.path.exists(fp):
                    fov = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
                    if fov is not None:
                        fov = cv2.resize(fov, (192, 192), interpolation=cv2.INTER_NEAREST)
                        mask = (mask * (fov > 127)).astype(np.uint8)
                xs.append(_normalize_for_unet(img))
                ys.append(torch.from_numpy((mask > 127).astype(np.float32)).unsqueeze(0))
            if not xs:
                continue
            x = torch.stack(xs).to(DEVICE)
            y = torch.stack(ys).to(DEVICE)
            logits = model(x)
            loss = 0.5 * bce(logits, y) + 0.5 * _dice_loss(logits, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item()
            n_steps += 1
        scheduler.step()
        print(f"  drive+idrid epoch {epoch + 1}/{epochs}: loss={running / max(1, n_steps):.4f}")

    os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)
    print(f"Saved UNet weights to {checkpoint_path}")
    return model


def load_unet(checkpoint_path: str) -> nn.Module:
    """Load a U-Net state_dict from disk. Returns the model on `DEVICE`."""
    model = build_unet_vessel(pretrained=False)
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    return model.to(DEVICE)
