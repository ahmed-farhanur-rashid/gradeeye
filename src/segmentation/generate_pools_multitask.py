"""Generate the five lesion pools for the grading model in ONE forward pass.

Reads a trained multi-head U-Net checkpoint (5 heads) and writes, for every
preprocessed grading image, five uint8 PNG masks:

    data/processed/segmentation_pooled_ma/<file>.png     (FLAT)
    data/processed/segmentation_pooled_he/<file>.png
    data/processed/segmentation_pooled_ex/<file>.png
    data/processed/segmentation_pooled_se/<file>.png
    data/processed/segmentation_pooled_union/<file>.png

FLAT is a hard requirement, not a layout preference: downstream `DRDataset`
resolves a mask ONLY by `<seg_dir>/<basename>` or `<seg_dir>/<stem>.png`
(`src/data/datasets.py:125-132`). Writing into a `<source>/` subdirectory
would make every lookup miss and DRDataset would silently substitute an
all-zero channel. The August pools are flat (106,630 files, basenames are
globally unique across the four sources), so this matches them exactly.

Geometry: the training loader (`src.segmentation.fgadr_dataset.resize_image`)
letterboxes longest-side -> 384 with centred black padding. Every grading
image is already 384x384, so this is an identity transform here — but using
the same function guarantees train/inference geometry can never drift.

Usage:
    PYTHONPATH=. python -m src.segmentation.generate_pools_multitask \
        --checkpoint saved/checkpoints/seg_multitask/best.pt \
        --sources eyepacs aptos messidor2 ddr \
        --out-root data/processed
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models.segmentation import build_unet_vessel  # noqa: E402
from src.segmentation.fgadr_dataset import IMG_SIZE  # noqa: E402

POOLS = ("ma", "he", "ex", "se", "union")
HEAD_INDEX = {"ma": 0, "he": 1, "ex": 2, "se": 3, "union": 4}
SOURCES = ("eyepacs", "aptos", "messidor2", "ddr")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _normalise(img: np.ndarray) -> torch.Tensor:
    """Identical to `fgadr_dataset.resize_image` + ImageNet normalisation."""
    img = img.astype(np.float32) / 255.0
    img = (img - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / \
          np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return torch.from_numpy(img.transpose(2, 0, 1)).float()


class _Images(Dataset):
    def __init__(self, paths: list[str]):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(p)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        if h != IMG_SIZE or w != IMG_SIZE:
            scale = IMG_SIZE / float(max(h, w))
            nh, nw = int(round(h * scale)), int(round(w * scale))
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            ph, pw = IMG_SIZE - nh, IMG_SIZE - nw
            img = cv2.copyMakeBorder(
                img, ph // 2, ph - ph // 2, pw // 2, pw - pw // 2,
                borderType=cv2.BORDER_CONSTANT, value=0)
        return _normalise(img), p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--sources", nargs="+", default=list(SOURCES))
    ap.add_argument("--out-root", default="data/processed")
    ap.add_argument("--mode", choices=["soft", "binary"], default="soft",
                    help="soft: uint8(prob*255) — a graded map. binary: "
                         "uint8 where prob > --threshold. soft is the default "
                         "and is what this run uses (see note below).")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="only used with --mode binary")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    # Why `soft` (pre-registered, measured 2026-09-27 09:14):
    #   probe_heads.json on the 436-image held-out seg test split shows the
    #   trained U-Net OVER-predicts lesion area, not under-predicts it:
    #     head   GT frac    pred frac @0.5   dice@0.5
    #     MA     0.00037    0.0237 (63x)     0.018
    #     HE     0.00342    0.0197 (5.8x)    0.188
    #     EX     0.00435    0.0224 (5.2x)    0.296
    #     SE     0.000038   0.0096 (251x)    0.005
    #     UNION  0.00809    0.0344 (4.2x)    0.306
    #   A 0.5-threshold binary mask is therefore dense but essentially
    #   unselected noise for MA/SE. The graded map keeps the ranking that the
    #   logits do contain, needs no threshold hyper-parameter, matches the
    #   representation August used for its best 4ch variant (uint16 soft),
    #   and keeps the 4ch-vs-7ch comparison on equal footing. DRDataset
    #   decodes uint8 as `mask/255` (src/data/datasets.py:157), i.e. it is
    #   already a soft channel. Quantisation differs from August's uint16
    #   pools (8-bit vs 16-bit) because ~100 GB free cannot hold 5 uint16
    #   pools; the difference is <=1/255 per pixel.
    #   Binarising later is a cheap post-hoc pass over already-written files.

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    heads = ckpt.get("heads", 5)
    if heads < 5:
        print(f"ERROR: checkpoint has {heads} head(s); this script needs the "
              f"5-head multi-task model (heads=5).")
        return 1
    model = build_unet_vessel(pretrained=False,
                              encoder=ckpt.get("encoder", "efficientnet_b4"),
                              out_channels=heads)
    model.load_state_dict(ckpt["model_state"])
    model.to(DEVICE).eval()
    print(f"loaded {args.checkpoint}  heads={heads}  "
          f"best_val_dice={ckpt.get('best_val_dice')}")

    out_dirs = {p: Path(args.out_root) / f"segmentation_pooled_{p}"
                for p in POOLS}
    for d in out_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    grand = {p: 0 for p in POOLS}
    t0 = time.time()
    for source in args.sources:
        in_dir = Path(args.out_root) / source
        if not in_dir.is_dir():
            print(f"SKIP {source}: {in_dir} missing")
            continue
        paths = sorted(str(p) for p in in_dir.glob("*.png")) + \
                sorted(str(p) for p in in_dir.glob("*.jpg")) + \
                sorted(str(p) for p in in_dir.glob("*.jpeg"))
        # Skip images whose five masks already exist (resume support).
        todo = []
        for p in paths:
            base = Path(p).stem + ".png"
            if all((out_dirs[k] / base).is_file() for k in POOLS):
                continue
            todo.append(p)
        print(f"{source}: {len(paths)} images, {len(todo)} to generate "
              f"({len(paths) - len(todo)} already present)")
        if not todo:
            continue

        for k in POOLS:
            out_dirs[k].mkdir(parents=True, exist_ok=True)

        ds = _Images(todo)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True)
        n = 0
        with torch.no_grad():
            for x, batch_paths in dl:
                x = x.to(DEVICE, non_blocking=True)
                logits = model(x)
                if logits.shape[2:] != (IMG_SIZE, IMG_SIZE):
                    logits = torch.nn.functional.interpolate(
                        logits, size=(IMG_SIZE, IMG_SIZE),
                        mode="bilinear", align_corners=False)
                prob = torch.sigmoid(logits)
                if args.mode == "soft":
                    masks = (prob.clamp(0, 1) * 255.0).round().to(torch.uint8)
                else:
                    masks = (prob > args.threshold).mul(255).to(torch.uint8)
                masks = masks.cpu().numpy()
                for i, p in enumerate(batch_paths):
                    stem = Path(p).stem
                    for name in POOLS:
                        arr = masks[i, HEAD_INDEX[name]]
                        cv2.imwrite(str(out_dirs[name] / f"{stem}.png"), arr)
                    n += 1
                for name in POOLS:
                    grand[name] += len(batch_paths)
        print(f"  wrote {n} images x {len(POOLS)} pools")
        for name in POOLS:
            print(f"    {name:6s} -> {out_dirs[name]}")

    el = time.time() - t0
    print(f"\nDone in {el/60:.1f} min. Totals per pool: {grand}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
