"""Train the per-lesion multi-task U-Net (and the union-head control).

Two heads configurations, same training pool, same seed, same schedule — so
"4 separate lesion masks" vs "1 unified mask" is an apples-to-apples
comparison and not confounded by training-set size:

    --heads multi   5 output channels: [MA, HE, EX, SE, UNION]
    --heads union   1 output channel:  [UNION]

Training pool (never includes the eval sets) from
`src.segmentation.fgadr_dataset.collect_seg_samples`:

    train 2,244 = FGADR 1,658 + DDR train/valid 532 + IDRiD train 54
    test    436 = DDR test 225 + FGADR holdout 184 + IDRiD test 27

This replaces `src.segmentation.train_mask.py`, which trained on 437 images
(DDR train 383 + IDRiD train 54) with a single union head.

Usage:
    PYTHONPATH=. python -m src.segmentation.train_multitask \
        --heads multi --epochs 30 --batch-size 32 --seed 42 \
        --output-dir saved/checkpoints/seg_multitask
    PYTHONPATH=. python -m src.segmentation.train_multitask \
        --heads union --epochs 30 --batch-size 32 --seed 42 \
        --output-dir saved/checkpoints/seg_union
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.models.segmentation import build_unet_vessel
from src.segmentation.fgadr_dataset import (
    IMG_SIZE, LESION_TYPES, SegSample, collect_seg_samples, load_pair,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HEAD_NAMES = list(LESION_TYPES) + ["UNION"]


def head_names(heads: int) -> list[str]:
    """The union-only control's single output is UNION, not MA."""
    return ["UNION"] if heads == 1 else HEAD_NAMES[:heads]


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

class SegDataset(Dataset):
    def __init__(self, samples: list[SegSample], heads: int, size: int = IMG_SIZE):
        self.samples = samples
        self.heads = heads
        self.size = size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        r = load_pair(self.samples[idx], size=self.size, heads=self.heads)
        if r is None:
            raise FileNotFoundError(self.samples[idx].image_path)
        x, y = r
        return torch.from_numpy(x), torch.from_numpy(y)


def split_train_val(samples: list[SegSample], val_frac: float = 0.1,
                    seed: int = 42) -> tuple[list[SegSample], list[SegSample]]:
    """Fixed stratified-by-source holdout of the *training* pool only."""
    rng = np.random.default_rng(seed)
    train, val = [], []
    for source in sorted({s.source for s in samples}):
        group = [s for s in samples if s.source == source]
        idx = np.arange(len(group))
        rng.shuffle(idx)
        n_val = max(1, int(round(len(group) * val_frac)))
        for i, pos in enumerate(idx):
            (val if i < n_val else train).append(group[pos])
    train.sort(key=lambda s: (s.source, s.stem))
    val.sort(key=lambda s: (s.source, s.stem))
    return train, val


# ─────────────────────────────────────────────────────────────────────────────
# Loss / metrics
# ─────────────────────────────────────────────────────────────────────────────

def dice_coeff(pred: torch.Tensor, target: torch.Tensor,
               eps: float = 1e-6) -> torch.Tensor:
    """Batched Dice over spatial dims, shape (B,)."""
    p, t = pred.float(), target.float()
    num = 2 * (p * t).sum(dim=(1, 2, 3))
    den = (p + t).sum(dim=(1, 2, 3))
    return (num + eps) / (den + eps)


class MultiHeadBCEDice(nn.Module):
    """Equal-weight 0.5*BCE + 0.5*Dice per head, then mean over heads.

    BCE uses a per-head `pos_weight` computed from train prevalence so the
    sparse heads (MA ~0.04% of pixels) are not drowned out by the union
    head (~0.5%).
    """

    def __init__(self, pos_weight: torch.Tensor | None = None):
        super().__init__()
        # BCEWithLogits broadcasts pos_weight against the trailing dims of a
        # (B, C, H, W) input, so a per-channel weight must be (1, C, 1, 1).
        if pos_weight is not None:
            pos_weight = pos_weight.view(1, -1, 1, 1)
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = self.bce(logits, target)
        p = torch.sigmoid(logits)
        num = 2 * (p * target).sum(dim=(1, 2, 3))
        den = (p + target).sum(dim=(1, 2, 3)) + 1e-6
        dice = (1 - num / den).mean()
        return 0.5 * bce + 0.5 * dice


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, heads: int,
             device: str) -> dict:
    """Per-head Dice/IoU, skipping images where GT and prediction are both
    empty (the standard convention — otherwise empty-empty inflates Dice)."""
    sum_dice = np.zeros(heads)
    sum_iou = np.zeros(heads)
    count = np.zeros(heads, dtype=np.int64)
    model.eval()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        if logits.shape[2:] != y.shape[2:]:
            logits = nn.functional.interpolate(logits, size=y.shape[2:],
                                               mode="bilinear", align_corners=False)
        pred = (torch.sigmoid(logits) > 0.5).float()
        for h in range(heads):
            p, t = pred[:, h], y[:, h]
            # p and t are per-head slices, so they are (B, H, W) — 3-D —
            # and the spatial dims are (1, 2), not (1, 2, 3).
            inter = (p * t).sum(dim=(1, 2))
            union = (p + t).sum(dim=(1, 2)) - inter
            has_gt = t.sum(dim=(1, 2)) > 0
            has_pred = p.sum(dim=(1, 2)) > 0
            keep = has_gt | has_pred
            if keep.sum() == 0:
                continue
            tsum = t[keep].sum(dim=(1, 2))
            psum = p[keep].sum(dim=(1, 2))
            dice = (2 * inter[keep] + 1e-6) / (tsum + psum + 1e-6)
            iou = (inter[keep] + 1e-6) / (union[keep] + 1e-6)
            sum_dice[h] += float(dice.sum())
            sum_iou[h] += float(iou.sum())
            count[h] += int(keep.sum())
    names = head_names(heads)
    per_head = {}
    for h in range(heads):
        n = max(int(count[h]), 1)
        per_head[names[h]] = {
            "dice": float(sum_dice[h] / n),
            "iou": float(sum_iou[h] / n),
            "n_eval": int(count[h]),
        }
    return {
        "mean_dice": float(np.mean([per_head[k]["dice"] for k in per_head])),
        "union_dice": float(per_head["UNION"]["dice"]),
        "per_head": per_head,
    }


@torch.no_grad()
def estimate_pos_weight(samples: list[SegSample], heads: int,
                        sample_cap: int = 400, seed: int = 42) -> torch.Tensor:
    """Estimate per-head positive-pixel prevalence on a fixed subsample."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(samples), size=min(sample_cap, len(samples)), replace=False)
    pos = np.zeros(heads, dtype=np.float64)
    tot = np.zeros(heads, dtype=np.float64)
    for i in idx:
        r = load_pair(samples[int(i)], heads=heads)
        if r is None:
            continue
        _, y = r
        pos += y.reshape(heads, -1).sum(axis=1)
        tot += y.shape[1] * y.shape[2]
    prev = np.clip(pos / np.maximum(tot, 1.0), 1e-5, 0.5)
    pw = ((1.0 - prev) / prev).astype(np.float32)
    return torch.from_numpy(pw)


# ─────────────────────────────────────────────────────────────────────────────
# Train
# ─────────────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", choices=["multi", "union"], required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--holdout-frac", type=float, default=0.1,
                    help="FGADR eval holdout fraction (never trained on).")
    ap.add_argument("--encoder", default="efficientnet_b4")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--output-dir", default=None,
                    help="Checkpoint directory. Defaults to the directory "
                         "holding --checkpoint, which is what --eval-only "
                         "wants (it derives its log path from this name).")
    ap.add_argument("--eval-only", action="store_true",
                    help="Skip training; evaluate an existing --checkpoint.")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--device", default=None, choices=["cuda", "cpu"],
                    help="Override the auto device. Use cpu to evaluate while "
                         "the GPU is busy with another stage.")
    args = ap.parse_args()

    global DEVICE
    if args.device:
        DEVICE = args.device

    heads = 5 if args.heads == "multi" else 1
    if args.output_dir is None:
        if not args.checkpoint:
            ap.error("--output-dir is required unless --checkpoint is given")
        args.output_dir = str(Path(args.checkpoint).parent)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = out_dir.name
    log_dir = Path("saved/logs") / name
    log_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    splits = collect_seg_samples(holdout_frac=args.holdout_frac, seed=args.seed)
    train_samples, val_samples = split_train_val(splits["train"],
                                                 val_frac=args.val_frac,
                                                 seed=args.seed)
    test_samples = splits["test"]
    print(f"pool train={len(train_samples)} val={len(val_samples)} "
          f"test={len(test_samples)}  heads={heads} ({args.heads})")

    if args.eval_only:
        if not args.checkpoint:
            print("--eval-only requires --checkpoint")
            return 1
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        heads = ckpt.get("heads", heads)
        model = build_unet_vessel(pretrained=False, encoder=ckpt.get("encoder", args.encoder),
                                  out_channels=heads).to(DEVICE)
        model.load_state_dict(ckpt["model_state"])
        dl = DataLoader(SegDataset(test_samples, heads), batch_size=args.batch_size,
                        num_workers=args.workers)
        metrics = evaluate(model, dl, heads, DEVICE)
        by_source = {}
        for src in ("fgadr", "ddr", "idrid"):
            sub = [s for s in test_samples if s.source == src]
            if not sub:
                continue
            by_source[src] = evaluate(model, DataLoader(
                SegDataset(sub, heads), batch_size=args.batch_size,
                num_workers=args.workers), heads, DEVICE)
        payload = {"checkpoint": args.checkpoint, "heads": heads,
                   "n_test": len(test_samples), "test": metrics,
                   "by_source": by_source}
        print(json.dumps(payload, indent=2))
        out_path = log_dir / "eval_test.json"
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"saved {out_path}")
        return 0

    pw = estimate_pos_weight(train_samples, heads, seed=args.seed).to(DEVICE)
    print("pos_weight:", [round(float(v), 1) for v in pw])

    model = build_unet_vessel(pretrained=True, encoder=args.encoder,
                              out_channels=heads).to(DEVICE)
    criterion = MultiHeadBCEDice(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    train_dl = DataLoader(SegDataset(train_samples, heads),
                          batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, drop_last=False,
                          persistent_workers=args.workers > 0)
    val_dl = DataLoader(SegDataset(val_samples, heads),
                        batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers)

    log = {"heads": args.heads, "n_heads": heads, "seed": args.seed,
           "encoder": args.encoder, "img_size": IMG_SIZE,
           "n_train": len(train_samples), "n_val": len(val_samples),
           "n_test": len(test_samples), "pos_weight": pw.cpu().tolist(),
           "epochs": [], "best_val_dice": -1.0, "best_epoch": -1}
    best_state, best_dice, bad_epochs = None, -1.0, 0

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, steps = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            loss = criterion(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += float(loss.item())
            steps += 1
        sched.step()

        val = evaluate(model, val_dl, heads, DEVICE)
        rec = {"epoch": epoch, "train_loss": running / max(steps, 1),
               "val_mean_dice": val["mean_dice"],
               "val_per_head": {k: round(v["dice"], 5) for k, v in val["per_head"].items()}}
        log["epochs"].append(rec)
        print(f"[{args.heads}] {epoch}/{args.epochs} "
              f"loss={rec['train_loss']:.4f} val_dice={val['mean_dice']:.4f} "
              f"{rec['val_per_head']}")
        if val["mean_dice"] > best_dice:
            best_dice = val["mean_dice"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            log["best_val_dice"], log["best_epoch"] = best_dice, epoch
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stop at epoch {epoch} (patience {args.patience})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    elapsed = time.time() - t0
    log["elapsed_sec"] = elapsed

    ckpt = {"model_state": model.state_dict(), "heads": heads,
            "head_names": head_names(heads), "encoder": args.encoder,
            "img_size": IMG_SIZE, "seed": args.seed,
            "best_val_dice": log["best_val_dice"],
            "best_epoch": log["best_epoch"],
            "n_train": len(train_samples), "n_val": len(val_samples)}
    torch.save(ckpt, out_dir / "best.pt")

    # Held-out evaluation, grouped by source so the Dice comparison with the
    # August 437-image U-Net is like-for-like.
    test_metrics = evaluate(model, DataLoader(
        SegDataset(test_samples, heads), batch_size=args.batch_size,
        num_workers=args.workers), heads, DEVICE)
    by_source = {}
    for src in ("fgadr", "ddr", "idrid"):
        sub = [s for s in test_samples if s.source == src]
        if not sub:
            continue
        by_source[src] = evaluate(model, DataLoader(
            SegDataset(sub, heads), batch_size=args.batch_size,
            num_workers=args.workers), heads, DEVICE)
    log["test_metrics"] = test_metrics
    log["test_by_source"] = by_source

    (log_dir / "train_log.json").write_text(json.dumps(log, indent=2))
    print(f"\nbest val dice {log['best_val_dice']:.4f} (epoch {log['best_epoch']}) "
          f"in {elapsed/60:.1f} min")
    print(f"held-out test mean dice {test_metrics['mean_dice']:.4f}")
    for src, m in by_source.items():
        print(f"  {src:6s} n={m['per_head']['UNION']['n_eval']:4d} "
              f"mean_dice={m['mean_dice']:.4f} "
              f"per-head=" + str({k: round(v['dice'], 4) for k, v in m['per_head'].items()}))
    print(f"checkpoint: {out_dir / 'best.pt'}")
    print(f"log:        {log_dir / 'train_log.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
