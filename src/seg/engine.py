"""Segmentation engine: one 5-head U-Net (MA, HE, EX, SE, UNION) + soft-mask pool generation.

* Training: FGADR + IDRiD only (``seg.datasets = [fgadr, idrid]``; DDR is forbidden); AdamW (optional no weight
  decay on norm/bias), cosine LR schedule (per-step or per-epoch), optional EMA weights, bf16, online segmenter-only
  input enhancement (``seg.input_enhance``: ``none`` | ``green_clahe``), GPU geometric+photometric augmentation of
  image AND masks together, configurable ``pos_weight_cap`` (default 1000) and ``batch_level_dice`` (default false),
  early stopping on validation mean Dice over the 5 heads, per-lesion Dice / IoU logged for val every epoch and for
  val/test at the end (``metrics.json``).
  Runs inside the same run-folder / DONE.json protocol as the grading runs.
* Pools: for every cached grading image (all four LODO datasets + extras) apply the checkpoint's ``input_enhance``
  online to the segmenter input only, predict soft probabilities, and store ``uint8(round(p * 255))`` (SOFT, not
  binarised) at ``pool.mask_cache_size`` (default 384) in ``cache/masks/<tag>/<ds>_<lesion>.npy`` (same row order as
  the RGB cache). Resumable per chunk (status file); a chunk that is marked done is skipped.
"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.fileio import atomic_torch_save, atomic_write_json, env_info, git_info, sha256_file
from src.data import cache as C
from src.models.segmentation import UNetVessel
from src.seg.data import (HEAD_NAMES, INPUT_ENHANCE_MODES, MASK_CACHE_NAMES, enhance_seg_rgb_batch, load_split,
                          make_splits, validate_seg_datasets)
from src.training.augment import GPUAugment, normalize_and_concat
from src.training.display import RunUI
from src.training.ema import ModelEMA
from src.training.engine import _clean, seed_everything, setup_backends
from src.training.optimizers import lr_factor

VALID_TRAIN_SIZES = (384, 512)
LOG_COLUMNS = ["epoch", "train_loss", "val_mean_dice", "lr"] + [f"val_dice_{h}" for h in HEAD_NAMES] + \
              [f"val_iou_{h}" for h in HEAD_NAMES] + ["elapsed_sec"]


class MultiHeadBCEDice(nn.Module):
    """0.5*BCE(pos_weight per head) + 0.5*soft-Dice, averaged over heads.

    * ``batch_level_dice=False`` (default): spatial Dice per (sample, head) over dim=(2, 3), then mean.
    * ``batch_level_dice=True``           : batch-level Dice per head over dim=(0, 2, 3), then mean over heads.
    """

    def __init__(self, pos_weight: torch.Tensor, batch_level_dice: bool = False):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight.view(1, -1, 1, 1))
        self.batch_level_dice = bool(batch_level_dice)

    def forward(self, logits, target):
        bce = self.bce(logits, target)
        p = torch.sigmoid(logits)
        reduce_dims = (0, 2, 3) if self.batch_level_dice else (2, 3)
        num = 2 * (p * target).sum(dim=reduce_dims)
        den = (p + target).sum(dim=reduce_dims) + 1e-6
        dice = (1 - num / den).mean()
        return 0.5 * bce + 0.5 * dice


def estimate_pos_weight(tgt: np.ndarray, cap: float = 1000.0) -> torch.Tensor:
    prev = np.clip(tgt.reshape(len(tgt), 5, -1).mean((0, 2)), 1e-5, 0.5)
    return torch.from_numpy(np.minimum((1 - prev) / prev, float(cap)).astype(np.float32))


def build_seg_optimizer(model: nn.Module, lr: float, weight_decay: float,
                        no_wd_norm_bias: bool = True) -> torch.optim.Optimizer:
    if not no_wd_norm_bias:
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        if p.ndim <= 1 or name.endswith(".bias") or "bn" in lname or "norm" in lname:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=lr)


@torch.no_grad()
def eval_dice_iou(model, imgs: np.ndarray, tgts: np.ndarray, dev, bs: int, bf16: bool) -> dict:
    """Per-head Dice/IoU at threshold 0.5; images where GT and prediction are both empty are skipped."""
    model.eval()
    s_d, s_i, cnt = np.zeros(5), np.zeros(5), np.zeros(5)
    for s in range(0, len(imgs), bs):
        x = torch.from_numpy(imgs[s:s + bs]).to(dev).permute(0, 3, 1, 2).float()
        y = torch.from_numpy(tgts[s:s + bs]).to(dev).float()
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bf16):
            lg = model(normalize_and_concat(x, None))
        p = (torch.sigmoid(lg.float()) > 0.5).float()
        inter = (p * y).sum((2, 3))
        ps, ts = p.sum((2, 3)), y.sum((2, 3))
        keep = (ps > 0) | (ts > 0)
        dice = (2 * inter + 1e-6) / (ps + ts + 1e-6)
        iou = (inter + 1e-6) / (ps + ts - inter + 1e-6)
        s_d += (dice * keep).sum(0).cpu().numpy()
        s_i += (iou * keep).sum(0).cpu().numpy()
        cnt += keep.sum(0).cpu().numpy()
    per = {h: {"dice": float(s_d[k] / max(cnt[k], 1)), "iou": float(s_i[k] / max(cnt[k], 1)), "n_eval": int(cnt[k])}
           for k, h in enumerate(HEAD_NAMES)}
    return {"mean_dice": float(np.mean([v["dice"] for v in per.values()])), "per_head": per}


def train_seg_run(cfg: dict, run_dir: str | Path) -> str:
    run_dir = Path(run_dir)
    sc, dcfg = cfg["seg"], cfg["_data"]
    seed = int(cfg["run"]["seed"])
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(seed)
    setup_backends({"tf32": True})
    bf16 = dev.type == "cuda"

    datasets = validate_seg_datasets(sc.get("datasets") or ["fgadr", "idrid"])
    size = int(sc["train_size"])
    if size not in VALID_TRAIN_SIZES:
        raise ValueError(f"seg.train_size must be one of {VALID_TRAIN_SIZES}, got {size}")
    infer_size = int(sc.get("infer_size") or size)
    input_enhance = str(sc.get("input_enhance", "green_clahe"))
    if input_enhance not in INPUT_ENHANCE_MODES:
        raise ValueError(f"seg.input_enhance must be one of {INPUT_ENHANCE_MODES}, got {input_enhance!r}")
    pos_weight_cap = float(sc.get("pos_weight_cap", 1000.0))
    batch_level_dice = bool(sc.get("batch_level_dice", False))
    cosine_per_step = bool(sc.get("cosine_per_step", True))
    use_ema = bool(sc.get("ema", True))
    ema_decay = float(sc.get("ema_decay", 0.999))
    no_wd_norm_bias = bool(sc.get("no_wd_norm_bias", True))

    splits = make_splits(dcfg["raw_root"], int(sc["split_seed"]), tuple(sc["fgadr_fractions"]),
                         float(sc["idrid_val_frac"]), datasets=datasets)
    if cfg.get("_smoke"):
        n = int(cfg["_smoke"]["n_train"]); ne = int(cfg["_smoke"]["n_eval"])
        splits = {"train": splits["train"][:: max(1, len(splits["train"]) // n)][:n],
                  "val": splits["val"][:: max(1, len(splits["val"]) // ne)][:ne],
                  "test": splits["test"][:: max(1, len(splits["test"]) // ne)][:ne]}
    data = {k: load_split(v, size, dcfg["crop_thresh_ratio"], dcfg["square_mode"], input_enhance=input_enhance)
            for k, v in splits.items()}
    ui = RunUI()

    model = UNetVessel(encoder=sc["encoder"], pretrained=bool(sc["pretrained"]), out_channels=5).to(dev)
    ema = ModelEMA(model, decay=ema_decay) if (use_ema and ema_decay > 0.0) else None
    pw = estimate_pos_weight(data["train"][1], cap=pos_weight_cap).to(dev)
    crit = MultiHeadBCEDice(pw, batch_level_dice=batch_level_dice)
    base_lr = float(sc["lr"])
    opt = build_seg_optimizer(model, lr=base_lr, weight_decay=float(sc["weight_decay"]),
                              no_wd_norm_bias=no_wd_norm_bias)
    aug = GPUAugment(sc.get("aug", {}), dev, seed)
    rng = np.random.default_rng(seed)
    bs = int(sc["batch_size"])
    imgs, tgts, _ = data["train"]
    epochs = int(sc["max_epochs"])
    warmup_epochs = int(sc["warmup_epochs"])
    steps_per_epoch = max(1, len(imgs) // bs)
    total_steps = epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch
    ui.seg_header(datasets=tuple(datasets), size=size, enhance=input_enhance, batch=bs, epochs=epochs,
                  patience=int(sc["patience"]), encoder=sc["encoder"], device=str(dev),
                  n_train=len(data["train"][0]), n_val=len(data["val"][0]), n_test=len(data["test"][0]),
                  ema=ema is not None, smoke=bool(cfg.get("_smoke")))

    meta = {
        "status": "running", "git": git_info("."), "env": env_info(), "seed": seed,
        "datasets": datasets, "train_size": size, "infer_size": infer_size,
        "input_enhance": input_enhance, "pos_weight_cap": pos_weight_cap,
        "pos_weight": pw.cpu().tolist(), "batch_level_dice": batch_level_dice,
        "cosine_per_step": cosine_per_step, "ema": bool(ema is not None),
        "ema_decay": ema_decay if ema is not None else None,
        "no_wd_norm_bias": no_wd_norm_bias,
        "n": {k: len(v[0]) for k, v in data.items()}, "split_seed": sc["split_seed"],
        "sources": {k: {s: int((v[2] == s).sum()) for s in np.unique(v[2])} for k, v in data.items()},
    }
    atomic_write_json(run_dir / "meta.json", _clean(meta))
    atomic_write_json(run_dir / "config.json", _clean(cfg))

    f = open(run_dir / "train_log.csv", "w", newline="")
    w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
    w.writeheader()
    best, bad, natural_end = {"dice": -1.0, "epoch": -1}, 0, None
    global_step = 0
    try:
        for ep in range(1, epochs + 1):
            model.train()
            lr = base_lr * lr_factor(ep - 1, warmup_epochs, epochs)
            if not cosine_per_step:
                for g in opt.param_groups:
                    g["lr"] = lr
            perm = rng.permutation(len(imgs))
            loss_sum = torch.zeros((), device=dev)
            nb = 0
            for s in range(0, len(perm) - bs + 1 if len(perm) >= bs else 1, bs):
                if cosine_per_step:
                    lr = base_lr * lr_factor(global_step, warmup_steps, total_steps)
                    for g in opt.param_groups:
                        g["lr"] = lr
                idx = np.sort(perm[s:s + bs])
                x = torch.from_numpy(imgs[idx]).to(dev).permute(0, 3, 1, 2).float()
                y = torch.from_numpy(tgts[idx]).to(dev).float()
                x, y = aug(x, y)                                   # masks ride along the geometric op
                y = (y > 0.5).float()
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bf16):
                    lg = model(normalize_and_concat(x, None))
                loss = crit(lg.float(), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if ema is not None:
                    ema.update(model)
                loss_sum += loss.detach()
                nb += 1
                global_step += 1
            tl = float((loss_sum / max(nb, 1)).item())
            if not math.isfinite(tl):
                raise FloatingPointError("non-finite segmentation loss")
            if ema is not None:
                ema.swap_in(model)
            val = eval_dice_iou(model, data["val"][0], data["val"][1], dev, bs, bf16)
            row = {"epoch": ep, "train_loss": tl, "val_mean_dice": val["mean_dice"], "lr": lr,
                   "elapsed_sec": time.time() - t0}
            for h in HEAD_NAMES:
                row[f"val_dice_{h}"] = val["per_head"][h]["dice"]
                row[f"val_iou_{h}"] = val["per_head"][h]["iou"]
            w.writerow(row)
            f.flush()
            improved = val["mean_dice"] > best["dice"] + 1e-6
            ui.seg_epoch(ep=ep, epochs=epochs, loss=tl, mean_dice=val["mean_dice"],
                         per_head={h: val["per_head"][h]["dice"] for h in HEAD_NAMES},
                         best_dice=val["mean_dice"] if improved else best["dice"],
                         improved=improved, elapsed=time.time() - t0)
            if improved:
                best, bad = {"dice": val["mean_dice"], "epoch": ep, "per_head": val["per_head"]}, 0
                atomic_torch_save({"model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                                   "encoder": sc["encoder"], "head_names": list(HEAD_NAMES), "train_size": size,
                                   "infer_size": infer_size, "input_enhance": input_enhance,
                                   "pos_weight_cap": pos_weight_cap, "batch_level_dice": batch_level_dice,
                                   "ema": bool(ema is not None), "val_mean_dice": best["dice"], "epoch": ep},
                                  run_dir / "best.pt")
            else:
                bad += 1
            if ema is not None:
                ema.swap_out(model)
            if ep >= int(sc["min_epochs"]) and bad >= int(sc["patience"]):
                natural_end = "early_stop"
                break
        natural_end = natural_end or "max_steps"          # DONE vocabulary: max epochs reached == max budget reached
    finally:
        f.close()

    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state"])
    out = {"best": best, "natural_end": natural_end, "epochs_run": ep,
           "criterion": "val mean Dice over MA,HE,EX,SE,UNION"}
    for name in ("val", "test"):
        im, tg, src = data[name]
        res = eval_dice_iou(model, im, tg, dev, bs, bf16)
        res["by_source"] = {str(s): eval_dice_iou(model, im[src == s], tg[src == s], dev, bs, bf16) for s in np.unique(src)}
        out[name] = res
    atomic_write_json(run_dir / "metrics.json", _clean(out))
    meta.update(status="finished", wall_sec=time.time() - t0, best=best)
    atomic_write_json(run_dir / "meta.json", _clean(meta))
    ui.seg_finish(natural_end=natural_end, best=best, epochs_run=ep, wall=time.time() - t0,
                  val_dice=float(out["val"]["mean_dice"]), test_dice=float(out["test"]["mean_dice"]))
    return natural_end


# --------------------------------------------------------------------------- #
# pools
# --------------------------------------------------------------------------- #
def pool_dir(cache_root: str | Path, tag: str) -> Path:
    return Path(cache_root) / "masks" / tag


def estimate_pool_bytes(counts: dict[str, int], mask_size: int) -> int:
    return sum(counts.values()) * mask_size * mask_size * len(MASK_CACHE_NAMES)


@torch.no_grad()
def generate_pools(ckpt_path: str | Path, cache_root: str | Path, datasets: list[str], tag: str, *, mask_size: int,
                   batch_size: int, chunk: int, infer_size: int, input_enhance: str = "green_clahe",
                   force: bool = False, limit: int | None = None) -> dict:
    """Soft-mask pools for ``datasets`` from the best segmentation checkpoint. Resumable per chunk."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    enhance_mode = str(ck.get("input_enhance") or input_enhance)
    if enhance_mode not in INPUT_ENHANCE_MODES:
        raise ValueError(f"Unknown checkpoint input_enhance: {enhance_mode!r}")
    model = UNetVessel(encoder=ck["encoder"], pretrained=False, out_channels=5).to(dev)
    model.load_state_dict(ck["model_state"])
    model.eval()
    bf16 = dev.type == "cuda"
    cache_root = Path(cache_root)
    pdir = pool_dir(cache_root, tag)
    pdir.mkdir(parents=True, exist_ok=True)
    ck_sha = sha256_file(ckpt_path)
    report = {}
    for ds in datasets:
        rgb = C.open_read(C.rgb_path(cache_root, ds))
        n = len(rgb) if limit is None else min(limit, len(rgb))
        outs = {nm: C.open_or_create(C.mask_path(cache_root, tag, ds, nm), (len(rgb), mask_size, mask_size), np.uint8,
                                     resume=not force) for nm in MASK_CACHE_NAMES}
        st_path = pdir / f"{ds}_pool_status.npy"
        st = C.open_or_create(st_path, (len(rgb),), np.uint8, resume=not force)
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            if (np.asarray(st[s:e]) == 1).all() and not force:
                continue
            for b0 in range(s, e, batch_size):
                b1 = min(b0 + batch_size, e)
                rgb_b = enhance_seg_rgb_batch(rgb[b0:b1], enhance_mode)
                x = torch.from_numpy(np.ascontiguousarray(rgb_b)).to(dev).permute(0, 3, 1, 2).float()
                if infer_size != x.shape[-1]:
                    x = F.interpolate(x, size=(infer_size, infer_size), mode="bilinear", antialias=True, align_corners=False)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bf16):
                    lg = model(normalize_and_concat(x, None))
                p = torch.sigmoid(lg.float())
                if p.shape[-1] != mask_size:
                    p = F.interpolate(p, size=(mask_size, mask_size), mode="area")
                q = (p * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()      # SOFT, not binarised
                for k, nm in enumerate(MASK_CACHE_NAMES):                                  # head order == MASK_CACHE_NAMES
                    outs[nm][b0:b1] = q[:, k]
            for nm in MASK_CACHE_NAMES:
                outs[nm].flush()
                C.fsync_path(C.mask_path(cache_root, tag, ds, nm))
            st[s:e] = 1
            st.flush()
            C.fsync_path(st_path)
            print(f"[pool] {ds}: {e}/{n}", flush=True)
        report[ds] = {"n": int(n), "done": bool((np.asarray(st[:n]) == 1).all())}
    atomic_write_json(pdir / "pool_meta.json", {"tag": tag, "checkpoint": str(ckpt_path), "checkpoint_sha256": ck_sha,
                                                "mask_size": mask_size, "infer_size": infer_size,
                                                "input_enhance": enhance_mode,
                                                "representation": "uint8(round(sigmoid*255)) soft probabilities",
                                                "head_order": list(MASK_CACHE_NAMES), "datasets": report})
    return report
