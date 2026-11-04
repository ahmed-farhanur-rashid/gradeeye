"""Optional flip test-time augmentation (script 07, ``--tta flip``). Needs the GPU/CPU model, unlike the rest of 07.

Decode-THEN-average: each view is decoded into a full 5-class distribution (``corn_predict_probas``) and the
distributions are averaged; the prediction is the argmax. Averaging the conditional probabilities and then
applying cumprod would not correspond to any valid joint distribution (kept from the previous pipeline's note).
Views: identity, horizontal, vertical, both flips. Flips act on ALL channels (masks included).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.common.fileio import read_json
from src.data.loader import CacheBatchDataset, SequentialBatchSampler, make_loader
from src.models.corn import corn_predict_probas
from src.models.grader import build_model, get_arch

VIEWS = {"id": (), "h": (3,), "v": (2,), "hv": (2, 3)}


@torch.no_grad()
def tta_class_probs(run_dir: str | Path, split: str, *, views=("id", "h", "v", "hv"), batch_size: int = 32,
                    num_workers: int = 2, device: str | None = None):
    """-> (probs (N,5) float32, labels (N,)) for one finished run and one split."""
    from src.training.engine import BatchPrep, read_fold

    run_dir = Path(run_dir)
    cfg = read_json(run_dir / "config.json")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    arch = cfg["run"]["arch"]
    model = build_model(arch, {**cfg["model"], "pretrained": False}, int(ck["in_chans"])).to(dev)
    model.load_state_dict(ck["ema_state"])
    model.eval()
    spec = get_arch(arch)
    if spec.channels_last and dev.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    df: pd.DataFrame = read_fold(cfg["_data"], cfg["run"]["fold"], split)
    mask_names = tuple(cfg["run"].get("mask_names") or ())
    ds = CacheBatchDataset(df, Path(cfg["_data"]["out_root"]) / "cache", backend=cfg["data"]["backend"],
                           preprocess_mode=cfg["data"]["preprocess_mode"],
                           mask_tag=cfg["data"].get("mask_tag") if mask_names else None, mask_names=mask_names,
                           image_size=int(cfg["_data"]["image_size"]))
    loader = make_loader(ds, SequentialBatchSampler(len(ds), batch_size), num_workers=num_workers,
                         pin_memory=dev.type == "cuda", persistent=False)
    prep = BatchPrep(cfg, dev, 0, spec.channels_last)
    probs, labels = [], []
    bf16 = dev.type == "cuda"
    for batch in loader:
        x, y = prep(batch, train=False)
        acc = 0.0
        for v in views:
            xv = torch.flip(x, VIEWS[v]) if VIEWS[v] else x
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bf16):
                lg = model(xv)
            acc = acc + corn_predict_probas(lg.float())
        probs.append((acc / len(views)).cpu())
        labels.append(y.cpu())
    return torch.cat(probs).numpy().astype(np.float32), torch.cat(labels).numpy()

