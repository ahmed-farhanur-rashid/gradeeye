"""Training engine: two-phase CORN training of ONE run (arch x fold x seed x stage), step-based.

Everything that decides *which* runs happen (matrix, skipping, DONE token, locking) lives in
``runfolder.py`` / ``cli.py``; this module only knows how to train one run into an (empty) folder and
returns the natural end ("early_stop" | "max_steps"). It never writes DONE.json.

Phases (lengths in OPTIMISER steps)
  1  linear probe  : backbone fully frozen INCLUDING norm layers (eval mode); head only, ``head_lr_phase1``
  2  fine-tune     : everything trainable; scaled per-arch LRs; early stopping on validation QWK
Validation every ``eval_every`` steps with the EMA weights; best EMA checkpoint (by val QWK) -> best.pt.
At a natural end the best checkpoint is evaluated ONCE on id_test and ood_test (never used for selection)
and raw CORN logits for val / id_test / ood_test are saved.

Speed: no per-step ``.item()`` (loss/grad-norm stay on the GPU, read every ``log_every`` steps), no per-step file
writes, fused AdamW, foreach EMA, bf16 autocast, TF32, torch.compile, channels_last, pinned memory, persistent
workers, uint8 batches augmented on the GPU, checkpoints only at best (+ end if ``save_last``).
"""
from __future__ import annotations

import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.common.config import config_hash
from src.common.fileio import atomic_torch_save, atomic_write_json, env_info, git_info, sha256_file
from src.data.balanced import load_balanced
from src.data.loader import CacheBatchDataset, InfiniteBatchSampler, SequentialBatchSampler, make_loader
from src.eval.metrics import compute_all_metrics, compute_confusion_matrix, quadratic_weighted_kappa
from src.losses.corn_loss import corn_loss, corn_loss_mixup
from src.models.corn import corn_predict, corn_predict_probas
from src.models.grader import build_model, get_arch
from src.training.augment import (GPUAugment, masks_u8_to_float, mixup_batch, normalize_and_concat,
                                  resize_batch, rgb_u8_to_float)
from src.training.batch_sizes import resolve_batch, scaled_lrs
from src.training.display import RunUI
from src.training.ema import ModelEMA
from src.training.imbalance import check_imbalance_config, class_weight_table_from_train, sampling_weights
from src.training.optimizers import build_optimizer, lr_factor, set_lr
from src.training.profiling import GpuUtilSampler, WaitTimer, data_bound_verdict

NUM_CLASSES = 5
SELECT_METRICS = ("qwk", "qwk_per_source_mean")
LOG_COLUMNS = ["step", "phase", "kind", "loss", "lr_head", "lr_backbone", "val_qwk", "val_qwk_per_source_mean",
               "val_loss", "val_acc", "val_macro_f1", "elapsed_sec", "data_wait_sec", "imgs_per_sec"]


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_backends(speed: dict) -> None:
    if speed.get("tf32", True):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = bool(speed.get("cudnn_benchmark", True))
    try:
        from torch import _dynamo as dynamo
        dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 64)
    except Exception:  # noqa: BLE001
        pass


def _clean(o):
    """NaN/inf -> None, numpy -> python (so metrics.json is strict JSON)."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if (math.isnan(o) or math.isinf(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def fold_dir(data_cfg: dict, fold: str) -> Path:
    return Path(data_cfg["out_root"]) / "folds" / fold


def read_fold(data_cfg: dict, fold: str, name: str) -> pd.DataFrame:
    return pd.read_csv(fold_dir(data_cfg, fold) / f"{name}.csv", dtype={"image_id": str})


def subsample_df(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Smoke-mode subset: up to n rows, taking rows of every class when possible (deterministic)."""
    if len(df) <= n:
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    parts, per = [], max(1, n // NUM_CLASSES)
    for c in sorted(df["label"].unique()):
        idx = np.flatnonzero(df["label"].to_numpy() == c)
        parts.append(rng.choice(idx, size=min(per, len(idx)), replace=False))
    sel = np.concatenate(parts)
    if len(sel) < n:
        rest = np.setdiff1d(np.arange(len(df)), sel)
        sel = np.concatenate([sel, rng.choice(rest, size=min(n - len(sel), len(rest)), replace=False)])
    return df.iloc[np.sort(sel)].reset_index(drop=True)


def prepare_frames(cfg: dict) -> dict:
    """Load the fold manifests (+ smoke subsetting, extra grading sets, balanced artefacts)."""
    run, dcfg = cfg["run"], cfg["_data"]
    fold, pool = run["fold"], run["pool"]
    smoke = bool(cfg.get("_smoke"))
    train_base = read_fold(dcfg, fold, "train")
    info: dict = {}
    balanced_method = cfg["balanced"]["method"]
    balanced = None
    if pool == "balanced":
        balanced = load_balanced(dcfg["out_root"], fold, balanced_method, cfg["balanced"]["max_ratio"], train_base)
        info["balanced_meta"] = balanced["meta"]
        train_base = balanced["train_df"] if balanced_method == "downsample" else train_base
    extras = list(cfg["data"].get("extra_grading_sets") or [])
    train = train_base
    if extras:
        ex = read_fold(dcfg, fold, "extra_train")
        ex = ex[ex["source"].isin(extras)]
        train = pd.concat([train_base, ex], ignore_index=True)
        info["extra_grading_sets"] = {s: int((ex["source"] == s).sum()) for s in extras}
    val = read_fold(dcfg, fold, "val")
    if cfg.get("_pilot"):
        # PILOT: validation-only. The test manifests are not even opened.
        id_test = ood = train.iloc[0:0]
    else:
        id_test, ood = (read_fold(dcfg, fold, n) for n in ("id_test", "ood_test"))
    recompute = bool(smoke or extras)
    if smoke:
        sm = cfg["_smoke"]
        s = int(run["seed"])
        train, val = subsample_df(train, sm["n_train"], s), subsample_df(val, sm["n_eval"], s)
        if not cfg.get("_pilot"):
            id_test, ood = subsample_df(id_test, sm["n_eval"], s), subsample_df(ood, sm["n_eval"], s)
    art_w = None
    if balanced is not None and balanced_method == "sampler" and not recompute:
        art_w = balanced["weights"]
    return {"train": train.reset_index(drop=True), "val": val, "id_test": id_test, "ood_test": ood,
            "balanced_artifact_weights": art_w, "recompute_balanced": recompute, "info": info}


# --------------------------------------------------------------------------- #
# batch preparation (shared by train / eval)
# --------------------------------------------------------------------------- #
class BatchPrep:
    def __init__(self, cfg: dict, device: torch.device, seed: int, channels_last: bool):
        self.device, self.cl = device, channels_last and device.type == "cuda"
        self.size = int(cfg["model"]["img_size"])
        self.res = cfg["data"].get("resolution_override")
        aug_cfg = cfg.get("aug", {})
        self.aug_device = torch.device("cpu") if aug_cfg.get("device", "gpu") == "cpu" else device
        self.aug = GPUAugment(aug_cfg, self.aug_device, seed)

    def _finish(self, rgb255, masks, train: bool):
        if train:
            rgb255, masks = self.aug(rgb255, masks)
        x = normalize_and_concat(rgb255, masks).to(self.device, non_blocking=True)
        x = resize_batch(x, self.res)
        return x.contiguous(memory_format=torch.channels_last) if self.cl else x

    def __call__(self, batch: dict, train: bool):
        d = self.aug_device if train else self.device
        rgb = rgb_u8_to_float(batch["rgb"].to(d, non_blocking=True))
        masks = masks_u8_to_float(None if batch["masks"] is None else batch["masks"].to(d, non_blocking=True), self.size)
        y = batch["labels"].to(self.device, non_blocking=True)
        return self._finish(rgb, masks, train), y


@torch.no_grad()
def predict_logits(fwd, loader, prep: BatchPrep, eval_bs: int, device: torch.device, bf16: bool):
    """Raw CORN logits (N, 4) + labels (N,) in dataset order. One host sync at the end."""
    outs, ys = [], []
    for batch in loader:
        x, y = prep(batch, train=False)
        b = x.shape[0]
        if b < eval_bs:                                           # static shape for torch.compile
            x = torch.cat([x, x[-1:].expand(eval_bs - b, *x.shape[1:])], dim=0)
            if prep.cl:
                x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            lg = fwd(x)
        outs.append(lg[:b].float())
        ys.append(y[:b])
    return torch.cat(outs).cpu().numpy(), torch.cat(ys).cpu().numpy()


def split_metrics(logits: np.ndarray, labels: np.ndarray, sources: np.ndarray | None = None) -> dict:
    t = torch.from_numpy(logits)
    pred = corn_predict(t).numpy()
    proba = corn_predict_probas(t).numpy()
    m = compute_all_metrics(labels, pred, proba)
    m["confusion_matrix"] = compute_confusion_matrix(labels, pred).tolist()
    m["n"] = int(len(labels))
    if sources is not None:
        src_arr = np.asarray(sources, dtype=str)
        per_src: dict[str, float] = {}
        for s in sorted(set(src_arr.tolist())):
            mask = src_arr == s
            if mask.sum() > 0:
                q_s = float(quadratic_weighted_kappa(labels[mask], pred[mask]))
                per_src[s] = q_s if q_s == q_s else 0.0
        m["per_source_qwk"] = per_src
        m["qwk_per_source_mean"] = float(np.mean(list(per_src.values()))) if per_src else float("nan")
    return m


def _save_logits(path: Path, logits: np.ndarray, labels: np.ndarray, df: pd.DataFrame) -> None:
    pids = df["patient_id"].fillna(df["image_id"]).to_numpy().astype(str) if "patient_id" in df.columns \
        else df["image_id"].to_numpy().astype(str)
    np.savez(path, logits=logits.astype(np.float32), labels=labels.astype(np.int64),
             image_id=df["image_id"].to_numpy().astype(str), source=df["source"].to_numpy().astype(str),
             patient_id=pids, cache_row=df["cache_row"].to_numpy().astype(np.int64))


def _write_meta(run_dir: Path, meta: dict) -> None:
    atomic_write_json(run_dir / "meta.json", _clean(meta))


# --------------------------------------------------------------------------- #
# the run
# --------------------------------------------------------------------------- #
def train_run(cfg: dict, run_dir: str | Path) -> str:
    run_dir = Path(run_dir)
    run = cfg["run"]
    arch, fold, seed, pool = run["arch"], run["fold"], int(run["seed"]), run["pool"]
    dcfg = cfg["_data"]
    profile = bool(cfg.get("_profile"))
    t_start = time.time()

    check_imbalance_config(pool, cfg["imbalance_fix"], cfg["balanced"]["method"])
    want_cuda = torch.cuda.is_available() and cfg["speed"].get("device", "auto") != "cpu"
    device = torch.device("cuda" if want_cuda else "cpu")
    seed_everything(seed)
    setup_backends(cfg["speed"])
    spec = get_arch(arch)
    bf16 = bool(cfg["speed"].get("bf16", True))

    # ---- data ------------------------------------------------------------------------------ #
    fr = prepare_frames(cfg)
    train_df, val_df, id_df, ood_df = fr["train"], fr["val"], fr["id_test"], fr["ood_test"]
    bs = resolve_batch(cfg, arch)
    mask_names = tuple(run.get("mask_names") or ())
    dkw = dict(backend=cfg["data"]["backend"], preprocess_mode=cfg["data"]["preprocess_mode"],
               mask_tag=cfg["data"].get("mask_tag") if mask_names else None, mask_names=mask_names,
               image_size=int(dcfg["image_size"]))
    cache_root = Path(dcfg["out_root"]) / "cache"
    train_ds, val_ds = (CacheBatchDataset(d, cache_root, **dkw) for d in (train_df, val_df))
    if mask_names:
        for d in (train_ds, val_ds):
            d.verify_masks_exist()

    # ---- imbalance ------------------------------------------------------------------------- #
    weights = sampling_weights(
        pool, cfg["imbalance_fix"], train_df["label"].to_numpy(), train_df["source"].to_numpy(),
        balanced_artifact_weights=fr["balanced_artifact_weights"], balanced_max_ratio=cfg["balanced"]["max_ratio"],
        dataset_balanced_sampling=bool(cfg["data"].get("dataset_balanced_sampling")),
        recompute_balanced=fr["recompute_balanced"])
    cw_table = None
    cw_pos_over_neg = None
    if cfg["imbalance_fix"] == "class_weights":
        cw_table = class_weight_table_from_train(train_df["label"].to_numpy(), cfg["class_weight"]["method"],
                                                 float(cfg["class_weight"]["beta"]))      # TRAIN pool only
        cw_pos_over_neg = [float(w[1] / w[0]) for w in cw_table]
    cw_dev = None if cw_table is None else torch.as_tensor(cw_table, dtype=torch.float32, device=device)

    # ---- schedule / lr ----------------------------------------------------------------------- #
    sch = dict(cfg["schedule"])
    sch.update((sch.get("steps_by_fold") or {}).get(fold, {}))
    select_metric = str(sch.get("select_metric", "qwk"))
    if select_metric not in SELECT_METRICS:
        raise ValueError(f"schedule.select_metric must be one of {SELECT_METRICS}, got {select_metric!r}")
    p1, p2 = int(sch["phase1_steps"]), int(sch["phase2_max_steps"])
    eval_every, patience, min_p2 = int(sch["eval_every"]), int(sch["patience"]), int(sch["min_phase2_steps"])
    log_every = int(sch["log_every"])
    lrs = scaled_lrs(cfg["lr_recipe"], bs["effective"])
    ocfg = cfg["optim"]
    ld = ocfg["layerwise_lr_decay"]
    layer_decay = float(ld["factor"]) if ld.get("enabled") else None

    # ---- model ------------------------------------------------------------------------------- #
    model = build_model(arch, cfg["model"], int(run["in_chans"])).to(device)
    if spec.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    ema = ModelEMA(model, float(ocfg["ema_decay"]))
    fwd = torch.compile(model, mode=cfg["speed"].get("compile_mode", "default")) \
        if (cfg["speed"].get("compile", True) and device.type == "cuda") else model
    prep = BatchPrep(cfg, device, seed, spec.channels_last)
    np_rng = np.random.default_rng(seed + 7)

    total_micro = (p1 + p2) * bs["accum"]
    sampler = InfiniteBatchSampler(len(train_ds), bs["micro"], weights=weights, num_samples=len(train_ds),
                                   seed=seed, max_batches=total_micro)
    nw = int(cfg["data"]["num_workers"])
    pin = bool(cfg["speed"].get("pin_memory", True)) and device.type == "cuda"
    loader = make_loader(train_ds, sampler, num_workers=nw, pin_memory=pin,
                         prefetch_factor=int(cfg["data"].get("prefetch_factor", 4)), persistent=True)
    val_loader = make_loader(val_ds, SequentialBatchSampler(len(val_ds), bs["eval_micro"]),
                             num_workers=min(nw, 2), pin_memory=pin, persistent=True)

    meta = {"status": "running", "run": run, "config_hash": config_hash(_clean(cfg)), "git": git_info("."),
            "env": env_info(), "split_seed": dcfg["split_seed"], "seed": seed, "device": str(device),
            "batch": bs, "lrs": lrs, "schedule": sch, "select_metric": select_metric,
            "n_train": len(train_df), "n_val": len(val_df),
            "n_id_test": len(id_df), "n_ood_test": len(ood_df),
            "train_class_counts": np.bincount(train_df["label"].to_numpy(), minlength=NUM_CLASSES).tolist(),
            "imbalance_fix": cfg["imbalance_fix"], "pool": pool,
            "class_weight_method": cfg["class_weight"]["method"] if cw_table is not None else None,
            "class_weight_table": None if cw_table is None else cw_table.tolist(),
            "w_pos_over_w_neg": cw_pos_over_neg,
            "sampler": "weighted_with_replacement" if weights is not None else "permutation",
            "data_info": fr["info"], "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    fd = fold_dir(dcfg, fold)
    hashed = ("train", "val") if cfg.get("_pilot") else ("train", "val", "id_test", "ood_test")
    meta["manifest_sha256"] = {n: sha256_file(fd / f"{n}.csv") for n in hashed}
    _write_meta(run_dir, meta)
    atomic_write_json(run_dir / "config.json", _clean({k: v for k, v in cfg.items()}))

    ui = RunUI()
    ui.run_header(stage=run["stage"], variant=run["variant"], arch=arch, fold=fold, seed=seed,
                  device=str(device), bf16=bf16,
                  compile_on=bool(cfg["speed"].get("compile", True) and device.type == "cuda"),
                  effective=bs["effective"], micro=bs["micro"], accum=bs["accum"],
                  p1=p1, p2=p2, select_metric=select_metric,
                  n_train=len(train_df), n_val=len(val_df), n_id=len(id_df), n_ood=len(ood_df),
                  masks=mask_names, pilot=bool(cfg.get("_pilot")), smoke=bool(cfg.get("_smoke")),
                  profile=profile)

    log_path = run_dir / "train_log.csv"
    log_f = open(log_path, "w", newline="")
    log_w = csv.DictWriter(log_f, fieldnames=LOG_COLUMNS)
    log_w.writeheader()
    pending_rows: list[dict] = []

    timer = WaitTimer()
    sampler_gpu = None
    val_sources = val_df["source"].to_numpy()
    best = {"score": -2.0, "select_metric": select_metric, "qwk": -2.0, "qwk_per_source_mean": -2.0,
            "step": -1, "phase": 0}
    natural_end = None
    step = 0
    it = iter(loader)
    try:
        for phase in (1, 2):
            n_steps = p1 if phase == 1 else p2
            if n_steps <= 0:
                continue
            model.set_backbone_frozen(phase == 1)
            opt, _ = build_optimizer(model, phase, head_lr=float(ocfg["head_lr_phase1"]) if phase == 1 else lrs["head_lr"],
                                     backbone_lr=lrs["backbone_lr"], weight_decay=float(ocfg["weight_decay"]),
                                     layer_decay=layer_decay if phase == 2 else None,
                                     fused=bool(cfg["speed"].get("fused_adamw", True)))
            params = [p for p in model.parameters() if p.requires_grad]
            warm = int(sch["phase1_warmup_steps"] if phase == 1 else sch["phase2_warmup_steps"])
            ui.phase_start(phase=phase, n_steps=n_steps, warmup=warm, frozen=(phase == 1),
                           head_lr=float(ocfg["head_lr_phase1"]) if phase == 1 else lrs["head_lr"],
                           backbone_lr=None if phase == 1 else lrs["backbone_lr"],
                           total_steps=p1 + p2)
            bad = 0
            model.train()
            loss_sum = torch.zeros((), device=device)
            n_logged = 0
            for s in range(n_steps):
                lr_h, lr_b = set_lr(opt, lr_factor(s, warm, n_steps))
                for _ in range(bs["accum"]):
                    batch = timer.timed_next(it)
                    x, y = prep(batch, train=True)
                    if cfg["mixup"]["enabled"]:
                        x, ya, yb, lam = mixup_batch(x, y, float(cfg["mixup"]["alpha"]), np_rng)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                        logits = fwd(x)
                    if cfg["mixup"]["enabled"]:
                        loss = corn_loss_mixup(logits, ya, yb, lam, NUM_CLASSES, cw_dev)
                    else:
                        loss = corn_loss(logits, y, NUM_CLASSES, cw_dev)
                    (loss / bs["accum"]).backward()
                    loss_sum += loss.detach() / bs["accum"]
                if ocfg["grad_clip"]:
                    torch.nn.utils.clip_grad_norm_(params, float(ocfg["grad_clip"]), foreach=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
                ema.update(model)
                step += 1
                n_logged += 1
                ui.on_step(step)

                if profile and step == int(cfg["_profile"]["warmup_steps"]):      # exclude compile warm-up
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    timer = WaitTimer()
                    sampler_gpu = GpuUtilSampler().start()

                if step % log_every == 0:                                         # the ONLY periodic host sync
                    lv = float((loss_sum / n_logged).item())
                    if not math.isfinite(lv):
                        raise FloatingPointError(f"non-finite training loss at step {step}")
                    ips = timer.batches * bs["micro"] / max(time.perf_counter() - timer.t0, 1e-9)
                    pending_rows.append({"step": step, "phase": phase, "kind": "train", "loss": lv, "lr_head": lr_h,
                                         "lr_backbone": lr_b, "elapsed_sec": time.time() - t_start,
                                         "data_wait_sec": timer.wait, "imgs_per_sec": ips})
                    loss_sum.zero_()
                    n_logged = 0

                if profile:
                    continue
                last_of_phase = (s == n_steps - 1)
                if step % eval_every == 0 or last_of_phase:
                    ema.swap_in(model)
                    model.eval()
                    lg, lab = predict_logits(fwd, val_loader, prep, bs["eval_micro"], device, bf16)
                    ema.swap_out(model)
                    model.train()
                    m = split_metrics(lg, lab, val_sources)
                    qwk = m["qwk"] if m["qwk"] == m["qwk"] else -1.0
                    qwk_src = m.get("qwk_per_source_mean", float("nan"))
                    qwk_src = qwk_src if qwk_src == qwk_src else -1.0
                    sel_score = qwk if select_metric == "qwk" else qwk_src
                    vloss = float(corn_loss(torch.from_numpy(lg), torch.from_numpy(lab), NUM_CLASSES).item())
                    pending_rows.append({"step": step, "phase": phase, "kind": "val", "val_qwk": qwk,
                                         "val_qwk_per_source_mean": qwk_src,
                                         "val_loss": vloss, "val_acc": m["accuracy"], "val_macro_f1": m["macro_f1"],
                                         "lr_head": lr_h, "lr_backbone": lr_b, "elapsed_sec": time.time() - t_start})
                    improved = sel_score > best["score"] + 1e-9
                    if improved:
                        best = {"score": sel_score, "select_metric": select_metric, "qwk": qwk,
                                "qwk_per_source_mean": qwk_src, "per_source_qwk": m.get("per_source_qwk"),
                                "step": step, "phase": phase}
                        sd = {k: v.detach().cpu() for k, v in ema.state_dict().items()}
                        atomic_torch_save({"ema_state": sd, "step": step, "phase": phase, "val_qwk": qwk,
                                           "val_qwk_per_source_mean": qwk_src, "select_metric": select_metric,
                                           "arch": arch, "in_chans": int(run["in_chans"]),
                                           "img_size": int(cfg["model"]["img_size"]),
                                           "config_hash": meta["config_hash"]}, run_dir / "best.pt")
                    ui.on_eval(step=step, total=p1 + p2, phase=phase, qwk=qwk, qwk_src=qwk_src,
                               macro_f1=float(m["macro_f1"]), improved=improved, best=best,
                               elapsed=time.time() - t_start)
                    if phase == 2:
                        bad = 0 if improved else bad + 1
                    for r in pending_rows:
                        log_w.writerow(r)
                    pending_rows.clear()
                    log_f.flush()
                    if phase == 2 and (s + 1) >= min_p2 and bad >= patience:
                        natural_end = "early_stop"
                        ui.early_stop(patience=patience, best=best, elapsed=time.time() - t_start)
                        break
            if natural_end:
                break
            if phase == 1:
                ema.reset(model)                                   # do not drag phase-1 weights into fine-tuning
        if natural_end is None:
            natural_end = "max_steps"
        for r in pending_rows:
            log_w.writerow(r)
        pending_rows.clear()
        log_f.flush()
        if not profile:
            ui.finish(natural_end=natural_end, best=best, wall=time.time() - t_start)
    finally:
        ui.shutdown()
        log_f.close()
        del it
        del loader, val_loader

    if profile:
        if device.type == "cuda":
            torch.cuda.synchronize()
        gpu = sampler_gpu.stop() if sampler_gpu else {}
        summ = timer.summary(bs["micro"])                                 # one fetch == one micro-batch
        prof = {**summ, **gpu, "micro_batch": bs["micro"], "accum": bs["accum"], "workers": nw,
                "verdict": data_bound_verdict(summ["data_wait_frac"], gpu.get("gpu_util_mean_pct"))}
        atomic_write_json(run_dir / "profile.json", _clean(prof))
        print("PROFILE:", prof["verdict"], f"({prof['images_per_sec']:.1f} img/s)")
        return natural_end

    if cfg.get("_pilot"):
        rows = pd.read_csv(log_path)
        v = rows[rows["kind"] == "val"]
        atomic_write_json(run_dir / "pilot_summary.json", _clean({
            "arch": arch, "fold": fold, "seed": seed, "best": best, "n_steps": step, "n_val_evals": int(len(v)),
            "last_val_qwk": float(v["val_qwk"].iloc[-1]) if len(v) else None,
            "steps_since_best_at_end": step - best["step"],
            "hint": ("best step close to the end -> phase2_max_steps too short; best step early and QWK flat/falling "
                     "after it -> set phase2_max_steps ~ 1.5x the best step and patience >= 3 eval intervals. "
                     "Decide per backbone; do NOT tune on id_test/ood_test."),
            "touched_test_sets": False}))
        return natural_end

    # ---- end of run: evaluate the BEST EMA checkpoint once -------------------------------------- #
    if best["step"] < 0:
        raise RuntimeError("no validation evaluation happened; refusing to finish a run without a best checkpoint")
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    ema.load_state_dict({k: v.to(device) for k, v in ck["ema_state"].items()})
    ema.swap_in(model)
    model.eval()
    results, files = {}, {}
    splits = {"val": val_df, "id_test": id_df, "ood_test": ood_df}
    for name, df in splits.items():
        ds = CacheBatchDataset(df, cache_root, **dkw)
        ld_ = make_loader(ds, SequentialBatchSampler(len(ds), bs["eval_micro"]), num_workers=min(nw, 2),
                          pin_memory=pin, persistent=False)
        lg, lab = predict_logits(fwd, ld_, prep, bs["eval_micro"], device, bf16)
        del ld_
        _save_logits(run_dir / f"{name}_logits.npz", lg, lab, df)
        results[name] = split_metrics(lg, lab, df["source"].to_numpy())
        files[name] = f"{name}_logits.npz"
    ema.swap_out(model)
    if cfg["speed"].get("save_last", False):
        atomic_torch_save({"model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "step": step},
                          run_dir / "last.pt")
    atomic_write_json(run_dir / "metrics.json", _clean({
        "best": best, "natural_end": natural_end, "n_steps": step,
        "selection": f"val {select_metric} (EMA weights; ood_test is never used for any selection)",
        "select_metric": select_metric,
        "val": results["val"], "id_test": results["id_test"], "ood_test": results["ood_test"],
        "note": "id_test/ood_test evaluated once at the end with the best-val EMA checkpoint; never used for selection."}))
    meta.update({"status": "finished", "natural_end": natural_end, "n_steps": step, "best": best,
                 "wall_sec": time.time() - t_start, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "peak_gpu_mem_gib": (torch.cuda.max_memory_allocated() / 2**30) if device.type == "cuda" else None})
    _write_meta(run_dir, meta)
    ui.summary(stage=run["stage"], arch=arch, fold=fold, seed=seed, natural_end=natural_end, best=best,
               wall=time.time() - t_start, val_qwk=float(results["val"]["qwk"]),
               id_qwk=float(results["id_test"]["qwk"]), ood_qwk=float(results["ood_test"]["qwk"]),
               select_metric=select_metric)
    return natural_end
