#!/usr/bin/env python3
"""Phase 3 — analysis for the redo experiment (resumable, non-destructive).

Stages (run all with no args, or one at a time with `--stage`):

  collect    per-sample predictions for every convnext_tiny row in
             saved/logs/matrix_results.jsonl -> saved/logs/per_sample_new/
             (convnext_tiny only: the other backbones are reported from
             fold-level aggregates, which keeps inference cost sane.)
  bootstrap  1000-resample percentile CIs for QWK / accuracy / macro-F1
             -> saved/logs/bootstrap_new.json
  calibration per-threshold ECE, raw vs per-threshold temperature vs global
             temperature (honest 50/50 CV) -> saved/logs/calibration_new.json
  summary    CSV + markdown tables -> docs/analysis/redo_summary.csv
             and docs/analysis/redo_tables.md

Every stage skips work already on disk; delete the output file to redo it.
Failures in an optional stage are logged to saved/logs/_runbook/phase3_errors.log
but never abort the runbook — the core summary is always written.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import sys
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

MATRIX = REPO / "saved/logs/matrix_results.jsonl"
PRED_DIR = REPO / "saved/logs/per_sample_new"
BOOT_OUT = REPO / "saved/logs/bootstrap_new.json"
CAL_OUT = REPO / "saved/logs/calibration_new.json"
THR_OUT = REPO / "saved/logs/threshold_tuning_new.json"
CSV_OUT = REPO / "docs/analysis/redo_summary.csv"
MD_OUT = REPO / "docs/analysis/redo_tables.md"
ERR_LOG = REPO / "saved/logs/_runbook/phase3_errors.log"

N_BOOT = 1000
PRIMARY_ARCH = "convnext_tiny"


def load_matrix() -> list[dict]:
    if not MATRIX.is_file():
        return []
    rows = []
    for line in MATRIX.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def matrix_gaps() -> tuple[list[str], list[str]]:
    """(job ids with no record, job ids that failed) — see `main`.

    Analysis that silently runs on 60/92 jobs is worse than no analysis: the
    runbook would mark `30_analysis` done and never re-run it. So the ids this
    run *intends* to produce come from scripts/matrix_jobs.py itself — dropping
    a backbone from the ladder means dropping it there, not here.
    """
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        from matrix_jobs import build_jobs
    except Exception:  # noqa: BLE001
        return [], []
    expected = {j["id"] for j in build_jobs()}
    got = {r["id"] for r in load_matrix()}
    missing = sorted(expected - got)
    failed: list[str] = []
    p = REPO / "saved/logs/_runbook/matrix_failures.jsonl"
    if p.is_file():
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            try:
                fid = json.loads(line)["id"]
            except Exception:  # noqa: BLE001
                continue
            if fid in expected and fid not in got:
                failed.append(fid)
    return missing, sorted(set(failed))


def record_key(r: dict) -> str:
    return f"{r['variant']}__{r['arch']}__{r['fold']}__s{r['seed']}"


# ── stage: collect ───────────────────────────────────────────────────────────

def stage_collect(rows: list[dict]) -> dict[str, dict]:
    import torch
    from torch.utils.data import DataLoader
    from src.augmentation.transforms import build_eval_transforms
    from src.data._05_dataset import DRDataset
    from src.models.corn import corn_predict_probas
    from src.training.checkpoint_io import load_model_from_checkpoint

    device = "cuda" if torch.cuda.is_available() else "cpu"
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict] = {}
    # §3/§7 are Block A only (the segmentation-channel ablation).  Block MUST
    # be part of this filter: record_key() is variant__arch__fold__s<seed> and
    # arm A and arm B share exactly that tuple (run_matrix maps a None variant
    # to "baseline_3ch"), so an arm-B row would otherwise find arm A's JSON on
    # disk, skip it, and — if arm A's file were ever missing — silently write
    # arm B's logits under arm A's name.
    todo = [r for r in rows if r["arch"] == PRIMARY_ARCH
            and r["block"] == "A"]
    print(f"collect: {len(todo)} convnext_tiny records "
          f"({sum(1 for r in todo if (PRED_DIR / (record_key(r) + '.json')).is_file())} already present)")
    for i, r in enumerate(todo, 1):
        path = PRED_DIR / (record_key(r) + ".json")
        if path.is_file():
            out[record_key(r)] = json.loads(path.read_text())
            continue
        cp = r["checkpoint"]
        if not Path(cp).is_file():
            print(f"  [{i}/{len(todo)}] SKIP missing checkpoint {cp}")
            continue
        print(f"  [{i}/{len(todo)}] {record_key(r)}", flush=True)
        try:
            model, config = load_model_from_checkpoint(cp, device, use_ema=True)
            img_size = config.get("model", {}).get("img_size")
            # auto-derive seg_dir exactly like src.eval.evaluate does
            seg_dir = None
            if config.get("model", {}).get("in_chans", 3) > 3:
                seen = []
                for pc in (config.get("phases") or {}).values():
                    if isinstance(pc, dict) and pc.get("seg_dir"):
                        if pc["seg_dir"] not in seen:
                            seen.append(pc["seg_dir"])
                if len(seen) == 1:
                    seg_dir = seen[0]
                elif len(seen) > 1:
                    seg_dir = seen
            ds = DRDataset(r["manifest_test"],
                           transform=build_eval_transforms(img_size=img_size),
                           seg_dir=seg_dir)
            dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=2,
                            pin_memory=device.startswith("cuda"))
            logits, labels = [], []
            model.eval()
            with torch.no_grad():
                for x, y in dl:
                    logits.append(model(x.to(device, non_blocking=True)).cpu().numpy())
                    labels.append(y.numpy())
            logits = np.concatenate(logits)
            labels = np.concatenate(labels).astype(int)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -80.0, 80.0)))
            class_probs = corn_predict_probas(torch.from_numpy(logits)).numpy()
            payload = {
                "id": r["id"], "variant": r["variant"], "arch": r["arch"],
                "fold": r["fold"], "seed": r["seed"], "block": r["block"],
                "n_samples": int(len(labels)),
                "true_labels": labels.tolist(),
                "pred_labels": class_probs.argmax(axis=1).tolist(),
                "per_threshold_probs": probs.tolist(),
                "class_probs": class_probs.tolist(),
                "logits": logits.tolist(),
            }
            path.write_text(json.dumps(payload))
            out[record_key(r)] = payload
        except Exception:
            print(f"  FAILED {record_key(r)}")
            _err("collect:" + record_key(r))
    return out


# ── metrics ──────────────────────────────────────────────────────────────────

def qwk(y_true, y_pred, n_classes=5):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(y_true, y_pred, labels=list(range(n_classes)),
                                   weights="quadratic"))


def macro_f1(y_true, y_pred):
    from sklearn.metrics import f1_score
    return float(f1_score(y_true, y_pred, average="macro", labels=list(range(5)),
                          zero_division=0))


def acc(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float((y_true == y_pred).mean())


def bootstrap(y_true, y_pred, n_boot=N_BOOT, seed=0):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    rng = np.random.default_rng(seed)
    stats = {"qwk": [], "accuracy": [], "macro_f1": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        t, p = y_true[idx], y_pred[idx]
        if len(np.unique(t)) < 2:
            continue
        stats["qwk"].append(qwk(t, p))
        stats["accuracy"].append(acc(t, p))
        stats["macro_f1"].append(macro_f1(t, p))
    out = {}
    for k, v in stats.items():
        a = np.asarray(v, dtype=float)
        out[k] = {
            "point": None,
            "lo": float(np.percentile(a, 2.5)) if len(a) else None,
            "hi": float(np.percentile(a, 97.5)) if len(a) else None,
            "mean": float(a.mean()) if len(a) else None,
            "std": float(a.std()) if len(a) else None,
        }
    return out


def stage_bootstrap(preds: dict[str, dict]) -> dict:
    # Written incrementally so an interrupted run resumes where it stopped.
    out = json.loads(BOOT_OUT.read_text()) if BOOT_OUT.is_file() else {}
    for i, (k, d) in enumerate(sorted(preds.items()), 1):
        if k in out:
            continue
        t, p = d["true_labels"], d["pred_labels"]
        b = bootstrap(t, p)
        b["qwk"]["point"] = qwk(t, p)
        b["accuracy"]["point"] = acc(t, p)
        b["macro_f1"]["point"] = macro_f1(t, p)
        out[k] = b
        BOOT_OUT.write_text(json.dumps(out, indent=2))
        print(f"  [{i}/{len(preds)}] {k} QWK={b['qwk']['point']:.4f} "
              f"[{b['qwk']['lo']:.4f}, {b['qwk']['hi']:.4f}]", flush=True)
    print(f"wrote {BOOT_OUT} ({len(out)} records)")
    return out


# ── calibration ──────────────────────────────────────────────────────────────

def _ece(conf, acc_in_bin, n_bin):
    conf, acc_in_bin, n_bin = map(np.asarray, (conf, acc_in_bin, n_bin))
    tot = n_bin.sum()
    if tot == 0:
        return 0.0
    return float((np.abs(conf - acc_in_bin) * n_bin).sum() / tot)


def _bin_stats(p, y, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    conf = np.zeros(n_bins); acc_b = np.zeros(n_bins); n = np.zeros(n_bins)
    for b in range(n_bins):
        m = idx == b
        n[b] = m.sum()
        if n[b]:
            conf[b] = p[m].mean(); acc_b[b] = y[m].mean()
    return conf, acc_b, n


def _fit_temp(logits, y, per_threshold=True):
    """Newton-free 1-D temperature fit by golden-section on NLL."""
    t = np.array([1.0])
    best_t = 1.0
    lo, hi = 0.05, 20.0
    for _ in range(60):
        m1 = lo + (hi - lo) * 0.382
        m2 = lo + (hi - lo) * 0.618
        if _nll(m1, logits, y) < _nll(m2, logits, y):
            hi = m2
        else:
            lo = m1
        best_t = (lo + hi) / 2
    return float(best_t)


def _nll(temp, probs_or_logits, y, is_logit=True):
    if is_logit:
        p = 1.0 / (1.0 + np.exp(-np.clip(probs_or_logits / temp, -80, 80)))
    else:
        p = np.clip(probs_or_logits, 1e-9, 1 - 1e-9)
    y = np.asarray(y).astype(float)
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def stage_calibration(preds: dict[str, dict]) -> dict:
    out = json.loads(CAL_OUT.read_text()) if CAL_OUT.is_file() else {}
    for k, d in sorted(preds.items()):
        if k in out:
            continue
        logits = np.asarray(d["logits"], dtype=float)      # [N,4]
        y_true = np.asarray(d["true_labels"])
        probs = np.asarray(d["per_threshold_probs"], dtype=float)
        # binary target for threshold t: y >= t+1  (thresholds 1..4)
        rec = {"per_threshold": [], "global": None}
        rng = np.random.default_rng(0)
        order = rng.permutation(len(y_true))
        h = len(y_true) // 2
        fit_idx, ev_idx = order[:h], order[h:]
        if len(fit_idx) < 100:
            fit_idx, ev_idx = np.arange(len(y_true)), np.arange(len(y_true))
        for t in range(4):
            y_bin = (y_true >= t + 1).astype(int)
            yb = y_bin[ev_idx]
            p_raw = probs[ev_idx, t]
            c, a, n = _bin_stats(p_raw, yb)
            raw_ece = _ece(c, a, n)
            # per-threshold temperature on the fit half
            th = _fit_temp(logits[fit_idx, t], y_bin[fit_idx])
            p_t = 1.0 / (1.0 + np.exp(-np.clip(logits[ev_idx, t] / th, -80, 80)))
            c, a, n = _bin_stats(p_t, yb)
            pt_ece = _ece(c, a, n)
            rec["per_threshold"].append({
                "threshold": t + 1,
                "prev": float(yb.mean()),
                "ece_raw": raw_ece,
                "temperature": th,
                "ece_per_threshold_t": pt_ece,
                "delta": pt_ece - raw_ece,
            })
        # single global temperature over all 4 thresholds jointly
        all_logits = logits[fit_idx].reshape(-1)
        y_all = np.concatenate([(y_true[fit_idx] >= t + 1).astype(int) for t in range(4)])
        g = _fit_temp(all_logits, y_all)
        eces = []
        for t in range(4):
            yb = (y_true[ev_idx] >= t + 1).astype(int)
            p_g = 1.0 / (1.0 + np.exp(-np.clip(logits[ev_idx, t] / g, -80, 80)))
            c, a, n = _bin_stats(p_g, yb)
            eces.append(_ece(c, a, n))
        rec["global"] = {"temperature": g, "ece_global": float(np.mean(eces))}
        out[k] = rec
        print(f"  {k}: raw={np.mean([r['ece_raw'] for r in rec['per_threshold']]):.4f} "
              f"perT={np.mean([r['ece_per_threshold_t'] for r in rec['per_threshold']]):.4f} "
              f"global={rec['global']['ece_global']:.4f}", flush=True)
    CAL_OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {CAL_OUT}")
    return out


def stage_threshold(preds: dict[str, dict]) -> dict:
    """Decision-boundary tuning — §7 of docs/results.md.

    A single additive bias ``b`` is applied to all K-1 CORN threshold logits
    and the result is decoded by the *same* ``corn_predict_probas`` the eval
    pipeline uses, so only the decision rule changes — no logits, no weights,
    no calibration.

    ``b`` is chosen on a stratified 50% fit half and reported on the untouched
    50% evaluation half (seed 0), and the full-set optimum is reported
    separately as an explicitly optimistic upper bound. The §7 headline number
    is the *evaluation-half* delta, never the in-sample one.
    """
    import torch
    from src.models.corn import corn_predict_probas

    out = json.loads(THR_OUT.read_text()) if THR_OUT.is_file() else {}
    # ±2.0, not August's ±0.4: the first two passes put aptos (3ch) exactly on
    # the boundary at both ±0.40 and ±1.00, i.e. the search was truncated and
    # the reported gain was a lower bound. A wider grid costs nothing here (the
    # evaluation half is untouched, and QWK cannot be gamed by a degenerate
    # constant prediction) and removes that artefact.
    biases = [round(float(b), 2) for b in np.arange(-2.0, 2.001, 0.01)]

    def pred_at(idx: np.ndarray, b: float) -> np.ndarray:
        lg = np.asarray(logits[idx] + b, dtype=np.float32)
        return corn_predict_probas(torch.from_numpy(lg)).numpy().argmax(axis=1)

    for k, d in sorted(preds.items()):
        if k in out:
            continue
        logits = np.asarray(d["logits"], dtype=float)          # [N, K-1]
        y = np.asarray(d["true_labels"], dtype=int)
        if len(y) < 50:
            continue
        rng = np.random.default_rng(0)
        order = rng.permutation(len(y))
        h = len(y) // 2
        fit, ev = order[:h], order[h:]

        def qwk_on(idx: np.ndarray, b: float) -> float:
            return qwk(y[idx], pred_at(idx, b))

        base = qwk_on(np.arange(len(y)), 0.0)
        base_ev = qwk_on(ev, 0.0)

        best_b, best_fit = 0.0, -np.inf
        for b in biases:
            f = qwk_on(fit, b)
            if f > best_fit:
                best_fit, best_b = f, b
        best_ev = qwk_on(ev, best_b)

        in_b, in_q = best_b, -np.inf
        all_idx = np.arange(len(y))
        for b in biases:
            f = qwk_on(all_idx, b)
            if f > in_q:
                in_q, in_b = f, b

        out[k] = {
            "variant": d["variant"], "fold": d["fold"], "arch": d["arch"],
            "seed": d["seed"], "block": d["block"], "n": int(len(y)),
            "qwk_baseline": base,
            "qwk_baseline_ev": base_ev,
            "best_bias": best_b,
            "qwk_tuned_fit": best_fit,
            "qwk_tuned_ev": best_ev,
            "delta_qwk_ev": best_ev - base_ev,
            "in_sample_best_bias": in_b,
            "qwk_in_sample": in_q,
            "delta_qwk_in_sample": in_q - base,
            "bias_at_boundary": bool(abs(best_b) >= 1.999),
        }
        print(f"  {k}: bias {best_b:+.2f}  eval-half QWK {base_ev:.4f} -> "
              f"{best_ev:.4f} (Δ {best_ev - base_ev:+.4f}; full-set baseline "
              f"{base:.4f}; in-sample {in_q:.4f})", flush=True)
    THR_OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {THR_OUT}")
    return out


# ── summary ──────────────────────────────────────────────────────────────────

def stage_summary(rows: list[dict], boot: dict) -> None:
    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    agg: dict[tuple, list[dict]] = {}
    for r in rows:
        agg.setdefault((r["block"], r["variant"], r["arch"], r["split"], r["seed"]),
                       []).append(r)

    fieldnames = ["block", "variant", "arch", "split", "seed", "n_folds",
                  "qwk_mean", "qwk_std", "qwk_min", "qwk_max",
                  "acc_mean", "f1_mean", "auc_mean", "n_samples_total"]
    table_rows = []
    for key, rs in sorted(agg.items()):
        qwks = [r["metrics"]["qwk"] for r in rs]
        accs = [r["metrics"]["accuracy"] for r in rs]
        f1s = [r["metrics"]["macro_f1"] for r in rs]
        aucs = [r["metrics"].get("macro_auc_roc") or 0.0 for r in rs]
        table_rows.append({
            "block": key[0], "variant": key[1], "arch": key[2],
            "split": key[3], "seed": key[4], "n_folds": len(rs),
            "qwk_mean": round(float(np.mean(qwks)), 4),
            "qwk_std": round(float(np.std(qwks)), 4),
            "qwk_min": round(float(np.min(qwks)), 4),
            "qwk_max": round(float(np.max(qwks)), 4),
            "acc_mean": round(float(np.mean(accs)), 4),
            "f1_mean": round(float(np.mean(f1s)), 4),
            "auc_mean": round(float(np.mean(aucs)), 4),
            "n_samples_total": sum(r["n_samples"] for r in rs),
        })
    with open(CSV_OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(table_rows)
    print(f"wrote {CSV_OUT} ({len(table_rows)} rows)")

    # ── markdown ──
    lines = ["# Redo experiment — generated tables", "",
             f"_generated {datetime.datetime.now().isoformat()} from "
             f"`saved/logs/matrix_results.jsonl`_", ""]

    def block(title, rows_):
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| variant | arch | split | seed | folds | QWK mean±std | min | max | acc | macro-F1 | AUC |")
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows_:
            lines.append(
                f"| {r['variant']} | {r['arch']} | {r['split']} | {r['seed']} | "
                f"{r['n_folds']} | {r['qwk_mean']:.4f}±{r['qwk_std']:.4f} | "
                f"{r['qwk_min']:.4f} | {r['qwk_max']:.4f} | {r['acc_mean']:.4f} | "
                f"{r['f1_mean']:.4f} | {r['auc_mean']:.4f} |")
        lines.append("")

    block("Block A — segmentation-channel delta (balanced splits)",
          [r for r in table_rows if r["block"] == "A"])
    block("Block B — class-imbalance arms (arm A = balanced 3ch rows above)",
          [r for r in table_rows if r["block"] == "B"])
    block("Block C — seed sensitivity",
          [r for r in table_rows if r["block"] == "C"])

    # per-fold detail
    lines += ["## Per-fold detail", "",
              "| id | variant | arch | fold | seed | n | QWK | acc | macro-F1 | AUC |",
              "|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(rows, key=lambda x: (x["block"], x["arch"], x["variant"],
                                         x["fold"], x["seed"])):
        m = r["metrics"]
        ci = boot.get(record_key(r), {}).get("qwk", {})
        ci_s = ""
        if ci.get("lo") is not None:
            ci_s = f" [{ci['lo']:.3f},{ci['hi']:.3f}]"
        lines.append(f"| {r['id']} | {r['variant']} | {r['arch']} | {r['fold']} | "
                     f"{r['seed']} | {r['n_samples']} | {m['qwk']:.4f}{ci_s} | "
                     f"{m['accuracy']:.4f} | {m['macro_f1']:.4f} | "
                     f"{m.get('macro_auc_roc', 0):.4f} |")
    lines.append("")

    # headline contrasts
    lines += ["## Headline contrasts", ""]
    # Arm A and arm B share variant "baseline_3ch" (run_matrix maps a None
    # variant to "baseline_3ch"); only `block` separates them, so filter on it.
    def find(block, variant, arch=PRIMARY_ARCH, seed=42):
        return [r for r in rows if r["block"] == block
                and r["variant"] == variant and r["arch"] == arch
                and r["seed"] == seed]
    for name, blk, v in [("3ch (arm A, balanced)", "A", "baseline_3ch"),
                         ("4ch union", "A", "four_ch_union"),
                         ("7ch per-lesion", "A", "seven_ch_lesions"),
                         ("3ch unbalanced (arm B)", "B", "baseline_3ch"),
                         ("arm C capped sampler", "B", "arm_c_capped_sampler")]:
        rs = find(blk, v)
        if not rs:
            lines.append(f"- **{name}**: no rows yet")
            continue
        qw = [r["metrics"]["qwk"] for r in rs]
        fl = [r["metrics"]["macro_f1"] for r in rs]
        lines.append(f"- **{name}** ({len(rs)}/4 folds): QWK {np.mean(qw):.4f}±{np.std(qw):.4f}, "
                     f"macro-F1 {np.mean(fl):.4f}±{np.std(fl):.4f}")
    lines.append("")

    MD_OUT.write_text("\n".join(lines))
    print(f"wrote {MD_OUT}")


def _err(where: str) -> None:
    ERR_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(ERR_LOG, "a") as f:
        f.write(f"\n===== {datetime.datetime.now().isoformat()} :: {where}\n")
        f.write(traceback.format_exc())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["collect", "bootstrap", "calibration",
                                        "threshold", "summary", "all"],
                    default="all")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="analyse whatever records exist, even if jobs are "
                         "missing or failed (a partial results table will be "
                         "written and never revisited — off for the runbook)")
    args = ap.parse_args()

    rows = load_matrix()
    print(f"matrix records: {len(rows)}")

    missing, failed = matrix_gaps()
    if (missing or failed or not rows) and not args.allow_incomplete:
        print(f"REFUSING: {len(missing)} job(s) have no record, "
              f"{len(failed)} job(s) failed, {len(rows)} record(s) present.")
        for label, ids in (("no record", missing), ("failed", failed)):
            for j in ids[:25]:
                print(f"  {label}: {j}")
            if len(ids) > 25:
                print(f"  ... {len(ids) - 25} more")
        marker = REPO / "saved/logs/_runbook/done/20_matrix"
        if marker.is_file():
            marker.unlink()
            print(f"removed {marker.relative_to(REPO)} so that "
                  f"scripts/runbook.sh retries the matrix first")
        return 1

    if not rows:
        print("nothing to analyse yet")
        return 1

    preds: dict[str, dict] = {}
    boot: dict = {}

    if args.stage in ("collect", "all", "bootstrap", "calibration",
                      "threshold"):
        try:
            preds = stage_collect(rows)
        except Exception:
            _err("collect")
            traceback.print_exc()

    if args.stage in ("bootstrap", "all") and preds:
        try:
            boot = stage_bootstrap(preds)
        except Exception:
            _err("bootstrap")
            traceback.print_exc()
    elif BOOT_OUT.is_file():
        boot = json.loads(BOOT_OUT.read_text())

    if args.stage in ("calibration", "all") and preds:
        try:
            stage_calibration(preds)
        except Exception:
            _err("calibration")
            traceback.print_exc()

    if args.stage in ("threshold", "all") and preds:
        try:
            stage_threshold(preds)
        except Exception:
            _err("threshold")
            traceback.print_exc()

    if args.stage in ("summary", "all"):
        try:
            stage_summary(rows, boot)
        except Exception:
            _err("summary")
            traceback.print_exc()
            return 1

    if ERR_LOG.is_file():
        print(f"\nWARN: some optional stages failed — see {ERR_LOG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
