#!/usr/bin/env python
"""07_evaluate.py - metrics from SAVED logits (no GPU unless --tta flip), seed ensembles reported separately.

Reads every COMPLETE run (valid DONE.json, hashes re-verified unless --no-verify) under
runs/<stage>/<arch>/<fold>/seed_<s>/ and writes under results/eval/:
  single_model_metrics.csv   one row per (stage, arch, fold, seed, split, tta):
                             QWK, accuracy, macro-F1, per-class recall/F1/precision,
                             AUROC for referable DR (y >= 2, i.e. y > 1) and per threshold (auroc_gt_0..3),
                             plus 95% bootstrap CIs (qwk_lo/hi, accuracy_lo/hi, macro_f1_lo/hi).
  id_vs_ood_gap.csv          per-(stage, arch, fold, seed, tta) comparison of id_test vs ood_test
                             and their generalization gap (id_test - ood_test) for QWK, accuracy,
                             macro-F1, and referable-DR AUROC.
  seed_summary.csv           mean / std over seeds of the single-model numbers (per stage, arch, fold, split, tta)
  seed_ensemble_metrics.csv  ensemble of all seeds of a (stage, arch, fold): class distributions averaged, argmax.
                             THESE ARE NOT single-model numbers and must never be mixed with them.

Decoding of raw logits: cumulative probabilities cumprod(sigmoid(z)) > 0.5, summed (the CORN rule).
--tta flip: re-run best.pt on id_test / ood_test with identity+h+v+hv flips (decode-then-average); rows get tta=flip.

  python scripts/07_evaluate.py
  python scripts/07_evaluate.py --stages unbalanced balanced --archs convnext_tiny --tta flip
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common.config import add_common_args, load_config  # noqa: E402
from src.eval import calibration as CAL  # noqa: E402
from src.eval.metrics import compute_all_metrics  # noqa: E402
from src.eval.runs import SPLITS, discover_runs, load_logits, parse_stage  # noqa: E402


def softmax_free_class_probs(logits: np.ndarray) -> np.ndarray:
    """(N,4) CORN logits -> (N,5) class probabilities (same maths as src.models.corn.corn_predict_probas, numpy)."""
    cum = np.cumprod(1.0 / (1.0 + np.exp(-logits.astype(np.float64))), axis=1)
    p = np.empty((len(logits), 5), dtype=np.float64)
    p[:, 0] = 1.0 - cum[:, 0]
    p[:, 1:4] = cum[:, :3] - cum[:, 1:4]
    p[:, 4] = cum[:, 3]
    return np.clip(p, 0.0, 1.0)


def decode_logits(logits: np.ndarray) -> np.ndarray:
    return (np.cumprod(1.0 / (1.0 + np.exp(-logits.astype(np.float64))), axis=1) > 0.5).sum(1)


def bootstrap_ci_from_preds(y: np.ndarray, pred: np.ndarray, n_boot: int, seed: int,
                            groups: np.ndarray | None = None) -> dict[str, float]:
    """Fast 95% percentile bootstrap CIs for QWK, accuracy, and macro-F1 via confusion-matrix products."""
    if n_boot <= 0 or len(y) == 0:
        return {}
    n = len(y)
    W = CAL.bootstrap_weights(n, n_boot, seed, groups=groups)
    oh = np.zeros((n, 25), np.float32)
    oh[np.arange(n), y * 5 + pred] = 1.0
    cms = (W @ oh).reshape(-1, 5, 5)
    tot = np.maximum(cms.sum((-1, -2)), 1.0)
    stats = {
        "qwk": CAL.qwk_from_conf(cms),
        "macro_f1": CAL.macro_f1_from_conf(cms),
        "accuracy": np.diagonal(cms, axis1=-2, axis2=-1).sum(-1) / tot,
    }
    out: dict[str, float] = {}
    for k, v in stats.items():
        valid = v[~np.isnan(v)]
        if len(valid):
            out[f"{k}_lo"] = float(np.percentile(valid, 2.5))
            out[f"{k}_hi"] = float(np.percentile(valid, 97.5))
    return out


def metric_row(base: dict, y: np.ndarray, pred: np.ndarray, proba: np.ndarray,
               n_boot: int = 0, boot_seed: int = 0, groups: np.ndarray | None = None) -> dict:
    m = compute_all_metrics(y, pred, proba)
    ci = bootstrap_ci_from_preds(y, pred, n_boot, boot_seed, groups=groups)
    return {**base, "n": int(len(y)), **{k: float(v) for k, v in m.items()}, **ci}


def build_id_vs_ood_gap(df: pd.DataFrame) -> pd.DataFrame:
    """Compute id_test vs ood_test metrics and gap (id_test - ood_test) per (stage, arch, fold, seed, tta)."""
    if df.empty:
        return pd.DataFrame()
    key_cols = ["stage", "variant", "pool", "arch", "fold", "seed", "tta"]
    gap_metrics = ["qwk", "accuracy", "macro_f1", "auroc_referable_dr", "auroc_gt_0", "auroc_gt_1",
                   "auroc_gt_2", "auroc_gt_3"]
    id_df = df[df["split"] == "id_test"].set_index(key_cols)
    ood_df = df[df["split"] == "ood_test"].set_index(key_cols)
    common = id_df.index.intersection(ood_df.index)
    rows = []
    for idx in common:
        r_id = id_df.loc[idx]
        r_ood = ood_df.loc[idx]
        row = dict(zip(key_cols, idx))
        row["n_id_test"] = int(r_id["n"])
        row["n_ood_test"] = int(r_ood["n"])
        for m in gap_metrics:
            if m in r_id and m in r_ood:
                v_id = float(r_id[m])
                v_ood = float(r_ood[m])
                row[f"id_{m}"] = v_id
                row[f"ood_{m}"] = v_ood
                row[f"gap_{m}"] = v_id - v_ood
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--out", default="results/eval")
    ap.add_argument("--stages", nargs="+", default=None)
    ap.add_argument("--archs", nargs="+", default=None)
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--tta", choices=["none", "flip"], default=None, help="default: eval.tta_flip of configs/train.yaml")
    ap.add_argument("--bootstrap", type=int, default=200, help="bootstrap resamples for 95%% CIs (0 = none)")
    ap.add_argument("--bootstrap-by", choices=["patient", "image"], default="patient")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap RNG seed")
    ap.add_argument("--no-verify", action="store_true", help="skip sha256 re-verification of DONE.json (faster)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config or "configs/train.yaml", overrides=args.overrides)
    tta = args.tta or ("flip" if cfg.get("eval", {}).get("tta_flip") else "none")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = discover_runs(args.runs_root, args.stages, args.archs, args.folds, args.seeds, verify=not args.no_verify)
    print(f"[eval] {len(runs)} complete runs, tta={tta}, bootstrap={args.bootstrap} ({args.bootstrap_by})")
    if not runs:
        return 1

    rows, ens_rows = [], []
    probs_store: dict[tuple, dict] = {}
    for r in runs:
        variant, pool = parse_stage(r.stage)
        for split in SPLITS:
            z = load_logits(r.path, split)
            y = z["labels"]
            groups = z.get("patient_id") if args.bootstrap_by == "patient" else None
            base = {"stage": r.stage, "variant": variant, "pool": pool, "arch": r.arch, "fold": r.fold,
                    "seed": r.seed, "split": split, "tta": "none"}
            proba = softmax_free_class_probs(z["logits"])
            rows.append(metric_row(base, y, decode_logits(z["logits"]), proba,
                                   n_boot=args.bootstrap, boot_seed=args.seed, groups=groups))
            probs_store.setdefault((r.stage, r.arch, r.fold, split, "none"), {})[r.seed] = (
                proba, y, z["image_id"], groups
            )
            if tta == "flip" and split != "val":
                from src.eval.tta_infer import tta_class_probs
                cache = out / "tta" / r.stage / r.arch / r.fold / f"seed_{r.seed}_{split}.npz"
                if cache.exists():
                    c = np.load(cache)
                    tp, ty = c["probs"], c["labels"]
                else:
                    tp, ty = tta_class_probs(r.path, split)
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(cache, probs=tp, labels=ty)
                rows.append(metric_row({**base, "tta": "flip"}, ty, tp.argmax(1), tp,
                                       n_boot=args.bootstrap, boot_seed=args.seed, groups=groups))
                probs_store.setdefault((r.stage, r.arch, r.fold, split, "flip"), {})[r.seed] = (
                    tp, ty, z["image_id"], groups
                )
        print(f"  evaluated {r.stage}/{r.arch}/{r.fold}/seed_{r.seed}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "single_model_metrics.csv", index=False)

    gap_df = build_id_vs_ood_gap(df)
    gap_df.to_csv(out / "id_vs_ood_gap.csv", index=False)

    keys = ["stage", "variant", "pool", "arch", "fold", "split", "tta"]
    num = [c for c in df.columns if c not in keys + ["seed", "n"] and not c.endswith(("_lo", "_hi"))]
    g = df.groupby(keys)
    summ = g[num].mean().add_suffix("_mean").join(g[num].std(ddof=1).add_suffix("_std")).join(
        g["seed"].agg(n_seeds="count", seeds=lambda s: ",".join(map(str, sorted(s))))).reset_index()
    summ.to_csv(out / "seed_summary.csv", index=False)

    for (stage, arch, fold, split, t), per_seed in probs_store.items():
        if len(per_seed) < 2:
            continue
        ids = [v[2] for v in per_seed.values()]
        if not all(np.array_equal(ids[0], i) for i in ids[1:]):
            print(f"!! skipping ensemble {stage}/{arch}/{fold}/{split}: seeds disagree on image order")
            continue
        p = np.mean([v[0] for v in per_seed.values()], axis=0)
        first = next(iter(per_seed.values()))
        y, groups = first[1], first[3]
        variant, pool = parse_stage(stage)
        ens_rows.append(metric_row({"stage": stage, "variant": variant, "pool": pool, "arch": arch, "fold": fold,
                                    "split": split, "tta": t, "n_seeds": len(per_seed),
                                    "seeds": ",".join(map(str, sorted(per_seed))), "kind": "seed_ensemble"},
                                   y, p.argmax(1), p, n_boot=args.bootstrap, boot_seed=args.seed, groups=groups))
    pd.DataFrame(ens_rows).to_csv(out / "seed_ensemble_metrics.csv", index=False)
    print(f"[eval] wrote {out}/single_model_metrics.csv ({len(df)} rows), id_vs_ood_gap.csv ({len(gap_df)}), "
          f"seed_summary.csv ({len(summ)}), seed_ensemble_metrics.csv ({len(ens_rows)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
