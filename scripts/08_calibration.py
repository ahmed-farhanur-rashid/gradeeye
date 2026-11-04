#!/usr/bin/env python
"""08_calibration.py - per-threshold conditional & cumulative calibration, temperature scaling, and prior correction.

DEFINITIONS (stated explicitly)
-------------------------------
  1. CONDITIONAL probability: p_k = sigma(z_k) = P(y > k | y >= k), evaluated on the eligible subset {y >= k}.
  2. CUMULATIVE probability : P(y > k) = prod_{j <= k} sigma(z_j), evaluated on ALL images.

CALIBRATION METHODS (fitted on VAL ONLY, never on id_test / ood_test)
---------------------------------------------------------------------
  * raw                : uncalibrated CORN logits z_k
  * global_temperature : single scalar T_global > 0 across all 4 thresholds (z_k / T_global), fitted on val
  * temperature        : per-threshold T_k > 0 (z_k / T_k), fitted on val {y >= k}
  * bias               : per-threshold additive bias b_k (z_k + b_k = prior correction), fitted on val {y >= k}
  * analytic_prior     : exact analytic shift z_k - log(w_pos_k / w_neg_k) read from meta.json for runs
                         trained with per-threshold class_weights (zero validation fitting)

METRICS REPORTED (prevalence shown next to every number)
--------------------------------------------------------
Rare thresholds (e.g. y > 3, ~2% prevalence) make equal-width ECE look small simply because almost all samples
have near-zero positive probability. Every threshold entry therefore reports ``prevalence`` alongside:
  * equal-width ``ece`` and equal-mass ``adaptive_ece``
  * ``brier``, prevalence reference ``brier_ref = prev * (1 - prev)``, and ``brier_skill_score = 1 - brier / brier_ref``
  * binary ``nll``
  * 5-class ``classwise_ece_per_class``, ``classwise_ece_mean``, and ``class_prevalences``
  * 95% bootstrap CIs (by patient cluster when patient_id is available, or by image).
Both ``unbalanced`` and ``balanced`` pools are processed identically.

Outputs (reports/calibration/):
  <stage>/<arch>/<fold>/seed_<s>.json   calibrators, per-split/method metrics, reliability bins, decoded metrics, CIs
  calibration_summary.csv               one row per (run, split, method) with prevalence next to every threshold metric

  python scripts/08_calibration.py
  python scripts/08_calibration.py --bootstrap 1000 --bootstrap-by patient --stages unbalanced balanced
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.common.fileio import atomic_write_json, read_json  # noqa: E402
from src.eval import calibration as CAL  # noqa: E402
from src.eval.runs import discover_runs, load_logits, parse_stage  # noqa: E402

STATEMENT = (
    "CONDITIONAL definition: p_k = sigma(z_k) = P(y > k | y >= k) on {y >= k}. "
    "CUMULATIVE definition: P(y > k) = prod_{j <= k} sigma(z_j) on all images. "
    "Global temperature, per-threshold temperature T_k, and per-threshold bias b_k are fitted on VAL ONLY "
    "(binary conditional NLL); analytic_prior subtracts log(w_pos_k / w_neg_k) from meta.json for class-weighted runs. "
    "Prevalence is reported next to every threshold metric because rare thresholds make equal-width ECE look small."
)


def process_run(r, args) -> dict:
    val = load_logits(r.path, "val")
    meta_path = r.path / "meta.json"
    meta = read_json(meta_path) if meta_path.exists() else None
    cal = CAL.fit_calibrators(val["logits"], val["labels"], args.min_per_class, meta=meta)
    methods = CAL.methods_for_cal(cal)
    res = {
        "stage": r.stage,
        "arch": r.arch,
        "fold": r.fold,
        "seed": r.seed,
        "statement": STATEMENT,
        "definitions": {
            "conditional": "p_k = sigma(z_k) = P(y > k | y >= k) evaluated on {i : y_i >= k}",
            "cumulative": "P(y > k) = prod_{j <= k} sigma(z_j) evaluated on all N images",
        },
        "bootstrap_by": args.bootstrap_by,
        "calibrators": cal,
        "methods": list(methods),
        "n_bins": args.bins,
        "n_bootstrap": args.bootstrap,
        "splits": {},
    }
    for split in ("val", "id_test", "ood_test"):
        z = load_logits(r.path, split)
        groups = z.get("patient_id") if args.bootstrap_by == "patient" else None
        W = CAL.bootstrap_weights(len(z["labels"]), args.bootstrap, args.seed, groups=groups) \
            if (args.bootstrap and split != "val") else None
        res["splits"][split] = {}
        for method in methods:
            ev = CAL.evaluate_method(z["logits"], z["labels"], method, cal, args.bins)
            if W is not None:
                ev["ci95"] = CAL.bootstrap_method(z["logits"], z["labels"], method, cal, args.bootstrap, args.seed,
                                                  args.bins, W=W)
            res["splits"][split][method] = ev
    return res


def flatten(res: dict) -> list[dict]:
    variant, pool = parse_stage(res["stage"])
    rows = []
    for split, methods in res["splits"].items():
        for method, ev in methods.items():
            dec = ev["decoded"]
            row = {
                "stage": res["stage"],
                "variant": variant,
                "pool": pool,
                "arch": res["arch"],
                "fold": res["fold"],
                "seed": res["seed"],
                "split": split,
                "method": method,
                "qwk": dec["qwk"],
                "macro_f1": dec["macro_f1"],
                "accuracy": dec["accuracy"],
                "classwise_ece_mean": dec.get("classwise_ece_mean"),
            }
            for c, (ce, cp) in enumerate(zip(dec.get("classwise_ece_per_class", []),
                                             dec.get("class_prevalences", []))):
                row[f"class_{c}_prevalence"] = cp
                row[f"classwise_ece_{c}"] = ce
            ci = ev.get("ci95", {})
            for name in ("qwk", "macro_f1", "accuracy"):
                if name in ci:
                    row[f"{name}_lo"], row[f"{name}_hi"] = ci[name]
            for view in ("cond", "cum"):
                es, aes, briers, nlls, bsss = [], [], [], [], []
                for k in range(CAL.K):
                    pt = ev["per_threshold"][f"{view}_{k}"]
                    # Prevalence right next to every threshold's calibration numbers
                    row[f"prevalence_{view}_{k}"] = pt.get("prevalence", pt.get("base_rate"))
                    row[f"n_{view}_{k}"] = pt["n"]
                    row[f"ece_{view}_{k}"] = pt["ece"]
                    row[f"adaptive_ece_{view}_{k}"] = pt.get("adaptive_ece")
                    row[f"brier_{view}_{k}"] = pt["brier"]
                    row[f"brier_skill_{view}_{k}"] = pt.get("brier_skill_score")
                    row[f"nll_{view}_{k}"] = pt["nll"]
                    es.append(pt["ece"])
                    if pt.get("adaptive_ece") is not None:
                        aes.append(pt["adaptive_ece"])
                    briers.append(pt["brier"])
                    nlls.append(pt["nll"])
                    if pt.get("brier_skill_score") is not None:
                        bsss.append(pt["brier_skill_score"])
                    for m_prefix in ("ece", "brier", "bss", "nll"):
                        key = f"{m_prefix}_{view}_{k}"
                        if key in ci:
                            row[f"{key}_lo"], row[f"{key}_hi"] = ci[key]
                row[f"ece_{view}_mean"] = float(pd.Series(es).mean())
                row[f"adaptive_ece_{view}_mean"] = float(pd.Series(aes).mean()) if aes else float("nan")
                row[f"brier_{view}_mean"] = float(pd.Series(briers).mean())
                row[f"brier_skill_{view}_mean"] = float(pd.Series(bsss).mean()) if bsss else float("nan")
                row[f"nll_{view}_mean"] = float(pd.Series(nlls).mean())
            rows.append(row)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--out", default="reports/calibration")
    ap.add_argument("--stages", nargs="+", default=None)
    ap.add_argument("--archs", nargs="+", default=None)
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--bootstrap", type=int, default=200, help="resamples for CIs (0 = none)")
    ap.add_argument("--bootstrap-by", choices=["patient", "image"], default="patient",
                    help="cluster bootstrap by patient_id when present, or by individual image")
    ap.add_argument("--bins", type=int, default=15)
    ap.add_argument("--min-per-class", type=int, default=20,
                    help="min val positives AND negatives per threshold to fit (else identity)")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    ap.add_argument("--force", action="store_true", help="recompute existing per-run JSONs")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out)
    runs = discover_runs(args.runs_root, args.stages, args.archs, args.folds, args.seeds, verify=not args.no_verify)
    print(f"[calib] {len(runs)} complete runs, bootstrap={args.bootstrap} ({args.bootstrap_by})")
    all_rows = []
    for r in runs:
        p = out / r.stage / r.arch / r.fold / f"seed_{r.seed}.json"
        if p.exists() and not args.force:
            res = read_json(p)
        else:
            t0 = time.time()
            res = process_run(r, args)
            atomic_write_json(p, res)
            print(f"  {r.stage}/{r.arch}/{r.fold}/seed_{r.seed}  ({time.time() - t0:.1f}s)", flush=True)
        all_rows += flatten(res)
    if all_rows:
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(all_rows).to_csv(out / "calibration_summary.csv", index=False)
        print(f"[calib] wrote {out / 'calibration_summary.csv'} ({len(all_rows)} rows)")
    return 0 if runs else 1


if __name__ == "__main__":
    raise SystemExit(main())
