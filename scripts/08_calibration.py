#!/usr/bin/env python
"""08_calibration.py - per-threshold ECE, reliability data, temperature scaling AND per-threshold bias (prior) correction.

WHICH PROBABILITIES ARE CALIBRATED: the CONDITIONAL CORN probabilities p_k = sigmoid(z_k) = P(y>k | y>=k) are what is
FITTED (binary NLL on the val images with y>=k). ECE is reported for BOTH views: 'cond' (p_k on y>=k - the fitted object)
and 'cum' (P(y>k)=prod_{j<=k} p_j on all images - the quantity used for decoding). See src/eval/calibration.py.

Methods: raw | temperature (T_k per threshold) | bias (b_k per threshold = prior correction). Both are FITTED ON VAL ONLY
(val has natural proportions) and applied unchanged to id_test / ood_test. Bootstrap CIs (default 200 resamples of the
test images, calibrators fixed). Raw and prior-corrected numbers are written for every run, i.e. for BOTH the unbalanced
(class-weighted) and the balanced (sampler) runs.

Outputs (reports/calibration/):
  <stage>/<arch>/<fold>/seed_<s>.json   calibrators, per-split/method ECE/NLL/Brier/reliability bins/decoded metrics/CIs
  calibration_summary.csv               one row per (run, split, method)

  python scripts/08_calibration.py
  python scripts/08_calibration.py --bootstrap 1000 --stages unbalanced balanced
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.common.fileio import atomic_write_json, read_json  # noqa: E402
from src.eval import calibration as CAL  # noqa: E402
from src.eval.runs import discover_runs, load_logits, parse_stage  # noqa: E402

STATEMENT = ("FITTED on CONDITIONAL CORN probabilities p_k = sigmoid(z_k) = P(y>k | y>=k) (val images with y>=k, binary NLL); "
             "ECE reported for the conditional view and for the CUMULATIVE view P(y>k)=prod p_j. Temperature and bias are "
             "fitted on val only.")


def process_run(r, args) -> dict:
    val = load_logits(r.path, "val")
    cal = CAL.fit_calibrators(val["logits"], val["labels"], args.min_per_class)
    res = {"stage": r.stage, "arch": r.arch, "fold": r.fold, "seed": r.seed, "statement": STATEMENT,
           "calibrators": cal, "n_bins": args.bins, "n_bootstrap": args.bootstrap, "splits": {}}
    for split in ("val", "id_test", "ood_test"):
        z = load_logits(r.path, split)
        W = CAL.bootstrap_weights(len(z["labels"]), args.bootstrap, args.seed) if (args.bootstrap and split != "val") else None
        res["splits"][split] = {}
        for method in CAL.METHODS:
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
            row = {"stage": res["stage"], "variant": variant, "pool": pool, "arch": res["arch"], "fold": res["fold"],
                   "seed": res["seed"], "split": split, "method": method,
                   "qwk": ev["decoded"]["qwk"], "macro_f1": ev["decoded"]["macro_f1"], "accuracy": ev["decoded"]["accuracy"]}
            ci = ev.get("ci95", {})
            for name in ("qwk", "macro_f1"):
                if name in ci:
                    row[f"{name}_lo"], row[f"{name}_hi"] = ci[name]
            for view in ("cond", "cum"):
                es = []
                for k in range(CAL.K):
                    e = ev["per_threshold"][f"{view}_{k}"]["ece"]
                    row[f"ece_{view}_{k}"] = e
                    es.append(e)
                    if f"ece_{view}_{k}" in ci:
                        row[f"ece_{view}_{k}_lo"], row[f"ece_{view}_{k}_hi"] = ci[f"ece_{view}_{k}"]
                row[f"ece_{view}_mean"] = float(pd.Series(es).mean())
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
    ap.add_argument("--bins", type=int, default=15)
    ap.add_argument("--min-per-class", type=int, default=20,
                    help="min val positives AND negatives per threshold to fit (else identity)")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    ap.add_argument("--force", action="store_true", help="recompute existing per-run JSONs")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out)
    runs = discover_runs(args.runs_root, args.stages, args.archs, args.folds, args.seeds, verify=not args.no_verify)
    print(f"[calib] {len(runs)} complete runs")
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

