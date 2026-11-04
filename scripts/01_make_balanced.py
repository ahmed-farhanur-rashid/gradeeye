#!/usr/bin/env python
"""01_make_balanced.py - class-balanced training pools per fold (the "balanced" run's data).

method=sampler (default): keep ALL train images, save per-sample sampling weights
    (max_ratio 1.0 = every class drawn equally, 3.0 = no class above 3x the rarest);
    num_samples = len(train pool) so steps/epoch equal the unbalanced run.
method=downsample: write a reduced train manifest instead.
val, id_test and ood_test are untouched (shared by both runs). No SMOTE.

  python scripts/01_make_balanced.py
  python scripts/01_make_balanced.py --max-ratio 3.0
  python scripts/01_make_balanced.py --method downsample --folds aptos
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import add_common_args, load_config  # noqa: E402
from src.data.balanced import make_balanced  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--method", choices=["sampler", "downsample"], default=None)
    ap.add_argument("--max-ratio", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None, help="default: split_seed from the data config")
    args = ap.parse_args(argv)

    cfg = load_config(args.config or "configs/data.yaml", overrides=args.overrides)
    method = args.method or cfg["balanced"]["method"]
    ratio = args.max_ratio if args.max_ratio is not None else cfg["balanced"]["max_ratio"]
    seed = args.seed if args.seed is not None else cfg["split_seed"]
    folds = args.folds or cfg["folds"]
    for fold in folds:
        meta = make_balanced(cfg["out_root"], fold, method, ratio, seed)
        print(f"\n=== fold {fold}  method={method} max_ratio={ratio} ===")
        print(f"  natural class counts : {meta['natural_class_counts']}")
        print(f"  effective class counts: {[round(x, 1) for x in meta['effective_class_counts']]}")
        if method == "sampler":
            print(f"  num_samples per epoch : {meta['num_samples']} (= train pool size)")
            print(f"  oversampling factor/class: {[round(x, 2) for x in meta['oversampling_factor_per_class']]}")
            print(f"  max/min effective count  : {meta['draw_ratio_max_over_min']:.3f}")
        else:
            print(f"  kept {meta['n_kept']} of {meta['n_train']} images")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

