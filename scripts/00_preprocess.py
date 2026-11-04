#!/usr/bin/env python
"""00_preprocess.py - PHASE B: neutral crop+resize, pre-decoded cache, manifests, duplicate report, LODO folds.

Stages (default: all, in this order; each one is resumable / idempotent):
  records  read the raw datasets, print the label-mapping table + class counts      (read-only)
  cache    decode ONCE -> uint8 memmap cache + 256-bit fingerprints (+ PNGs if write_png=true);
           prints estimated cache size and free disk, requires --yes
  dups     perceptual-hash duplicate report across ALL datasets incl. FGADR / IDRiD
  splits   per-dataset 80/10/10 grouped+stratified split, fold manifests

Examples
  python scripts/00_preprocess.py --stages records              # inspect labels only
  python scripts/00_preprocess.py --stages cache                # prints size estimate, asks for --yes
  python scripts/00_preprocess.py --yes                         # everything (cache only by default)
  python scripts/00_preprocess.py --yes --write-png             # also write archival PNGs
  python scripts/00_preprocess.py --stages dups splits --set split_seed=7   # re-split, no re-decode
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.common.config import add_common_args, load_config  # noqa: E402
from src.data import build as B  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--stages", nargs="+", default=["records", "cache", "dups", "splits"],
                    choices=["records", "cache", "dups", "splits"])
    ap.add_argument("--datasets", nargs="+", default=None, help="restrict to these datasets (default: all in config)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="inspect records and print estimated cache size + free disk without writing anything")
    ap.add_argument("--yes", action="store_true", help="confirm writing the cache/PNGs after seeing the size estimate")
    ap.add_argument("--force-cache", action="store_true", help="rebuild caches from scratch (never the default)")
    ap.add_argument("--ignore-disk-check", action="store_true")
    ap.add_argument("--write-png", action="store_true", help="also write archival PNGs (default in data.yaml: false)")
    ap.add_argument("--no-png", action="store_true", help="skip archival PNGs (cache only)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config or "configs/data.yaml", overrides=args.overrides)
    if args.write_png:
        cfg["write_png"] = True
    if args.no_png:
        cfg["write_png"] = False
    workers = args.workers or int(cfg.get("workers", 8))

    records, _ = B.stage_records(cfg, args.datasets, verbose=True)

    if args.dry_run:
        P = B.out_paths(cfg)
        est = B.estimate_sizes(cfg, records)
        B.print_estimate(est, P["root"])
        print("\n>> DRY RUN: nothing was written. Re-run with --yes to proceed.")
        return 0

    if "cache" in args.stages:
        B.stage_cache(cfg, records, workers=workers, yes=args.yes, force=args.force_cache,
                      ignore_disk_check=args.ignore_disk_check)

    dups = None
    if "dups" in args.stages:
        dups = B.stage_dups(cfg, records)
    if "splits" in args.stages:
        if dups is None:
            p = B.out_paths(cfg)["reports"] / "dup_pairs.csv"
            if not p.exists():
                print("splits needs the duplicate report: run with --stages dups splits first", file=sys.stderr)
                return 2
            dups = pd.read_csv(p, dtype=str)
            dups["dist"] = dups["dist"].astype(int)
        B.stage_splits(cfg, records, dups)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

