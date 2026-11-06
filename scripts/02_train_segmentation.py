#!/usr/bin/env python
"""02_train_segmentation.py - one 5-head U-Net (MA, HE, EX, SE, UNION) on FGADR + IDRiD (NOT DDR), then soft-mask pools.

Stages (default both):
  train  longer budget, early stopping on validation Dice, per-lesion Dice/IoU logged into
         runs/<stage>/unet/fgadr_idrid/seed_<s>/ with the same DONE.json completion-token protocol
  pools  predict soft masks for ALL cached grading images and store them as a uint8 cache
         cache/masks/<tag>/<ds>_{ma,he,ex,se,union}.npy  (resumable per chunk; prints disk vs free space, needs --yes)

  python scripts/02_train_segmentation.py --dry-run
  python scripts/02_train_segmentation.py --smoke              # tiny subset, 2 epochs, pools for 64 rows/dataset
  python scripts/02_train_segmentation.py --stages train
  python scripts/02_train_segmentation.py --stages pools --yes
  python scripts/02_train_segmentation.py --stages pools --yes --force-cache   # rebuild pools (shape change e.g. 192 -> 384)
  python scripts/02_train_segmentation.py --set seg.train_size=512 pool.mask_cache_size=384 --yes
"""
import argparse
import shutil
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import add_common_args, deep_merge, load_yaml, parse_overrides  # noqa: E402
from src.seg.data import validate_seg_datasets  # noqa: E402
from src.training.runfolder import (RunLocked, execute_run, graceful_signals, plan_action,  # noqa: E402
                                    run_dir_for)

GIB = 2 ** 30


def _pool_counts_and_estimate(cfg: dict, smoke: bool, dry_run: bool) -> tuple[dict[str, int], list[tuple[str, Path]], int, int, Path]:
    import numpy as np
    from src.data.build import out_paths, stage_records
    from src.data.registry import HASH_ONLY_DATASETS
    from src.seg.engine import estimate_pool_bytes

    dcfg = cfg["_data"]
    P = out_paths(dcfg)
    names = cfg["pool"]["datasets"] or [d for d in dcfg["datasets"] + dcfg.get("extra_datasets", [])
                                        if d not in HASH_ONLY_DATASETS]
    counts: dict[str, int] = {}
    missing_cache: list[tuple[str, Path]] = []
    for ds in names:
        p = P["cache"] / f"{ds}_rgb.npy"
        if p.exists():
            counts[ds] = int(np.load(p, mmap_mode="r").shape[0])
        else:
            missing_cache.append((ds, p))
    if missing_cache and dry_run:
        recs, _ = stage_records(dcfg, [ds for ds, _ in missing_cache], verbose=False)
        for ds, _ in missing_cache:
            counts[ds] = len(recs[ds])
    limit = cfg["smoke"]["pool_limit"] if smoke else None
    if limit:
        counts = {k: min(v, limit) for k, v in counts.items()}
    mask_size = int(cfg["pool"]["mask_cache_size"])
    infer_size = int(cfg["seg"].get("infer_size") or cfg["seg"]["train_size"])
    need = estimate_pool_bytes(counts, mask_size)
    P["root"].mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(P["root"]).free
    print(f"[pools] datasets={counts}  train_size={cfg['seg']['train_size']}  infer_size={infer_size}  "
          f"mask_cache_size={mask_size}  input_enhance={cfg['seg'].get('input_enhance', 'green_clahe')}  "
          f"needs ~{need / GIB:.2f} GiB (5 lesion pools, uint8), free {free / GIB:.1f} GiB")
    return counts, missing_cache, need, free, P["cache"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--stages", nargs="+", default=["train", "pools"], choices=["train", "pools"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--yes", action="store_true", help="confirm writing the mask pools")
    ap.add_argument("--force-cache", action="store_true",
                    help="rebuild the mask pool arrays from scratch (never the default; review first — "
                         "a shape/dtype mismatch, e.g. after changing pool.mask_cache_size, requires this)")
    args = ap.parse_args(argv)

    cfg = load_yaml(args.config or "configs/segmentation.yaml")
    if args.smoke:
        cfg = deep_merge(cfg, {"seg": {"max_epochs": cfg["smoke"]["max_epochs"], "min_epochs": 1, "patience": 100,
                                       "pretrained": False, "batch_size": 4, "warmup_epochs": 0},
                               "pool": {"tag": cfg["pool"]["tag"] + "_smoke"}})
    cfg = deep_merge(cfg, parse_overrides(args.overrides))
    cfg["_data"] = load_yaml(cfg["data_config"])
    if args.smoke:
        cfg["_smoke"] = {"n_train": cfg["smoke"]["n_train"], "n_eval": cfg["smoke"]["n_eval"]}

    seg_datasets = validate_seg_datasets(cfg["seg"].get("datasets") or ["fgadr", "idrid"])
    fold_tag = "_".join(seg_datasets)
    seeds = args.seeds or cfg["seeds"]
    runs_root = Path(cfg["runs_root"]) / ("_smoke" if args.smoke else "")
    rc = 0

    if "train" in args.stages:
        for seed in seeds:
            rd = run_dir_for(runs_root, cfg["stage"], "unet", fold_tag, seed)
            action, why = plan_action(rd, args.force)
            print(f"[seg] datasets={seg_datasets} seed={seed} {action} ({why}) -> {rd}")
            if args.dry_run or action in ("SKIP", "LOCKED"):
                continue
            from src.seg.engine import train_seg_run
            run_cfg = {**cfg, "run": {"seed": seed}}
            try:
                with graceful_signals():
                    execute_run(rd, lambda d: train_seg_run(run_cfg, d), runs_root=runs_root, force=args.force)
            except RunLocked as e:
                print(f"!! LOCKED: {e}")
            except KeyboardInterrupt:
                print("interrupted: no DONE.json written; partial folder will be discarded on rerun", file=sys.stderr)
                return 130
            except Exception:                                       # noqa: BLE001
                traceback.print_exc()
                rc = 1

    if "pools" in args.stages:
        from src.seg.engine import generate_pools
        counts, missing_cache, need, free, cache_dir = _pool_counts_and_estimate(cfg, args.smoke, args.dry_run)
        if args.dry_run:
            return rc
        if missing_cache:
            ds, p = missing_cache[0]
            print(f"!! {ds}: RGB cache missing ({p}); run scripts/00_preprocess.py first", file=sys.stderr)
            return 2
        if not args.yes and not args.smoke:
            print(">> NOT writing: re-run with --yes")
            return 3
        if need * 1.05 > free:
            print(">> ABORT: not enough free disk", file=sys.stderr)
            return 4
        seed = seeds[0]
        rd = run_dir_for(runs_root, cfg["stage"], "unet", fold_tag, seed)
        from src.training.runfolder import validate_done
        ok, why = validate_done(rd)
        if not ok:
            print(f"!! segmentation run {rd} has no valid DONE.json ({why}); train first", file=sys.stderr)
            return 2
        mask_size = int(cfg["pool"]["mask_cache_size"])
        infer_size = int(cfg["seg"].get("infer_size") or cfg["seg"]["train_size"])
        limit = cfg["smoke"]["pool_limit"] if args.smoke else None
        if args.force_cache:
            print(f"[pools] --force-cache: rebuilding existing {cfg['pool']['tag']} arrays from scratch", flush=True)
        generate_pools(rd / "best.pt", cache_dir, list(counts), cfg["pool"]["tag"],
                       mask_size=mask_size, batch_size=int(cfg["pool"]["batch_size"]),
                       chunk=int(cfg["pool"]["chunk"]), infer_size=infer_size,
                       input_enhance=str(cfg["seg"].get("input_enhance", "green_clahe")), limit=limit,
                       force=args.force_cache)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
