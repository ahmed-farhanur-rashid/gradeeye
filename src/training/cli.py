"""Shared command line for the training scripts 03..06 (all archs x folds x seeds).

Every script accepts:  --archs --folds --seeds --config --set --dry-run --smoke --force
plus --profile / --pilot (see below).
Defaults (from configs/train.yaml): seeds [42], archs [convnext_tiny, deit3_small_patch16_384]
(convnext_small and maxvit_tiny_tf_384 stay available via --archs; split seed 1234 is separate, in data.yaml).

--dry-run  print the run matrix and, per run, whether it would be SKIPped (valid DONE.json), RESTARTed from
           scratch (partial folder -> moved to runs/_discarded), RUN (new), FORCEd (--force) or is LOCKED.
--smoke    tiny subset, a few steps, separate output folder runs/_smoke
--force    retrain complete runs (the old folder is MOVED to runs/_discarded, never overwritten in place)
--pilot    one validation-only run per backbone into runs/_pilot; never opens id_test / ood_test
--profile  short run reporting GPU utilisation and data-loader wait into runs/_profile (no DONE token)
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

from src.common.config import add_common_args, config_hash, deep_merge, load_yaml, parse_overrides
from src.training.display import RunUI
from src.training.imbalance import POOLS
from src.training.runfolder import (RunLocked, execute_run, graceful_signals, plan_action, run_dir_for)

VARIANT_CHANNELS = {"3ch": (3, ()), "4ch": (4, ("union",)), "7ch": (7, ("ma", "he", "ex", "se"))}


def stage_name(variant: str, pool: str) -> str:
    """runs/<stage>: 'unbalanced' / 'balanced' for RGB; '4ch_unbalanced', '7ch_balanced', ... for masks."""
    return pool if variant == "3ch" else f"{variant}_{pool}"


def base_config(config_path: str | None) -> dict:
    cfg = load_yaml("configs/train.yaml")
    if config_path:
        cfg = deep_merge(cfg, load_yaml(config_path))
    return cfg


def build_run_config(base: dict, overrides: list[str], *, arch: str, fold: str, seed: int, variant: str,
                     pool: str, smoke: bool, pilot: bool, profile: bool) -> dict:
    """base < archs/<arch>.yaml < smoke/pilot/profile settings < --set (user always wins)."""
    cfg = deep_merge(base, load_yaml(f"configs/archs/{arch}.yaml"))
    if smoke:
        cfg = deep_merge(cfg, cfg["smoke"]["overrides"])
    if pilot:
        p = cfg["pilot"]
        cfg = deep_merge(cfg, {"schedule": {k: p[k] for k in ("phase1_steps", "phase2_max_steps", "patience",
                                                              "min_phase2_steps")}})
    if profile:
        cfg = deep_merge(cfg, {"schedule": {"phase1_steps": 0, "phase1_warmup_steps": 0,
                                            "phase2_max_steps": int(cfg["profile"]["steps"]) + int(cfg["profile"]["warmup_steps"]),
                                            "phase2_warmup_steps": 0, "eval_every": 10**9}})
    cfg = deep_merge(cfg, parse_overrides(overrides))
    data_cfg = deep_merge(load_yaml(cfg["data_config"]), {})
    cfg["balanced"] = deep_merge(data_cfg["balanced"], cfg.get("balanced") or {})
    in_chans, mask_names = VARIANT_CHANNELS[variant]
    cfg["run"] = {"stage": stage_name(variant, pool), "arch": arch, "fold": fold, "seed": int(seed), "variant": variant,
                  "pool": pool, "in_chans": in_chans, "mask_names": list(mask_names)}
    cfg["imbalance_fix"] = cfg["pools"][pool]["imbalance_fix"]
    cfg["_data"] = data_cfg
    if smoke:
        cfg["_smoke"] = {"n_train": int(cfg["smoke"]["n_train"]), "n_eval": int(cfg["smoke"]["n_eval"])}
    if pilot:
        cfg["_pilot"] = True
    if profile:
        cfg["_profile"] = {"warmup_steps": int(cfg["profile"]["warmup_steps"])}
    return cfg


def effective_runs_root(base: dict, smoke: bool, pilot: bool, profile: bool) -> Path:
    root = Path(base["runs_root"])
    if profile:
        return root / "_profile"
    if pilot:
        return root / "_pilot"
    if smoke:
        return root / "_smoke"
    return root


def main_stage(*, script: str, variant: str, fixed_pool: str | None, argv=None) -> int:
    ap = argparse.ArgumentParser(prog=script, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--archs", nargs="+", default=None)
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    if fixed_pool is None:
        ap.add_argument("--pool", choices=POOLS, required=True, help="which training pool to use")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--pilot", action="store_true", help="validation-only pilot run(s) into runs/_pilot")
    ap.add_argument("--profile", action="store_true", help="short profiling run into runs/_profile (no DONE token)")
    ap.add_argument("--fail-fast", action="store_true", help="stop at the first failed run (default: continue)")
    args = ap.parse_args(argv)

    pool = fixed_pool or args.pool
    base = base_config(args.config)
    archs = args.archs or base["archs"]
    folds = args.folds or base["folds"]
    seeds = args.seeds or (base["pilot"]["seeds"] if args.pilot else base["seeds"])
    if args.pilot and not args.folds:
        folds = base["pilot"]["folds"]
    if args.profile and not args.folds:
        folds = folds[:1]
    if args.profile and not args.seeds:
        seeds = seeds[:1]
    runs_root = effective_runs_root(base, args.smoke, args.pilot, args.profile)
    stage = stage_name(variant, pool)

    matrix = [(a, f, s) for a in archs for f in folds for s in seeds]
    print(f"[{script}] stage={stage} variant={variant} pool={pool}  {len(archs)} archs x {len(folds)} folds x "
          f"{len(seeds)} seeds = {len(matrix)} runs   root={runs_root}"
          f"{'  (SMOKE)' if args.smoke else ''}{'  (PILOT, validation only)' if args.pilot else ''}"
          f"{'  (PROFILE)' if args.profile else ''}")

    plans = []
    for a, f, s in matrix:
        rd = run_dir_for(runs_root, stage, a, f, s)
        action, why = plan_action(rd, force=args.force)
        if args.pilot or args.profile:                   # never a completed token for these; always re-run
            action, why = ("RUN", "pilot/profile runs are not part of the matrix")
            if rd.exists() and any(p.name != ".lock" for p in rd.iterdir()):
                action, why = ("RESTART", "previous pilot/profile output moved to _discarded")
        plans.append((a, f, s, rd, action, why))
    print(f"{'arch':<26}{'fold':<11}{'seed':<6}{'action':<9}folder / reason")
    for a, f, s, rd, action, why in plans:
        print(f"{a:<26}{f:<11}{s:<6}{action:<9}{rd}  [{why}]")
    cnt = {k: sum(1 for p in plans if p[4] == k) for k in ("SKIP", "RUN", "RESTART", "FORCE", "LOCKED")}
    print("summary:", ", ".join(f"{k}={v}" for k, v in cnt.items()))
    if args.dry_run:
        print("dry-run: nothing executed.")
        return 0

    from src.training.engine import train_run                # heavy import only when really training

    failures, t0 = [], time.time()
    n_to_run = cnt["RUN"] + cnt["RESTART"] + cnt["FORCE"]
    done = 0
    with graceful_signals():
        try:
            for a, f, s, rd, action, why in plans:
                if action in ("SKIP", "LOCKED"):
                    print(f"-- {action}: {rd}")
                    continue
                cfg = build_run_config(base, args.overrides, arch=a, fold=f, seed=s, variant=variant, pool=pool,
                                       smoke=args.smoke, pilot=args.pilot, profile=args.profile)
                print(f"== {action}: {stage}/{a}/{f}/seed_{s}", flush=True)
                failed = False
                try:
                    if args.pilot or args.profile:
                        # still lock + discard-partial, but NO DONE.json for pilot/profile output
                        from src.training.runfolder import RunLock, discard_content
                        with RunLock(rd):
                            discard_content(rd, runs_root, "pilot/profile restart")
                            train_run(cfg, rd)
                    else:
                        execute_run(rd, lambda d, cfg=cfg: train_run(cfg, d), runs_root=runs_root,
                                    force=args.force, done_extra={"config_hash": config_hash(cfg)})
                except RunLocked as e:
                    print(f"!! LOCKED, skipping: {e}")
                except KeyboardInterrupt:
                    raise
                except Exception:                              # noqa: BLE001  one failed run must not stop the matrix
                    traceback.print_exc()
                    failures.append(f"{stage}/{a}/{f}/seed_{s}")
                    print(f"!! FAILED (no DONE.json written): {rd}", flush=True)
                    failed = True
                done += 1
                RunUI().matrix_progress(done, n_to_run, time.time() - t0, len(failures))
                if failed and args.fail_fast:
                    break
        except KeyboardInterrupt:
            print("\ninterrupted: the current run has NO DONE.json and will be discarded + retrained on the next "
                  "invocation; locks released.", file=sys.stderr)
            return 130
    print(f"finished in {(time.time() - t0) / 60:.1f} min; failures: {failures or 'none'}")
    return 1 if failures else 0
