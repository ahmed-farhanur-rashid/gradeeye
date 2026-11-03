#!/usr/bin/env python3
"""Execute the redo experiment's training matrix, resumably.

Reads jobs from `scripts/matrix_jobs.py`, and for each job:

  1. merges model + variant + lodo configs exactly the way `src.train` does
     (same `merge_configs`, so there is one source of truth),
  2. writes the merged config to `saved/logs/_runbook/cfg/<id>.yaml`,
  3. trains with `python -m src.train --config <merged>` — unless
     `<checkpoint>` already exists, in which case training is SKIPPED,
  4. evaluates once on the true held-out surface
     (`data/splits/lodo_unbalanced/lodo_<fold>_test_full.csv`),
  5. appends an explicit record to `saved/logs/matrix_results.jsonl`.

Everything is idempotent: re-running the same command after a crash, a power
outage, or a full reboot re-does nothing that is already on disk.  There is
no state held in memory between jobs.

OOM handling: if a run dies with CUDA OOM, the phase batch sizes in the
*temporary* config are halved (never the committed yaml) and the run is
retried, up to `--oom-retries` times.

Usage:
    bash scripts/_pvrun.sh scripts/run_matrix.py --list
    bash scripts/_pvrun.sh scripts/run_matrix.py --block A --limit 8
    bash scripts/_pvrun.sh scripts/run_matrix.py            # everything
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import yaml  # noqa: E402

from src.config_merge import merge_configs  # noqa: E402
from scripts.matrix_jobs import build_jobs  # noqa: E402

RUNBOOK = REPO / "saved/logs/_runbook"
CFG_DIR = RUNBOOK / "cfg"
RESULTS = REPO / "saved/logs/matrix_results.jsonl"
EVAL_LOG = REPO / "saved/logs/eval_results.jsonl"
STATUS = REPO / "saved/logs/_STATUS.txt"
PYTHON = sys.executable
VENV_SITE = REPO / ".venv/lib/python3.12/site-packages"


def _env() -> dict:
    env = dict(os.environ)
    pp = env.get("PYTHONPATH", "")
    if str(VENV_SITE) not in pp.split(":"):
        env["PYTHONPATH"] = f"{VENV_SITE}:{pp}" if pp else str(VENV_SITE)
    return env


def load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def checkpoint_for(config: dict) -> Path:
    run_name = config["run_name"]
    return Path(config["checkpoint_dir"]) / f"{run_name}_best.pt"


def done_ids() -> set[str]:
    if not RESULTS.is_file():
        return set()
    out = set()
    for line in RESULTS.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.add(json.loads(line)["id"])
        except Exception:
            continue
    return out


def latest_eval_for(ckpt: Path) -> dict | None:
    if not EVAL_LOG.is_file():
        return None
    target = str(ckpt.resolve())
    found = None
    for line in EVAL_LOG.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("checkpoint") == target:
            found = d
    return found


def write_status(msg: str) -> None:
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    STATUS.write_text(
        f"GradeEye redo runbook — {stamp}\n"
        f"{msg}\n"
        f"results: {RESULTS} ({sum(1 for _ in RESULTS.open()) if RESULTS.is_file() else 0} records)\n"
    )


def run_cmd(cmd: list[str], log_path: Path, env: dict) -> tuple[int, str]:
    """Run a subprocess, tee output into `log_path`, return (rc, tail)."""
    with open(log_path, "a") as lf:
        lf.write(f"\n===== {datetime.datetime.now().isoformat()} :: "
                 f"{' '.join(cmd)}\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        tail: list[str] = []
        for line in proc.stdout:
            lf.write(line)
            tail.append(line)
            if len(tail) > 200:
                tail.pop(0)
        rc = proc.wait()
    return rc, "".join(tail)


def halve_batch_sizes(cfg: dict) -> dict:
    for phase in (cfg.get("phases") or {}).values():
        if isinstance(phase, dict) and phase.get("batch_size"):
            phase["batch_size"] = max(1, int(phase["batch_size"]) // 2)
    return cfg


def check_seg_channels(config: dict, manifest: str, where: str) -> None:
    """Refuse to run a >3-channel job whose mask pools are not on disk.

    `DRDataset` substitutes an ALL-ZERO channel when a mask file is missing
    (`src/data/datasets.py:140-141`) instead of raising, so a variant job
    started before `generate_pools_multitask` finished would train silently on
    empty aux channels and look like a legitimate (terrible) result. Sample the
    real training manifest and fail loudly instead.
    """
    if int(config.get("model", {}).get("in_chans", 3)) <= 3:
        return
    seg_dir = None
    for phase in (config.get("phases") or {}).values():
        if isinstance(phase, dict) and phase.get("seg_dir"):
            seg_dir = phase["seg_dir"]
            break
    if not seg_dir:
        raise RuntimeError(f"{where}: in_chans>3 but no phases.*.seg_dir")
    dirs = list(seg_dir) if isinstance(seg_dir, (list, tuple)) else [seg_dir]
    with open(manifest) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"{where}: empty manifest {manifest}")
    step = max(1, len(rows) // 32)
    sample = rows[::step][:32]
    path_key = "image_path" if "image_path" in rows[0] else (
        "path" if "path" in rows[0] else next(iter(rows[0])))
    for row in sample:
        name = os.path.basename(row[path_key])
        stem = os.path.splitext(name)[0]
        for d in dirs:
            if not any(os.path.isfile(os.path.join(d, c)) for c in (name, f"{stem}.png")):
                raise RuntimeError(
                    f"{where}: mask pool {d} cannot resolve {name} — pools are "
                    f"missing/incomplete (run scripts/runbook.sh step 13/14 first)"
                )


def execute(job: dict, env: dict, oom_retries: int) -> dict:
    model_cfg = load_yaml(REPO / job["model_config"])
    lodo_cfg = load_yaml(REPO / job["lodo_config"])
    variant_cfg = load_yaml(REPO / job["variant_config"]) if job["variant_config"] else None

    config = merge_configs(model_cfg, lodo_cfg, variant_cfg=variant_cfg,
                           experiment_name=job["experiment"])
    config["seed"] = job["seed"]
    # ── seed runs must not collide with the seed-42 run ────────────────────
    # run_name drives BOTH the checkpoint filename and every train-log
    # filename, so suffixing it gives seeds 43/44 their own artifacts. Without
    # this, a seed-43 job would find the seed-42 checkpoint on disk, skip
    # training, re-evaluate it, and record two "different" seeds with
    # identical metrics.
    if job["seed"] != 42:
        config["run_name"] = f"{config['run_name']}_s{job['seed']}"
    manifest_test = config.get("manifest_test") or lodo_cfg.get("manifest_test")
    if not manifest_test:
        raise RuntimeError(f"{job['id']}: no manifest_test in {job['lodo_config']}")
    ckpt = checkpoint_for(config)
    # Never train (or re-evaluate) a multi-channel variant on missing pools —
    # DRDataset would silently feed zero channels.
    check_seg_channels(config, config["phases"]["phase1_frozen"]["manifest_train"],
                       job["id"])

    CFG_DIR.mkdir(parents=True, exist_ok=True)
    cfg_path = CFG_DIR / f"{job['id']}.yaml"
    train_log = RUNBOOK / f"{job['id']}_train.log"
    eval_log = RUNBOOK / f"{job['id']}_eval.log"

    started = time.time()
    trained = False
    if ckpt.is_file():
        print(f"  [skip-train] {job['id']}: {ckpt} exists")
    else:
        attempt = 0
        while True:
            with open(cfg_path, "w") as f:
                yaml.safe_dump(config, f, sort_keys=False)
            cmd = [PYTHON, "-u", "-m", "src.train", "--config", str(cfg_path)]
            print(f"  [train] {job['id']} attempt={attempt}")
            rc, out = run_cmd(cmd, train_log, env)
            if rc == 0 and ckpt.is_file():
                trained = True
                break
            oom = "out of memory" in out.lower() or "cuda out of memory" in out.lower()
            if oom and attempt < oom_retries:
                attempt += 1
                config = halve_batch_sizes(config)
                print(f"  [oom-retry {attempt}] {job['id']} -> "
                      f"batch {[(k, v.get('batch_size')) for k, v in config['phases'].items()]}")
                continue
            raise RuntimeError(
                f"{job['id']} training failed rc={rc} oom={oom}\n{out[-3000:]}"
            )

    # ── evaluate ────────────────────────────────────────────────────────────
    if latest_eval_for(ckpt) is None:
        cmd = [PYTHON, "-u", "-m", "src.eval.evaluate",
               "--checkpoint", str(ckpt),
               "--manifest", str(manifest_test),
               "--log-dir", str(REPO / "saved/logs")]
        print(f"  [eval]   {job['id']}")
        rc, out = run_cmd(cmd, eval_log, env)
        if rc != 0:
            raise RuntimeError(f"{job['id']} eval failed rc={rc}\n{out[-3000:]}")
    else:
        print(f"  [skip-eval] {job['id']}")

    ev = latest_eval_for(ckpt)
    if ev is None:
        raise RuntimeError(f"{job['id']}: no eval record found for {ckpt}")

    record = {
        "id": job["id"],
        "block": job["block"],
        "variant": job["variant"] or "baseline_3ch",
        "experiment": job["experiment"],
        "arch": job["arch"],
        "fold": job["fold"],
        "seed": job["seed"],
        "lodo_config": job["lodo_config"],
        "split": "balanced" if "lodo_balanced" in job["lodo_config"] else "unbalanced",
        "checkpoint": str(ckpt),
        "manifest_test": str(manifest_test),
        "n_samples": ev.get("n_samples"),
        "metrics": ev.get("metrics"),
        "confusion_matrix": ev.get("confusion_matrix"),
        "trained_this_call": trained,
        "note": job["note"],
        "recorded_at": datetime.datetime.now().isoformat(),
        "wall_sec": round(time.time() - started, 1),
    }
    with open(RESULTS, "a") as f:
        f.write(json.dumps(record) + "\n")
    m = record["metrics"]
    print(f"  [done]   {job['id']}  QWK={m['qwk']:.4f} F1={m['macro_f1']:.4f} "
          f"n={record['n_samples']} trained={trained}")
    return record


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--block", action="append", choices=list("ABC"))
    ap.add_argument("--only", action="append", default=None,
                    help="Run only jobs whose id contains this substring.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--oom-retries", type=int, default=2)
    ap.add_argument("--max-failures", type=int, default=10,
                    help="Stop early after this many failed jobs (a broken "
                         "environment should not burn the whole budget).")
    ap.add_argument("--fresh", action="store_true",
                    help="Ignore the results file (still never overwrites an "
                         "existing checkpoint, but will re-evaluate).")
    args = ap.parse_args()

    jobs = build_jobs()
    if args.block:
        jobs = [j for j in jobs if j["block"] in set(args.block)]
    if args.only:
        jobs = [j for j in jobs if any(s in j["id"] for s in args.only)]

    if args.list:
        done = set() if args.fresh else done_ids()
        print(f"{len(jobs)} jobs ({sum(1 for j in jobs if j['id'] in done)} already recorded)")
        for j in jobs:
            mark = "DONE" if j["id"] in done else "    "
            print(f" {mark} p{j['priority']:02d} {j['block']} {j['id']}")
        return 0

    RUNBOOK.mkdir(parents=True, exist_ok=True)
    done = set() if args.fresh else done_ids()
    env = _env()
    n_run = 0
    failures: list[str] = []
    stop_early = False
    for job in jobs:
        if args.limit is not None and n_run >= args.limit:
            break
        if job["id"] in done:
            continue
        if stop_early:
            break
        write_status(f"RUNNING {job['id']} "
                     f"(recorded {len(done)}/{len(jobs)}, this call {n_run}, "
                     f"failures {len(failures)})")
        try:
            execute(job, env, args.oom_retries)
            done.add(job["id"])
            n_run += 1
        except Exception as exc:  # noqa: BLE001
            # Fail SOFT: one bad run must not cost the other eighty. Every
            # successful job is already on disk, so a later invocation
            # retries exactly these ids.
            failures.append(job["id"])
            _log_failure(job, exc)
            print(f"\nFAILED {job['id']}: {exc}", file=sys.stderr)
            if len(failures) >= args.max_failures:
                write_status(f"ABORTING after {len(failures)} consecutive-class "
                             f"failures")
                stop_early = True

    if failures:
        write_status(f"run_matrix finished with {len(failures)} failed / "
                     f"{len(jobs)} jobs — recorded {len(done)}. "
                     f"See saved/logs/_runbook/matrix_failures.jsonl")
        print(f"\n{len(failures)} job(s) failed; rerun to retry only those:")
        for f in failures:
            print(f"  {f}")
        # Non-zero so that scripts/runbook.sh's `step_soft 20_matrix` does NOT
        # set its done-marker: the next launch must retry these ids instead of
        # marking the matrix complete and running phase 3 on a partial result.
        return 1
    write_status(f"run_matrix COMPLETE — {len(done)}/{len(jobs)} jobs recorded")
    print(f"\nCOMPLETE — {n_run} jobs run in this call, {len(done)}/{len(jobs)} total")
    return 0


def _log_failure(job: dict, exc: Exception) -> None:
    path = RUNBOOK / "matrix_failures.jsonl"
    with open(path, "a") as f:
        f.write(json.dumps({
            "id": job["id"],
            "error": str(exc)[:4000],
            "at": datetime.datetime.now().isoformat(),
        }) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
