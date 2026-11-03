#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# GradeEye redo — resumable end-to-end runbook.
#
#   bash scripts/runbook.sh            # run (or resume) everything
#   bash scripts/runbook.sh --status   # print where we are, change nothing
#
# EVERY step is idempotent: a marker file under saved/logs/_runbook/done/
# records completion, and each step itself skips work that is already on disk
# (segmentation checkpoints, mask pools, training checkpoints, eval records).
# Re-running this script after a crash, a Ctrl-C, or a power outage continues
# from the first unfinished step. No step ever overwrites another's outputs:
#   * segmentation checkpoints  saved/checkpoints/{seg_multitask,seg_union}/
#   * mask pools                 data/processed/segmentation_pooled_{ma,he,ex,se,union}/
#   * training checkpoints       saved/checkpoints/<variant-or-experiment>/...
#   * training logs              saved/logs/<variant-or-experiment>/...
#   * evaluation records         saved/logs/eval_results.jsonl   (append-only)
#   * matrix records             saved/logs/matrix_results.jsonl (append-only)
#
# Steps 10..15 and 20/30 are SOFT: a failure is recorded in
# saved/logs/_runbook/<step>.log and the runbook moves on, because the 3-channel
# baseline jobs do not need the segmentation pools and must not be lost to a
# single bad step. prune_pools is the one exception: it re-verifies pool
# coverage itself before it releases anything.
#
# Launch detached so it survives the controlling terminal:
#   setsid nohup bash scripts/runbook.sh > saved/logs/_runbook/runbook.log 2>&1 < /dev/null &
#
# scripts/watchdog.sh relaunches this file if it ever dies mid-way.
# ─────────────────────────────────────────────────────────────────────────────
set -uo pipefail

# Reclaim fragmented blocks — PyTorch's own OOM message recommends this, and
# the 16 GB card is tight for both the U-Net and swinv2/maxvit.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO"

PY="$SCRIPT_DIR/_pvrun.sh"
RB="$REPO/saved/logs/_runbook"
DONE="$RB/done"
mkdir -p "$DONE" "$RB/cfg"

log()  { echo "[$(date '+%F %T')] $*"; }
fail() { echo "[$(date '+%F %T')] FAILED: $*" >&2; echo "FAILED: $*" > "$RB/FAILED"; exit 1; }
status(){ echo "$*" > "$REPO/saved/logs/_STATUS.txt"; }

if [ "${1:-}" = "--status" ]; then
  echo "--- STATUS ---";   cat "$REPO/saved/logs/_STATUS.txt" 2>/dev/null
  echo "--- STEPS ---";    ls -1 "$DONE" 2>/dev/null
  echo "--- FAILED ---";   cat "$RB/FAILED" 2>/dev/null || echo "(none)"
  echo "--- matrix failures ---"
  tail -5 "$RB/matrix_failures.jsonl" 2>/dev/null || echo "(none)"
  echo "--- matrix records ---"
  if [ -f "$REPO/saved/logs/matrix_results.jsonl" ]; then
    wc -l < "$REPO/saved/logs/matrix_results.jsonl"
  else echo 0; fi
  exit 0
fi

rm -f "$RB/FAILED"

# Like `step`, but a failure does not abort the runbook. The marker is NOT set,
# so a later invocation retries the step.
step_soft() {
  local name="$1"; shift
  if [ -f "$DONE/$name" ]; then log "skip  $name (done)"; return 0; fi
  log "START $name (soft)"
  status "STEP $name (soft)"
  local t0=$SECONDS rc=0
  if "$@" > "$RB/$name.log" 2>&1; then
    touch "$DONE/$name"
    log "OK    $name ($((SECONDS - t0))s)"
    return 0
  else
    rc=$?
  fi
  sed 's/^/    /' < <(tail -30 "$RB/$name.log")
  log "WARN  $name rc=$rc — continuing (see $RB/$name.log)"
  status "WARN $name rc=$rc — continuing"
  return 0
}

# ── step wrapper: runs <cmd...> only if the marker is absent ────────────────
step() {
  local name="$1"; shift
  if [ -f "$DONE/$name" ]; then log "skip  $name (done)"; return 0; fi
  log "START $name"
  status "STEP $name"
  local t0=$SECONDS rc=0
  if "$@" > "$RB/$name.log" 2>&1; then
    touch "$DONE/$name"
    log "OK    $name ($((SECONDS - t0))s)"
    return 0
  else
    rc=$?
  fi
  sed 's/^/    /' < <(tail -40 "$RB/$name.log")
  fail "$name rc=$rc (see $RB/$name.log)"
}

# ── 0. wait for the backbone smoke test, then verify model yamls ────────────
wait_for_smoke() {
  local deadline=$(( $(date +%s) + 14400 ))
  while :; do
    if [ -f saved/logs/_smoke_backbones.tsv ] && ! ls configs/models/*.smoke_bak >/dev/null 2>&1; then
      local rows; rows=$(($(wc -l < saved/logs/_smoke_backbones.tsv) - 1))
      if [ "$rows" -ge 5 ]; then
        echo "smoke complete:"; cat saved/logs/_smoke_backbones.tsv
        bash "$PY" -c "
import glob, yaml
for p in sorted(glob.glob('configs/models/*.yaml')):
    with open(p) as f: d = yaml.safe_load(f)
    d['phases']['phase1_frozen']['num_epochs'] = 5
    ph = d['phases']['phase2_full_training']
    ph['num_epochs'] = 20; ph['min_epochs'] = 8; ph['overfitting_patience'] = 5
    with open(p, 'w') as f: yaml.dump(d, f, sort_keys=False)
print('model yamls restored to 5 / 20 / 8 / 5')
"
        grep -H num_epochs configs/models/*.yaml
        return 0
      fi
    fi
    [ "$(date +%s)" -gt "$deadline" ] && { echo "timeout waiting for smoke"; return 1; }
    sleep 30
  done
}

# ── 1. segmentation ─────────────────────────────────────────────────────────
# Measured on this card: UNetVessel(efficientnet_b4, 5 heads, 384²) peaks at
# 6.4 GiB @ bs8, 12.75 GiB @ bs16, and OOMs at bs24 — so bs16 is the default
# and an OOM failure halves it and retries instead of giving up.
seg_train() {
  local heads="$1" out="$2" bs=16 try rc tmp
  for try in 1 2 3; do
    tmp="$(mktemp)"
    # tee keeps the runbook log complete while letting us read the exit reason.
    if bash "$PY" -u -m src.segmentation.train_multitask \
        --heads "$heads" --epochs 30 --batch-size "$bs" --seed 42 \
        --output-dir "$out" 2>&1 | tee "$tmp"; then
      rm -f "$tmp"
      return 0
    fi
    rc=${PIPESTATUS[0]}
    if grep -qiE "out of memory|OutOfMemoryError" "$tmp"; then
      rm -f "$tmp"
      bs=$((bs / 2))
      if [ "$bs" -lt 4 ]; then
        echo "[seg] $heads: CUDA OOM even at batch-size 4, giving up"
        return 1
      fi
      echo "[seg] $heads: CUDA OOM at batch-size $((bs * 2)), retrying with $bs"
      continue
    fi
    rm -f "$tmp"
    echo "[seg] $heads failed rc=$rc (not an OOM — not retrying)"
    return 1
  done
  return 1
}
train_multitask() { seg_train multi  saved/checkpoints/seg_multitask; }
train_union()     { seg_train union  saved/checkpoints/seg_union; }
seg_eval() {
  bash "$PY" -u -m src.segmentation.train_multitask \
      --heads multi --eval-only --checkpoint saved/checkpoints/seg_multitask/best.pt
  echo "--- union control ---"
  bash "$PY" -u -m src.segmentation.train_multitask \
      --heads union --eval-only --checkpoint saved/checkpoints/seg_union/best.pt
}

# ── 2. pools ────────────────────────────────────────────────────────────────
generate_pools() {
  # --mode soft is pre-registered: see the measured rationale at the top of
  # src/segmentation/generate_pools_multitask.py (probe_heads.json).
  bash "$PY" -u -m src.segmentation.generate_pools_multitask \
      --checkpoint saved/checkpoints/seg_multitask/best.pt \
      --sources eyepacs aptos messidor2 ddr \
      --mode soft
}
# Re-used by both the gate step and prune_pools.
#
# The contract that matters is `src/data/datasets.py:125-132`: DRDataset finds
# a mask ONLY at `<seg_dir>/<basename>` or `<seg_dir>/<stem>.png`. A pool laid
# out as `<seg_dir>/<source>/<file>.png` would therefore be 100% invisible to
# training and DRDataset would silently substitute an all-zero channel — so the
# gate resolves masks through DRDataset's own rules rather than assuming a
# layout. It also checks file counts (all five pools must cover every one of the
# 106,630 processed images) and that each resolved mask is 384x384 uint8.
coverage_check() {
  bash "$PY" - <<'PYEOF'
from pathlib import Path
import sys, cv2, os, random, numpy as np
POOLS = ("ma", "he", "ex", "se", "union")
SOURCES = ("eyepacs", "aptos", "messidor2", "ddr")
processed = Path("data/processed")
images = []
for s in SOURCES:
    d = processed / s
    if not d.is_dir():
        print(f"MISSING source dir {d}"); sys.exit(1)
    images += [d / f for f in os.listdir(d) if f.endswith((".png", ".jpg", ".jpeg"))]
total = len(images)
print("expected images:", total, "per source:",
      {s: sum(1 for i in images if i.parent.name == s) for s in SOURCES})
bad = []
for p in POOLS:
    root = processed / f"segmentation_pooled_{p}"
    if not root.is_dir():
        bad.append(f"{p}: {root} does not exist"); continue
    n = sum(1 for _ in root.rglob("*.png"))
    if n != total:
        bad.append(f"{p}: {n} files != {total}")
    print(f"  {p:6s} {n}/{total}")
# Resolve through DRDataset's rules: <seg_dir>/<basename> then <seg_dir>/<stem>.png
random.seed(0)
sample = random.sample(images, min(50, len(images)))
resolved = 0
acc = {p: [0.0, 0, 0] for p in POOLS}   # sum, nonzero count, element count
for img in sample:
    base, stem = img.name, img.stem
    ok = True
    for p in POOLS:
        root = processed / f"segmentation_pooled_{p}"
        m = None
        for c in (root / base, root / f"{stem}.png"):
            m = cv2.imread(str(c), cv2.IMREAD_UNCHANGED)
            if m is not None:
                break
        if m is None:
            bad.append(f"{p}: DRDataset cannot resolve {base}"); ok = False
        elif m.shape != (384, 384) or m.dtype != np.uint8:
            bad.append(f"{p}: {base} shape={m.shape} dtype={m.dtype} (want (384,384) uint8)")
            ok = False
        else:
            acc[p][0] += float(m.astype(np.float64).sum())
            acc[p][1] += int((m > 0).sum())
            acc[p][2] += m.size
    resolved += int(ok)
print("per-pool density over the sample (soft pools must be dense):")
for p in POOLS:
    if acc[p][2] == 0:
        continue
    nz = acc[p][1] / acc[p][2]
    print(f"  {p:6s} mean={acc[p][0] / acc[p][2] / 255.0:.4f} nonzero={nz:.4f}")
    # An all-zero pool is exactly the silent failure the DRDataset fallback
    # would otherwise hide from us, so it is a hard gate condition.
    if nz < 0.5:
        bad.append(f"{p}: only {nz:.4f} of sampled pixels are non-zero — "
                   f"pool looks empty (would train as a dead channel)")
print(f"resolved {resolved}/{len(sample)} images x {len(POOLS)} pools via DRDataset rules")
if bad:
    print("COVERAGE GATE FAILED:")
    for b in bad[:20]:
        print("  ", b)
    sys.exit(1)
print("coverage gate PASSED")
PYEOF
}
pool_gate() { coverage_check; }
prune_pools() {
  # Reached only after the coverage gate step, but re-verified here so that a
  # partial or corrupt pool set can never cost us the August baselines.
  # rm (not mv): the released space is required to write the new pools first.
  if ! coverage_check > "$RB/15_pool_recheck.log" 2>&1; then
    echo "pool coverage re-check FAILED — keeping all August pools."
    tail -8 "$RB/15_pool_recheck.log"
    return 0
  fi
  for p in soft tversky morph sobel; do
    d="data/processed/segmentation_pooled_$p"
    [ -d "$d" ] && { rm -rf "$d"; echo "removed superseded $d"; }
  done
  df -h . | tail -1
}

# ── 3. matrix + 4. analysis ─────────────────────────────────────────────────
run_matrix() { bash "$PY" -u scripts/run_matrix.py; }
phase3()     { bash "$PY" -u scripts/phase3_analysis.py; }

# ── execute ─────────────────────────────────────────────────────────────────
step       00_smoke         wait_for_smoke
step_soft  10_seg_multitask train_multitask
step_soft  11_seg_union     train_union
step_soft  12_seg_eval      seg_eval
step_soft  13_pools         generate_pools
step_soft  14_pool_gate     pool_gate
step_soft  15_prune_pools   prune_pools
step_soft  20_matrix        run_matrix
step_soft  30_analysis      phase3

status "runbook COMPLETE"
log "ALL STEPS COMPLETE"
ls -1 "$DONE"
