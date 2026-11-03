#!/bin/bash
# Smoke test EVERY backbone: 1 fold (messidor2) x 1 epoch per phase, 3-channel
# baseline (no seg_dir, so it does not depend on Phase-1 mask pools).
#
# Why this exists:
#   - convnext_small and swinv2_base have NEVER been executed in this repo.
#     An untested code path discovered at hour 30 of a 89-hour budget is the
#     single biggest schedule risk in Phase 0.
#   - It also measures sec/epoch per architecture on the RTX 5070 Ti, which
#     is the calibration input for GATE 0.
#
# All model yamls are backed up and restored regardless of outcome.
#
# Usage: bash scripts/smoke_all_backbones.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

PYRUN="$SCRIPT_DIR/_pvrun.sh"
LODO_CFG="configs/lodo_unbalanced/messidor2.yaml"
EXPERIMENT="_smoke_all"

MODELS=(configs/models/*.yaml)
BACKUPS=()
for m in "${MODELS[@]}"; do cp "$m" "$m.smoke_bak"; BACKUPS+=("$m.smoke_bak"); done
restore() {
  for b in "${BACKUPS[@]}"; do
    [ -f "$b" ] || continue
    cp "$b" "${b%.smoke_bak}"
    rm -f "$b"
  done
}
trap restore EXIT

echo "[$(date '+%F %T')] truncating every model yaml to 1 epoch / phase"
bash "$PYRUN" -c "
import glob, yaml
for p in glob.glob('configs/models/*.yaml'):
    with open(p) as f: d = yaml.safe_load(f)
    ph = d['phases']['phase1_frozen']; ph['num_epochs'] = 1
    ph = d['phases']['phase2_full_training']
    ph['num_epochs'] = 1; ph['min_epochs'] = 1; ph['overfitting_patience'] = 1
    with open(p, 'w') as f: yaml.dump(d, f, sort_keys=False)
" || { echo "smoke: config truncate FAILED"; exit 1; }

rm -rf "saved/checkpoints/$EXPERIMENT" "saved/logs/$EXPERIMENT"
mkdir -p saved/logs
SUMMARY="saved/logs/_smoke_backbones.tsv"
printf "arch\trc\tseconds\tsec_per_epoch\n" > "$SUMMARY"

overall=0
for m in "${MODELS[@]}"; do
  arch="$(basename "$m" .yaml)"
  log="saved/logs/_smoke_${arch}.log"
  echo "[$(date '+%F %T')] >>> $arch"
  t0=$(date +%s)
  bash "$PYRUN" -u -m src.train \
      --model-config "$m" \
      --lodo-config "$LODO_CFG" \
      --experiment-name "$EXPERIMENT" \
      > "$log" 2>&1
  rc=$?
  t1=$(date +%s)
  dt=$((t1 - t0))
  printf "%s\t%s\t%s\t%s\n" "$arch" "$rc" "$dt" "$dt" >> "$SUMMARY"
  if [ $rc -ne 0 ]; then
    echo "    FAILED rc=$rc — last 25 lines of $log:"
    tail -25 "$log"
    overall=1
  else
    echo "    ok in ${dt}s"
    grep -E "best_qwk|best QWK|Saved checkpoint|checkpoint:" "$log" | tail -3 | sed 's/^/    /'
  fi
done

echo
echo "=== smoke summary ==="
column -t -s $'\t' "$SUMMARY"
exit $overall
