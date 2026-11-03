#!/usr/bin/env bash
# Periodic disk guard for the matrix run — see AGENTS.md §9.
#
# Every 10 minutes it removes <name>_step<N>.pt files whose <name>_best.pt
# exists beside them. Nothing else is touched, and a step file belonging to a
# still-running or crashed run is kept. Safe to run forever; safe to run twice.
#
#   setsid nohup bash scripts/prune_loop.sh > saved/logs/_runbook/prune_loop.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.." || exit 1
while true; do
  bash scripts/_pvrun.sh -u scripts/prune_step_ckpts.py >/dev/null 2>&1 || true
  df -h . | tail -1 >> saved/logs/_runbook/prune_loop.log
  sleep 600
done
