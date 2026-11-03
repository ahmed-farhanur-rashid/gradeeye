#!/usr/bin/env bash
# CPU-only refresh loop — keeps docs/analysis/ and the generated tables in
# docs/results.md in step with matrix_results.jsonl while the matrix runs.
# See AGENTS.md §1.
#
# Deliberately does NOT run phase3's `collect` stage: that allocates GPU
# memory next to the training job, and an OOM there would make run_matrix
# halve the batch size of a job already on disk (§4 comparability).
#
#   setsid nohup bash scripts/refresh_loop.sh > saved/logs/_runbook/refresh_loop.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.." || exit 1
while true; do
  {
    echo "===== $(date '+%F %T') refresh ====="
    bash scripts/_pvrun.sh -u scripts/phase3_analysis.py --stage summary \
         --allow-incomplete
    bash scripts/_pvrun.sh -u scripts/mk_results_tables.py
    echo "records: $(wc -l < saved/logs/matrix_results.jsonl)/92"
  } >> saved/logs/_runbook/refresh_loop.log 2>&1
  sleep 900
done
