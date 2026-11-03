#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Watchdog for scripts/runbook.sh.
#
#   setsid nohup bash scripts/watchdog.sh > saved/logs/_runbook/watchdog.log 2>&1 < /dev/null &
#
# Every 5 minutes it checks that a runbook process is alive. If the runbook
# died (OOM killer, stray kill, an unhandled `set -u` abort, a laptop resume
# that dropped it) and no step is currently executing, it relaunches it.
# It never relaunches while work is in flight, so a restart is always safe —
# every runbook step is idempotent and skips what is already on disk.
# It stops once the runbook reports ALL STEPS COMPLETE.
# ─────────────────────────────────────────────────────────────────────────────
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO"

RB="$REPO/saved/logs/_runbook"
LOG="$RB/runbook.log"
WATCHDOG_LOG="$RB/watchdog.log"
mkdir -p "$RB/done"

wlog() { echo "[$(date '+%F %T')] $*"; }

relaunch() {
  setsid nohup bash scripts/runbook.sh >> "$LOG" 2>&1 < /dev/null &
  disown
  wlog "relaunched runbook (pid $!)"
}

wlog "watchdog started"
while :; do
  sleep 300

  if grep -q "ALL STEPS COMPLETE" "$LOG" 2>/dev/null; then
    wlog "runbook finished — watchdog exiting"
    exit 0
  fi
  if [ -f "$RB/FAILED" ]; then
    wlog "runbook reported FAILED — see $RB/FAILED (not restarting)"
    exit 1
  fi

  # A live runbook is doing nothing for us to fix.
  if pgrep -f "bash scripts/runbook.sh" > /dev/null 2>&1; then
    continue
  fi

  # Never start a second copy while a step's worker is still running.
  if pgrep -f "src.train|src.segmentation" > /dev/null 2>&1; then
    wlog "runbook gone but a worker is still running — waiting"
    continue
  fi

  wlog "runbook process missing — restarting"
  relaunch
done
