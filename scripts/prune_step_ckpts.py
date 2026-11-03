#!/usr/bin/env python3
"""Delete *rolling* step checkpoints for jobs that have already finished.

`src/training/checkpoint.py::rolling_checkpoint_cleanup` keeps the last three
`*_step<N>.pt` files per run so a killed job can resume. Once the job has a
`*_best.pt` the run is over — `run_matrix.py` skips any job whose best.pt
exists, so those step files can never be read again, and at ~0.35–0.45 GB each
they are the single largest growing consumer of disk during the matrix
(76 training jobs x 4 files would need ~120 GB against ~99 GB free).

Deletion rule, deliberately minimal:

    delete <name>_step<N>.pt  iff  <name>_best.pt exists in the same directory

`best.pt`, every non-step file, and every step file whose run has not produced a
best.pt are left untouched. Nothing else in `saved/` is touched. `--dry-run`
prints the same list without deleting.

This is storage management of *intermediate* training state, not results: the
results (`best.pt`, the epoch/train logs, `saved/logs/*.jsonl`) all survive.

Usage:
    bash scripts/_pvrun.sh -u scripts/prune_step_ckpts.py [--dry-run]
"""
from __future__ import annotations

import argparse
import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CKPT_ROOT = REPO / "saved/checkpoints"
LOG = REPO / "saved/logs/_runbook/prune_step_ckpts.log"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--root", default=str(CKPT_ROOT))
    args = ap.parse_args()

    root = Path(args.root)
    freed = 0
    kept_steps = 0
    removed = []
    for p in sorted(root.rglob("*_step*.pt")):
        if not p.is_file():
            continue
        # lodo_aptos_convnext_tiny_step10046.pt -> lodo_aptos_convnext_tiny_best.pt
        stem = p.name[: p.name.index("_step")]
        best = p.with_name(f"{stem}_best.pt")
        if not best.is_file():
            kept_steps += 1
            continue
        size = p.stat().st_size
        freed += size
        removed.append((str(p.relative_to(REPO)), size))
        if not args.dry_run:
            p.unlink()

    verb = "WOULD FREE" if args.dry_run else "freed"
    lines = [
        f"[{datetime.datetime.now().isoformat(timespec='seconds')}] "
        f"{'dry-run ' if args.dry_run else ''}"
        f"{len(removed)} step checkpoint(s), {verb} {freed / 1e9:.2f} GB, "
        f"kept {kept_steps} step file(s) whose run has no best.pt yet",
    ]
    for path, size in removed:
        lines.append(f"    {size / 1e9:5.2f} GB  {path}")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
