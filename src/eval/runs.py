"""Discover completed runs on disk and load their saved logits / metrics (no GPU, no training code imported)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.common.fileio import read_json
from src.training.runfolder import DONE_NAME, validate_done

SPLITS = ("val", "id_test", "ood_test")


@dataclass(frozen=True)
class RunInfo:
    stage: str
    arch: str
    fold: str
    seed: int
    path: Path

    @property
    def variant(self) -> str:
        return parse_stage(self.stage)[0]

    @property
    def pool(self) -> str:
        return parse_stage(self.stage)[1]


def parse_stage(stage: str) -> tuple[str, str]:
    """'unbalanced' -> ('3ch','unbalanced'); '7ch_balanced' -> ('7ch','balanced')."""
    if stage in ("unbalanced", "balanced"):
        return "3ch", stage
    v, p = stage.split("_", 1)
    return v, p


def discover_runs(runs_root: str | Path, stages=None, archs=None, folds=None, seeds=None,
                  verify: bool = True, skip_invalid: bool = True) -> list[RunInfo]:
    """All COMPLETE runs (valid DONE.json; with ``verify`` the file hashes are re-checked)."""
    root = Path(runs_root)
    out: list[RunInfo] = []
    if not root.is_dir():
        return out
    for sd in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        if stages and sd.name not in stages:
            continue
        for ad in sorted(p for p in sd.iterdir() if p.is_dir()):
            if archs and ad.name not in archs:
                continue
            for fd in sorted(p for p in ad.iterdir() if p.is_dir()):
                if folds and fd.name not in folds:
                    continue
                for rd in sorted(p for p in fd.iterdir() if p.is_dir() and p.name.startswith("seed_")):
                    seed = int(rd.name.split("_")[1])
                    if seeds and seed not in seeds:
                        continue
                    if not (rd / DONE_NAME).exists():
                        continue
                    if verify:
                        ok, why = validate_done(rd)
                        if not ok:
                            if skip_invalid:
                                print(f"[runs] skipping {rd}: {why}")
                                continue
                    out.append(RunInfo(sd.name, ad.name, fd.name, seed, rd))
    return out


def load_logits(run_dir: str | Path, split: str) -> dict:
    z = np.load(Path(run_dir) / f"{split}_logits.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def load_metrics(run_dir: str | Path) -> dict:
    return read_json(Path(run_dir) / "metrics.json")
