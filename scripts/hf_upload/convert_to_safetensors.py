"""Convert GradeEye (pipeline-2) checkpoints under models/ to safetensors staging trees.

For each COMPLETE run (valid DONE.json) under models/<stage>/<arch>/<fold>/seed_<n>/:
  grading runs -> model.safetensors from ckpt["ema_state"]   (EMA weights = paper metrics)
  segmenter    -> model.safetensors from ckpt["model_state"]
  plus byte-identical copies of config.json and meta.json, and for grading runs
  results/calibration/<stage>/<arch>/<fold>/seed_<n>.json -> calibration.json.

Repo mapping (stage -> HF repo):
  unbalanced     -> 3ch-unbalanced
  balanced       -> 3ch-balanced
  4ch_unbalanced -> 4ch-unbalanced
  7ch_unbalanced -> 7ch-unbalanced
  segmentation   -> seg-unet-5head   (path unet/fgadr_idrid/seed_42/)

Every safetensors file is round-trip verified (key set + torch.equal per tensor)
against the source checkpoint; JSON copies are byte-compared. Exits non-zero on
any mismatch.

  ../.venv/bin/python scripts/hf_upload/convert_to_safetensors.py
  ../.venv/bin/python scripts/hf_upload/convert_to_safetensors.py --stages unbalanced
"""
from __future__ import annotations

import argparse
import filecmp
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.training.runfolder import validate_done  # noqa: E402

STAGING = REPO / "staging/hf"
CAL_ROOT = REPO / "results/calibration"

STAGE_TO_REPO = {
    "unbalanced": "3ch-unbalanced",
    "balanced": "3ch-balanced",
    "4ch_unbalanced": "4ch-unbalanced",
    "7ch_unbalanced": "7ch-unbalanced",
    "segmentation": "seg-unet-5head",
}
GRADING_STAGES = [s for s in STAGE_TO_REPO if s != "segmentation"]


def convert_run(src: Path, dest: Path, state_key: str, cal_src: Path | None) -> tuple[int, int]:
    """Convert one run folder; returns (n_tensors, bytes). Raises on any verification failure."""
    ok, why = validate_done(str(src))
    if not ok:
        raise RuntimeError(f"{src}: invalid DONE ({why})")
    ck = torch.load(src / "best.pt", map_location="cpu", weights_only=False)
    if state_key not in ck:
        raise RuntimeError(f"{src}: best.pt missing {state_key!r} (keys: {list(ck)})")
    state = {k: v.detach().cpu().contiguous() for k, v in ck[state_key].items()}
    bad = [k for k, v in state.items() if not torch.is_tensor(v)]
    if bad:
        raise RuntimeError(f"{src}: non-tensor entries {bad[:3]}")

    dest.mkdir(parents=True, exist_ok=True)
    st_path = dest / "model.safetensors"
    save_file(state, str(st_path))

    # round-trip: reload and compare every tensor
    back = load_file(str(st_path))
    if set(back) != set(state):
        raise RuntimeError(f"{src}: safetensors key mismatch")
    for k in state:
        if not torch.equal(back[k], state[k]):
            raise RuntimeError(f"{src}: tensor mismatch at {k}")
    n_t, b = len(state), st_path.stat().st_size

    for name in ("config.json", "meta.json"):
        shutil.copy2(src / name, dest / name)
        if not filecmp.cmp(src / name, dest / name, shallow=False):
            raise RuntimeError(f"{src}: {name} copy mismatch")
    if cal_src is not None:
        shutil.copy2(cal_src, dest / "calibration.json")
        if not filecmp.cmp(cal_src, dest / "calibration.json", shallow=False):
            raise RuntimeError(f"{cal_src}: calibration copy mismatch")
    return n_t, b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="*", choices=sorted(STAGE_TO_REPO), default=None)
    ap.add_argument("--out", default=str(STAGING))
    args = ap.parse_args()
    stages = args.stages or list(STAGE_TO_REPO)
    out_root = Path(args.out)

    summary: dict[str, dict] = {}
    total_files = total_bytes = 0
    for stage in stages:
        repo = STAGE_TO_REPO[stage]
        src_root = REPO / "models" / stage
        if not src_root.is_dir():
            print(f"MISSING {src_root}", file=sys.stderr)
            return 1
        n_runs = n_files = 0
        n_bytes = 0
        # works for both layouts: grading <arch>/<fold>/seed_<n>/ and seg <enc>/<sets>/seed_<n>/
        runs = sorted({p.parent for p in src_root.rglob("seed_*/best.pt")})
        for run in runs:
            rel = run.relative_to(src_root)                 # e.g. convnext_tiny/aptos/seed_42
            cal = CAL_ROOT / stage / rel.with_suffix(".json") if stage != "segmentation" else None
            if stage != "segmentation" and not cal.is_file():
                print(f"MISSING calibration {cal}", file=sys.stderr)
                return 1
            n_t, b = convert_run(run, out_root / repo / rel,
                                 "model_state" if stage == "segmentation" else "ema_state", cal)
            n_runs += 1
            n_files += 4 if cal is not None else 3
            n_bytes += b
            print(f"  ok {repo}/{rel}  ({n_t} tensors, {b / 1e6:.1f} MB)", flush=True)
        summary[repo] = {"runs": n_runs, "files": n_files, "weight_bytes": n_bytes}
        total_files += n_files
        total_bytes += n_bytes
        print(f"{repo}: {n_runs} runs, {n_files} files, weights {n_bytes / 1e9:.2f} GB", flush=True)

    print(f"\nTOTAL: {sum(s['runs'] for s in summary.values())} runs, "
          f"{total_files} files, weights {total_bytes / 1e9:.2f} GB — all round-trip verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
