"""Upload staged repos under staging/hf/ to the gradeeye Hugging Face org.

create (private) -> upload_folder -> verify (paths, sizes, LFS sha256 vs local) ->
write staging/hf/_upload_summary.json. Repos are left PRIVATE; flipping to public
is a separate deliberate step.

  ../.venv/bin/python scripts/hf_upload/upload.py
  ../.venv/bin/python scripts/hf_upload/upload.py --repo 3ch-unbalanced
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi

REPO = Path(__file__).resolve().parents[2]
STAGING = REPO / "staging/hf"
REPOS = ["3ch-unbalanced", "3ch-balanced", "4ch-unbalanced", "7ch-unbalanced", "seg-unet-5head"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", action="append", choices=REPOS, help="subset (repeatable)")
    ap.add_argument("--allow-nonempty", action="store_true")
    args = ap.parse_args()
    targets = args.repo or REPOS

    api = HfApi()
    print(f"authed as {api.whoami()['name']}", flush=True)
    failures: list[str] = []
    summary: dict[str, dict] = {}

    for name in targets:
        repo_id = f"gradeeye/{name}"
        folder = STAGING / name
        if not folder.is_dir():
            failures.append(f"{repo_id}: missing staging {folder}")
            continue
        # never ship bytecode caches (e.g. left by local smoke imports)
        for pyc in folder.rglob("__pycache__"):
            shutil.rmtree(pyc, ignore_errors=True)
        local = {str(p.relative_to(folder)): p for p in folder.rglob("*") if p.is_file()}
        if not local:
            failures.append(f"{repo_id}: empty staging")
            continue
        size = sum(p.stat().st_size for p in local.values())
        print(f"\n=== {repo_id}: {len(local)} files, {size / 1e9:.2f} GB", flush=True)

        # pre-flight: repo must not already hold files
        try:
            info = api.repo_info(repo_id, repo_type="model")
            n = len(list(info.siblings or []))
            if n and not args.allow_nonempty:
                failures.append(f"{repo_id}: already has {n} files (pass --allow-nonempty)")
                print("ABORT: non-empty", flush=True)
                continue
        except Exception:
            api.create_repo(repo_id, repo_type="model", private=True, exist_ok=False)
            print("created (private)", flush=True)

        t0 = time.time()
        api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="model",
                          commit_message="GradeEye pipeline-2 checkpoints (EMA) + configs + calibration")
        dt = time.time() - t0
        print(f"uploaded in {dt:.0f}s", flush=True)

        # verify: paths (minus HF's .gitattributes), sizes, LFS sha256
        info = api.repo_info(repo_id, repo_type="model", files_metadata=True)
        remote = {s.rfilename: s for s in info.siblings if s.rfilename != ".gitattributes"}
        bad: list[str] = []
        if set(remote) != set(local):
            bad.append(f"paths remote-only={sorted(set(remote) - set(local))[:5]} "
                       f"local-only={sorted(set(local) - set(remote))[:5]}")
        for rel, p in local.items():
            if rel not in remote:
                continue
            s = remote[rel]
            if s.size != p.stat().st_size:
                bad.append(f"{rel}: size {s.size} != {p.stat().st_size}")
            lfs = getattr(s, "lfs", None)
            if lfs and lfs.get("oid") and lfs["oid"] != sha256(p):
                bad.append(f"{rel}: LFS sha mismatch")
        if bad:
            failures.append(f"{repo_id}: {'; '.join(bad[:3])}")
            print(f"VERIFY FAIL: {bad[:3]}", flush=True)
            summary[repo_id] = {"status": "verify_failed", "files": len(local), "bytes": size}
        else:
            print(f"VERIFY OK ({len(local)} files, sizes + LFS sha256 match, still PRIVATE)",
                  flush=True)
            summary[repo_id] = {"status": "uploaded_private_verified", "files": len(local),
                                "bytes": size, "elapsed_s": round(dt, 1)}

    out = STAGING / "_upload_summary.json"
    prev = json.loads(out.read_text()) if out.exists() else {}
    prev.update(summary)
    out.write_text(json.dumps(prev, indent=2, sort_keys=True))
    print(f"\nsummary -> {out}")
    if failures:
        print("FAILURES:", *failures, sep="\n  ")
        return 1
    print("ALL TARGETS UPLOADED + VERIFIED (private)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
