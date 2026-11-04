"""Run folders, the DONE.json completion token, OS-level locking and crash/interrupt semantics.

Layout:  runs/<stage>/<arch>/<fold>/seed_<seed>/
            config.json  meta.json  train_log.csv  metrics.json
            val_logits.npz id_test_logits.npz ood_test_logits.npz  best.pt  DONE.json  .lock

Protocol (``execute_run``):
  * A run is COMPLETE iff ``DONE.json`` exists, parses, and every file it lists exists with the
    recorded size and sha256 (chunked hashing). Complete runs are skipped (unless ``force``).
  * A folder with content but no valid DONE.json is PARTIAL: everything except ``.lock`` is moved to
    ``runs/_discarded/<timestamp>/<relative run path>/`` and the run restarts from scratch
    (nothing is ever deleted).
  * DONE.json is written atomically (temp file + os.replace) by ``write_done`` ONLY after ``train_fn``
    returned normally with a natural end ("early_stop" | "max_steps"). Any exception, KeyboardInterrupt
    (Ctrl+C) or SIGTERM (converted to KeyboardInterrupt by ``graceful_signals``) propagates out of
    ``execute_run`` with no DONE.json written; the lock is released by the context manager.
  * Locking is ``fcntl.flock`` on ``<run>/.lock``: advisory, kernel-owned, released automatically when the
    process dies, so a stale lock file after a power cut never blocks a rerun, and two live processes can
    never train the same run. (The ``.lock`` file itself is never moved by the discard step.)
  * Seeds map to different folders (``seed_<seed>``): they cannot share or overwrite each other.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import fcntl
import os
import shutil
import signal
import time
from dataclasses import dataclass
from pathlib import Path

from src.common.fileio import atomic_write_json, file_manifest, read_json, sha256_file

NATURAL_ENDS = ("early_stop", "max_steps")
LOCK_NAME = ".lock"
DONE_NAME = "DONE.json"


class RunLocked(RuntimeError):
    """Another live process holds the lock of this run."""


def run_dir_for(runs_root: str | Path, stage: str, arch: str, fold: str, seed: int) -> Path:
    return Path(runs_root) / stage / arch / fold / f"seed_{seed}"


# --------------------------------------------------------------------------- #
# locking
# --------------------------------------------------------------------------- #
class RunLock:
    def __init__(self, run_dir: str | Path):
        self.path = Path(run_dir) / LOCK_NAME
        self._fd = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = open(self.path, "a+")
        try:
            fcntl.flock(self._fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            self._fd.close()
            self._fd = None
            raise RunLocked(f"{self.path} is locked by another process") from e
        return self

    def __exit__(self, *exc):
        if self._fd is not None:
            try:
                fcntl.flock(self._fd.fileno(), fcntl.LOCK_UN)
            finally:
                self._fd.close()
                self._fd = None
        return False


def is_locked(run_dir: str | Path) -> bool:
    """True if a live process holds the lock (non-blocking probe; no side effects on content)."""
    p = Path(run_dir) / LOCK_NAME
    if not p.exists():
        return False
    fd = open(p, "a+")
    try:
        fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
        return False
    except OSError:
        return True
    finally:
        fd.close()


# --------------------------------------------------------------------------- #
# inspection
# --------------------------------------------------------------------------- #
@dataclass
class RunStatus:
    state: str            # "missing" | "complete" | "partial"
    reason: str = ""
    has_content: bool = False


def _content(run_dir: Path) -> list[Path]:
    if not run_dir.is_dir():
        return []
    return [p for p in run_dir.iterdir() if p.name != LOCK_NAME]


def validate_done(run_dir: str | Path) -> tuple[bool, str]:
    """(ok, reason). Verifies DONE.json structure, then every listed file's size and sha256."""
    run_dir = Path(run_dir)
    done = run_dir / DONE_NAME
    if not done.exists():
        return False, "no DONE.json"
    try:
        rec = read_json(done)
    except Exception as e:  # noqa: BLE001
        return False, f"DONE.json unreadable: {e!r}"
    if not isinstance(rec, dict) or rec.get("complete") is not True or rec.get("natural_end") not in NATURAL_ENDS:
        return False, "DONE.json malformed (complete/natural_end)"
    files = rec.get("files")
    if not isinstance(files, dict) or not files:
        return False, "DONE.json lists no files"
    for rel, info in files.items():
        p = run_dir / rel
        if not p.is_file():
            return False, f"missing file {rel}"
        if p.stat().st_size != info.get("size"):
            return False, f"size mismatch {rel}"
        if sha256_file(p) != info.get("sha256"):
            return False, f"hash mismatch {rel}"
    return True, "ok"


def inspect_run(run_dir: str | Path) -> RunStatus:
    run_dir = Path(run_dir)
    has = bool(_content(run_dir))
    if not has:
        return RunStatus("missing", "no content", False)
    ok, why = validate_done(run_dir)
    return RunStatus("complete" if ok else "partial", why, True)


# --------------------------------------------------------------------------- #
# discard / done
# --------------------------------------------------------------------------- #
def discard_content(run_dir: str | Path, runs_root: str | Path, reason: str = "") -> Path | None:
    """Move every entry of ``run_dir`` except the lock file to runs/_discarded/<ts>/<rel run path>/."""
    run_dir, runs_root = Path(run_dir), Path(runs_root)
    items = _content(run_dir)
    if not items:
        return None
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
    try:
        rel = run_dir.resolve().relative_to(runs_root.resolve())
    except ValueError:
        rel = Path(run_dir.name)
    dest = runs_root / "_discarded" / stamp / rel
    dest.mkdir(parents=True, exist_ok=True)
    for p in items:
        shutil.move(str(p), str(dest / p.name))
    (dest / "DISCARD_REASON.txt").write_text(reason + "\n")
    return dest


def write_done(run_dir: str | Path, natural_end: str, extra: dict | None = None) -> dict:
    """Hash every file in the run folder and atomically write DONE.json (call LAST)."""
    if natural_end not in NATURAL_ENDS:
        raise ValueError(f"natural_end must be one of {NATURAL_ENDS}, got {natural_end!r}")
    run_dir = Path(run_dir)
    rec = {"complete": True, "natural_end": natural_end,
           "finished_at": _dt.datetime.now().isoformat(timespec="seconds"),
           "files": file_manifest(run_dir, exclude={DONE_NAME, LOCK_NAME}), **(extra or {})}
    atomic_write_json(run_dir / DONE_NAME, rec)
    return rec


# --------------------------------------------------------------------------- #
# execution
# --------------------------------------------------------------------------- #
def plan_action(run_dir: str | Path, force: bool = False) -> tuple[str, str]:
    """What ``execute_run`` would do, with no side effects: SKIP | RUN | RESTART | FORCE | LOCKED."""
    if is_locked(run_dir):
        return "LOCKED", "another process holds the lock"
    st = inspect_run(run_dir)
    if st.state == "complete":
        return ("FORCE", "complete; --force moves it to _discarded and retrains") if force else \
               ("SKIP", "valid DONE.json")
    if st.state == "partial":
        return "RESTART", f"partial run ({st.reason}) -> moved to _discarded, retrained from scratch"
    return "RUN", "new"


def execute_run(run_dir: str | Path, train_fn, *, runs_root: str | Path, force: bool = False,
                done_extra: dict | None = None) -> str:
    """Run ``train_fn(run_dir) -> natural_end`` under the full protocol. Returns the action taken."""
    run_dir = Path(run_dir)
    with RunLock(run_dir):
        st = inspect_run(run_dir)                       # re-check under the lock (another process may have finished)
        if st.state == "complete" and not force:
            return "SKIP"
        action = "FORCE" if st.state == "complete" else ("RESTART" if st.state == "partial" else "RUN")
        if st.has_content:
            discard_content(run_dir, runs_root, reason=f"{action}: {st.reason}")
        natural_end = train_fn(run_dir)
        if natural_end not in NATURAL_ENDS:
            raise RuntimeError(f"train_fn returned {natural_end!r}, not a natural end {NATURAL_ENDS}")
        write_done(run_dir, natural_end, done_extra)
        return action


@contextlib.contextmanager
def graceful_signals():
    """Convert SIGTERM into KeyboardInterrupt (like Ctrl+C) so ``finally`` blocks / lock release run."""
    def _raise(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    old = signal.signal(signal.SIGTERM, _raise)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, old)

