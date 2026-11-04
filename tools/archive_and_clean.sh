#!/usr/bin/env bash
# =============================================================================
# tools/archive_and_clean.sh  --  PHASE A: archive old material, clean the repo
#
#   bash tools/archive_and_clean.sh              # DRY RUN (default): prints only
#   bash tools/archive_and_clean.sh --apply      # actually move / git rm
#
# Nothing is ever deleted by this script:
#   * old results/docs/saved/... are MOVED (same filesystem => instant `mv`)
#     into archive/pre_reset_2026-11/
#   * old source files that are "removed for good" are first COPIED into
#     archive/pre_reset_2026-11/removed_code/<original path> and then `git rm`'d
#     (so they also stay in git history, see the suggested tag at the end)
#   * raw data under data/raw/ is NEVER touched.
#
# The owner already moved a lot by hand into ./archived-gradeeye/ (untracked,
# git-ignored).  With --adopt-existing (default ON) its content is moved into
# the archive folder too, so there is a single archive location.
#
# It is idempotent: anything already moved / removed is reported as "absent".
# =============================================================================
set -euo pipefail

APPLY=0
ADOPT=1
for a in "$@"; do
  case "$a" in
    --apply) APPLY=1 ;;
    --dry-run) APPLY=0 ;;
    --no-adopt) ADOPT=0 ;;
    -h|--help) sed -n 2,22p "$0"; exit 0 ;;
    *) echo "unknown argument: $a" >&2; exit 2 ;;
  esac
done

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
ARCHIVE="archive/pre_reset_2026-11"
REMOVED_CODE="$ARCHIVE/removed_code"
TOUCHED=()

mode() { [ "$APPLY" = 1 ] && echo "APPLY" || echo "DRY-RUN"; }
say()  { printf '%s\n' "$*"; }
note() { TOUCHED+=("$1"); }

say "== archive_and_clean.sh  [$(mode)]  repo=$ROOT =="
if ! git rev-parse --git-dir >/dev/null 2>&1; then
  say "ERROR: not a git repository"; exit 1
fi
say "HEAD: $(git rev-parse --short HEAD)  ($(git log -1 --format=%s))"
if [ -n "$(git status --porcelain)" ]; then
  say "NOTE: working tree has uncommitted changes (expected: the new pipeline code)."
fi

# ---------------------------------------------------------------- free disk --
say; say "== disk before =="
df -h . | sed -n '1,2p'

# --------------------------------------------------------------- 1. archive --
# Paths relative to repo root.  Missing/empty paths are reported and skipped.
# docs/: the NEW docs (METHODOLOGY.md, RUNNER_CHECKLIST.md) must stay; every
# other entry under docs/ is old and is added to the list below.
PROTECTED_DOCS=(docs/METHODOLOGY.md docs/RUNNER_CHECKLIST.md)
OLD_DOCS=()
if [ -d docs ]; then
  for d in docs/* docs/.[!.]*; do
    [ -e "$d" ] || continue
    keep=0; for k in "${PROTECTED_DOCS[@]}"; do [ "$d" = "$k" ] && keep=1; done
    [ "$keep" = 0 ] && OLD_DOCS+=("$d")
  done
fi
MOVE_LIST=(
  "${OLD_DOCS[@]}"
  saved
  staging
  results
  data/processed
  data/splits
  data/temp
  data/train
  data/val
  data/test
  data/lodo_balanced_summary.json
)

say; say "== 1. move old material into $ARCHIVE =="
[ "$APPLY" = 1 ] && mkdir -p "$ARCHIVE"

human_size() { du -sh "$1" 2>/dev/null | cut -f1; }

for p in "${MOVE_LIST[@]}"; do
  if [ ! -e "$p" ]; then say "  absent   : $p"; continue; fi
  # an existing but EMPTY directory carries nothing worth archiving
  if [ -d "$p" ] && [ -z "$(ls -A "$p")" ]; then say "  empty    : $p (left in place)"; continue; fi
  sz="$(human_size "$p")"
  say "  move     : $p  ($sz)  ->  $ARCHIVE/$p"
  note "MOVE $p ($sz)"
  if [ "$APPLY" = 1 ]; then
    mkdir -p "$ARCHIVE/$(dirname "$p")"
    if [ -e "$ARCHIVE/$p" ]; then
      say "    ERROR: destination exists: $ARCHIVE/$p -- refusing to overwrite"; exit 1
    fi
    mv "$p" "$ARCHIVE/$p"
    # tracked content that just disappeared from the work tree
    git add -A -- "$p" 2>/dev/null || true
  fi
done

# owner's manual pre-archive
if [ "$ADOPT" = 1 ] && [ -d archived-gradeeye ]; then
  sz="$(human_size archived-gradeeye)"
  say "  adopt    : archived-gradeeye/  ($sz) -> $ARCHIVE/owner_manual_archive/"
  note "ADOPT archived-gradeeye ($sz)"
  if [ "$APPLY" = 1 ]; then
    if [ -e "$ARCHIVE/owner_manual_archive" ]; then
      say "    ERROR: $ARCHIVE/owner_manual_archive exists -- refusing to overwrite"; exit 1
    fi
    mv archived-gradeeye "$ARCHIVE/owner_manual_archive"
  fi
fi

# -------------------------------------------------- 2. scripts/ (git rm all) --
say; say "== 2. scripts/: remove every old file (git rm), new numbered scripts replace them =="
OLD_SCRIPTS=()
while IFS= read -r f; do
  case "$f" in
    scripts/[0-9][0-9]_*.py) ;;            # the NEW numbered scripts: keep
    *) OLD_SCRIPTS+=("$f") ;;
  esac
done < <(git ls-files scripts)
if [ "${#OLD_SCRIPTS[@]}" -eq 0 ]; then
  say "  absent   : no old tracked files under scripts/ (already removed by the owner)"
else
  for f in "${OLD_SCRIPTS[@]}"; do
    say "  git rm   : $f"; note "GIT-RM $f"
    if [ "$APPLY" = 1 ]; then
      mkdir -p "$REMOVED_CODE/$(dirname "$f")"; cp -p "$f" "$REMOVED_CODE/$f" 2>/dev/null || true
      git rm -q -- "$f"
    fi
  done
fi

# ------------------------------------------ 3. code that is removed for good --
# Every path below is either (a) a dropped feature (CBAM, GroupNorm swap, SwinV2,
# CE baseline, ensembles, arm-C sampler, old variants, old segmentation
# variants, legacy/.bak) or (b) superseded by a new module of the same job.
say; say "== 3. remove old code (copied to $REMOVED_CODE first) =="
REMOVE_LIST=(
  # --- stale top-level agent instructions -------------------------------------
  AGENTS.md
  # --- dropped features -------------------------------------------------------
  src/models/cbam.py
  src/models/groupnorm_swap.py
  src/losses/ce_baseline.py
  src/ensemble
  src/segmentation                       # sobel/soft/tversky/morph + legacy.bak -> src/seg
  configs/variants                       # 4ch/5ch/7ch variant yamls + arm_c_capped_sampler
  configs/lodo_balanced
  configs/lodo_unbalanced
  configs/models                         # incl. SwinV2 -> configs/archs
  # --- superseded by new modules ---------------------------------------------
  src/models/dr_model.py                 # -> src/models/grader.py (no CBAM)
  src/models/backbone.py                 # -> src/models/grader.py
  src/models/head.py                     # -> src/models/grader.py
  src/preprocessing                      # -> src/data/imaging.py (neutral crop+resize)
  src/augmentation                       # -> src/training/augment.py (GPU, raw scale)
  src/config_merge.py                    # -> src/common/config.py
  src/train.py                           # -> scripts/03..06 + src/training/engine.py
  src/training/checkpoint.py
  src/training/checkpoint_io.py
  src/training/optim.py
  src/training/orchestrate.py
  src/training/progress.py
  src/training/trainer.py
  src/data/_00_manifests.py
  src/data/_01_preprocess.py
  src/data/_02_splits.py
  src/data/_03_segmentation.py
  src/data/_04_preprocessing_ops.py
  src/data/_05_dataset.py
  src/data/cli.py
  src/data/datasets.py
  src/data/lodo_configs.py
  src/data/lodo_split.py
  src/data/predecode_to_npy_shards.py
  src/data/stratified_split.py
  src/eval/calibrate_thresholds.py
  src/eval/evaluate.py
  src/eval/figures.py
  src/eval/latex_tables.py
  src/eval/probability_calibration.py
  src/eval/run_calibration_study.py
  src/eval/threshold_calibration.py
  src/eval/tta.py
)
# Also any *.bak / *.legacy* / *.orig file anywhere outside data/, archive/, .venv
while IFS= read -r f; do REMOVE_LIST+=("$f"); done < <(
  find . \( -path ./data -o -path ./archive -o -path ./archived-gradeeye -o -path ./.git -o -path ./.venv \) -prune -o \
       -type f \( -name '*.bak' -o -name '*.legacy*' -o -name '*.orig' \) -print | sed 's|^\./||')

for p in "${REMOVE_LIST[@]}"; do
  if [ ! -e "$p" ]; then say "  absent   : $p"; continue; fi
  say "  git rm   : $p"
  note "GIT-RM $p"
  if [ "$APPLY" = 1 ]; then
    mkdir -p "$REMOVED_CODE/$(dirname "$p")"
    cp -a "$p" "$REMOVED_CODE/$(dirname "$p")/"
    if git ls-files --error-unmatch "$p" >/dev/null 2>&1 || [ -n "$(git ls-files "$p")" ]; then
      git rm -r -q -- "$p"
    fi
    # untracked leftovers (src/data/* were git-ignored by the old unanchored `data/` rule)
    [ -e "$p" ] && rm -r -- "$p"
  fi
done
# stale bytecode of removed modules (harmless, but confusing)
say "  (also: __pycache__ directories are ignored by git and left alone)"

# ------------------------------------------------------------------- report --
say; say "== files touched (${#TOUCHED[@]}) =="
for t in "${TOUCHED[@]:-}"; do [ -n "$t" ] && say "  $t"; done

say; say "== sizes in $ARCHIVE =="
if [ -d "$ARCHIVE" ]; then du -sh "$ARCHIVE"/* 2>/dev/null || true; fi

say; say "== disk after =="
df -h . | sed -n '1,2p'

say; say "== suggested tag (NOT created by this script) =="
say "  Tag the pre-reset state BEFORE committing the new pipeline:"
say "    git tag -a pre-reset-2026-11 -m 'state before the 2026-11 pipeline reset' $(git rev-parse HEAD)"
say "    git push origin pre-reset-2026-11      # optional"
say
if [ "$APPLY" = 0 ]; then
  say ">> DRY RUN: nothing was changed.  Review the list above, then re-run with --apply."
fi
