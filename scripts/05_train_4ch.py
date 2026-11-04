#!/usr/bin/env python
"""4-channel input: RGB + union lesion mask. Requires the mask cache from 02_train_segmentation.py.

Usage:
  python scripts/05_train_4ch.py --pool unbalanced --dry-run                         # print the run matrix and what would happen
  python scripts/05_train_4ch.py --pool unbalanced --smoke --archs convnext_tiny --folds aptos --seeds 42
  python scripts/05_train_4ch.py --pool unbalanced --archs convnext_tiny --folds aptos --seeds 42
  python scripts/05_train_4ch.py --pool unbalanced --set schedule.phase2_max_steps=3000 --force
All options: --archs --folds --seeds --config --set --dry-run --smoke --force --pilot --profile --pool
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.cli import main_stage  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main_stage(script="05_train_4ch.py", variant="4ch", fixed_pool=None))
