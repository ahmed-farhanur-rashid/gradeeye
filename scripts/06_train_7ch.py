#!/usr/bin/env python
"""7-channel input: RGB + MA, HE, EX, SE lesion masks. Requires the mask cache from 02_train_segmentation.py.

Usage:
  python scripts/06_train_7ch.py --pool unbalanced --dry-run                         # print the run matrix and what would happen
  python scripts/06_train_7ch.py --pool unbalanced --smoke --archs convnext_tiny --folds aptos --seeds 42
  python scripts/06_train_7ch.py --pool unbalanced --archs convnext_tiny --folds aptos --seeds 42
  python scripts/06_train_7ch.py --pool unbalanced --set schedule.phase2_max_steps=3000 --force
All options: --archs --folds --seeds --config --set --dry-run --smoke --force --pilot --profile --pool
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.cli import main_stage  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main_stage(script="06_train_7ch.py", variant="7ch", fixed_pool=None))
