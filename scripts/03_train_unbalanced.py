#!/usr/bin/env python
"""UNBALANCED run: all images in natural proportions, per-threshold class-weighted CORN\n(imbalance_fix = class_weights | sqrt_sampler | none; RGB, 3 channels).

Usage:
  python scripts/03_train_unbalanced.py --dry-run                         # print the run matrix and what would happen
  python scripts/03_train_unbalanced.py --smoke --archs convnext_tiny --folds aptos --seeds 42
  python scripts/03_train_unbalanced.py --archs convnext_tiny --folds aptos --seeds 42
  python scripts/03_train_unbalanced.py --set schedule.phase2_max_steps=3000 --force
All options: --archs --folds --seeds --config --set --dry-run --smoke --force --pilot --profile
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.cli import main_stage  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main_stage(script="03_train_unbalanced.py", variant="3ch", fixed_pool='unbalanced'))
