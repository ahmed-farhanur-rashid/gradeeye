#!/usr/bin/env python
"""BALANCED run: all images kept, plain CORN, class-balanced sampler (max_ratio from\nconfigs/data.yaml / scripts/01_make_balanced.py). RGB, 3 channels.

Usage:
  python scripts/04_train_balanced.py --dry-run                         # print the run matrix and what would happen
  python scripts/04_train_balanced.py --smoke --archs convnext_tiny --folds aptos --seeds 42
  python scripts/04_train_balanced.py --archs convnext_tiny --folds aptos --seeds 42
  python scripts/04_train_balanced.py --set schedule.phase2_max_steps=3000 --force
All options: --archs --folds --seeds --config --set --dry-run --smoke --force --pilot --profile
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.cli import main_stage  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main_stage(script="04_train_balanced.py", variant="3ch", fixed_pool='balanced'))
