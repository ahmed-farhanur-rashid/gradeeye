"""
src/data/cli.py: CLI entry points for all data pipeline operations.

Run via:
    python -m src.data.cli <subcommand> [...]

Subcommands:
    manifests       build per-source manifest CSVs from raw label files
    preprocess      run the offline preprocessing pipeline over a source
    segmentation    fine-tune U-Net + pre-compute vessel masks
    splits          build LODO split CSVs (3 folds × 4 CSVs each)

The full LODO pipeline:
    python -m src.data.cli manifests --dataset all
    python -m src.data.cli preprocess --dataset all
    python -m src.data.cli segmentation --datasets aptos messidor2 eyepacs
    python -m src.data.cli splits --holdout all

Each subcommand wraps a library function under `src/data/_NN_*.py`.
"""
from __future__ import annotations

import argparse
import os
import sys

from src.data._00_manifests import BUILDERS, build_all_manifests, build_manifests_for
from src.data._01_preprocess import preprocess_sources
from src.data._02_splits import build_all_lodo_folds, build_lodo_split
from src.data._03_segmentation import finetune_unet, infer_masks_for_sources, load_unet
from src.data.stratified_split import eval_only_split, stratified_split, train_val_split


SOURCES = ("eyepacs", "aptos", "messidor2", "ddr")


# ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Subcommand implementations
# ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

def _cmd_manifests(args) -> int:
    """Build per-source (image_path, label) manifest CSVs."""
    if args.dataset == "all":
        build_all_manifests()
    else:
        build_manifests_for([args.dataset])
    return 0


def _cmd_splits_only(args) -> int:
    """Build legacy per-source splits from already-created manifests (back-compat)."""
    legacy = {
        "eyepacs":   lambda m: train_val_split(m, "eyepacs", "data/splits", train_frac=0.90),
        "aptos":     lambda m: stratified_split(m, "aptos", "data/splits", train_frac=0.80,
                                                 val_frac=0.10, test_frac=0.10),
        "messidor2": lambda m: eval_only_split(m, "messidor2", "data/splits"),
    }
    targets = list(SOURCES) if args.dataset == "all" else [args.dataset]
    for name in targets:
        manifest_path = f"data/processed/{name}_manifest.csv"
        if not os.path.exists(manifest_path):
            print(f"  Skipping {name}: {manifest_path} not found.")
            continue
        print(f"Building legacy splits for {name}...")
        legacy[name](manifest_path)
    return 0


def _cmd_preprocess(args) -> int:
    """Run the offline preprocessing pipeline over one or more sources."""
    targets = list(SOURCES) if args.dataset == "all" else [args.dataset]
    preprocess_sources(
        targets,
        use_anisotropic=args.anisotropic,
        use_all_channel_clahe=args.all_channel_clahe,
    )
    return 0


def _cmd_segmentation(args) -> int:
    """Fine-tune U-Net on DRIVE+IDRiD, then generate masks for listed sources."""
    if args.no_finetune and os.path.exists(args.checkpoint):
        print(f"Loaded existing U-Net weights from {args.checkpoint}")
        model = load_unet(args.checkpoint)
    else:
        print("Fine-tuning U-Net on DRIVE+IDRiD (or falling back to random init)...")
        model = finetune_unet(args.checkpoint, epochs=args.drive_epochs, batch_size=args.batch_size)

    infer_masks_for_sources(
        model, args.datasets,
        manifest_dir=args.manifest_dir,
        batch_size=args.batch_size,
    )
    return 0


def _cmd_splits(args) -> int:
    """Build LODO split CSVs."""
    if args.holdout == "all":
        build_all_lodo_folds(out_dir=args.out_dir, seed=args.seed)
    else:
        build_lodo_split(args.holdout, out_dir=args.out_dir, seed=args.seed)
    return 0


# ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Argument parser
# ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GradeEye data pipeline CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # manifests
    p = sub.add_parser("manifests", help="Build per-source manifest CSVs from raw labels.")
    p.add_argument("--dataset", choices=list(BUILDERS.keys()) + ["all"], default="all")

    # preprocess
    p = sub.add_parser("preprocess", help="Run the offline preprocessing pipeline.")
    p.add_argument("--dataset", choices=list(SOURCES) + ["all"], default="all")
    p.add_argument("--anisotropic", action="store_true",
                   help="Enable anisotropic filtering ablation.")
    p.add_argument("--all-channel-clahe", action="store_true",
                   help="Enable all-channel CLAHE ablation.")

    # segmentation
    p = sub.add_parser("segmentation", help="Fine-tune U-Net + pre-compute vessel masks.")
    p.add_argument("--datasets", nargs="+", default=["aptos", "messidor2"], choices=list(SOURCES))
    p.add_argument("--checkpoint", default="saved/checkpoints/unet_vessel.pt")
    p.add_argument("--no-finetune", action="store_true")
    p.add_argument("--drive-epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--manifest-dir", default="data/processed")

    # splits (LODO)
    p = sub.add_parser(
        "splits",
        help="Build LODO (Leave-One-Domain-Out) split CSVs (3 folds × 4 CSVs each).",
        description="Build LODO (Leave-One-Domain-Out) split CSVs (3 folds × 4 CSVs each).",
    )
    p.add_argument("--holdout", choices=list(SOURCES) + ["all"], default="all",
                   help="Held-out source(s). 'all' builds all 3 folds.")
    p.add_argument("--out-dir", default="data/splits")
    p.add_argument("--seed", type=int, default=42)

    # splits-only (back-compat for build_manifests.py --splits-only)
    p = sub.add_parser("splits-only",
                        help="Build the legacy per-source splits (back-compat).")
    p.add_argument("--dataset", choices=list(SOURCES) + ["all"], default="all")

    return parser


DISPATCH = {
    "manifests": _cmd_manifests,
    "preprocess": _cmd_preprocess,
    "segmentation": _cmd_segmentation,
    "splits": _cmd_splits,
    "splits-only": _cmd_splits_only,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return DISPATCH[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())