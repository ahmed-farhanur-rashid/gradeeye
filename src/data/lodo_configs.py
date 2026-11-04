"""
LODO config generator — emits configs split by axis (data × model).

Library code (no CLI): `build_model_config(arch)`, `build_lodo_config(holdout)`,
and `main()`.

CLI usage:
    python -m src.data.lodo_configs
    python -m src.data.lodo_configs --archs convnext_tiny --holdouts aptos

Outputs two subdirectories under `--out-dir` (default `configs/`):

    configs/models/<arch>.yaml       (5 files) — what the model is
    configs/lodo/<holdout>.yaml      (3 files) — which source is held out

The Cartesian product `(arch, holdout) → 15 training runs` is constructed
at *invocation time* by `src.train.merge_configs(model_yaml, lodo_yaml)`,
not at generation time. This split keeps the two axes orthogonal: tuning
the training schedule (model axis) doesn't require editing 15 files,
and adding a new holdout (e.g. a 4th dataset) only requires writing one
yaml and one manifest.

Each model config shares the same two-phase schedule (phase1_frozen head
warmup + phase2_full_training). Per-architecture overrides (batch_size,
head_lr, head_hidden_dim, etc.) live in `PER_ARCH_OVERRIDES` below and
come from manual tuning during the cleanup plan's Phase 1.

Legacy monolithic configs (`lodo_<holdout>_<arch>.yaml`) are no longer
generated. If you have hand-tuned ones on disk, see the README migration
note — `src.train` still accepts them via the `--config` back-compat shim
(deep-merged as-is).
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import yaml

from src.models.backbone import ARCH_REGISTRY


SOURCES = ("eyepacs", "aptos", "messidor2")

# Per-architecture tuning overrides. Default values come from the LODO
# ConvNeXt-Tiny config that was validated end-to-end in Phase 1.
PER_ARCH_OVERRIDES: dict[str, dict] = {
    "convnext_tiny": {},
    "convnext_small": {
        "model": {"head_hidden_dim": 512, "dropout": 0.5},
    },
    "deit3_small_patch16_384": {
        "model": {"head_hidden_dim": 384, "dropout": 0.3},
        "phase2_full_training": {"batch_size": 16, "head_lr": 5e-5, "backbone_lr": 5e-6},
    },
    "maxvit_tiny_tf_384": {
        "model": {"head_hidden_dim": 512, "dropout": 0.4},
        "phase2_full_training": {"batch_size": 16},
    },
    "swinv2_base_window12to24_192to384": {
        "model": {"head_hidden_dim": 512, "dropout": 0.4},
        "phase2_full_training": {"batch_size": 12, "head_lr": 5e-5, "backbone_lr": 5e-6},
    },
}

PHASE1_DEFAULTS = {
    "freeze_backbone": True,
    "aug_strength": "light",
    "batch_size": 64,
    "num_epochs": 5,
    "head_lr": 0.001,
    "warmup_epochs": 1,
    "scheduler": "cosine",
    "img_size": 384,
    "use_sqrt_sampler": False,
}

PHASE2_DEFAULTS = {
    "freeze_backbone": False,
    "aug_strength": "light",
    "batch_size": 24,
    "num_epochs": 20,
    "head_lr": 0.000122,
    "backbone_lr": 1.22e-05,
    "weight_decay": 0.01,
    "warmup_epochs": 2,
    "scheduler": "cosine",
    "min_epochs": 8,
    "overfitting_patience": 5,
    "img_size": 384,
    "use_sqrt_sampler": True,
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def build_model_config(arch: str, *, in_chans: int = 3) -> dict:
    """Build the model-axis config dict for one architecture.

    Contains everything about the model itself + the training schedule
    (which differs by arch for batch_size / lr reasons). Does NOT contain
    anything source-specific — manifest paths are injected at merge time.
    """
    if arch not in ARCH_REGISTRY:
        raise ValueError(
            f"Unknown arch {arch!r}. Registered: {list(ARCH_REGISTRY)}. "
            f"Add an entry to src/models/backbone.py:ARCH_REGISTRY first."
        )

    overrides = PER_ARCH_OVERRIDES.get(arch, {})

    phase1 = _deep_merge(dict(PHASE1_DEFAULTS), overrides.get("phase1_frozen", {}))
    phase2 = _deep_merge(dict(PHASE2_DEFAULTS), overrides.get("phase2_full_training", {}))

    config = {
        "arch": arch,
        "checkpoint_dir": "saved/checkpoints",
        "log_dir": "saved/logs",
        "ema_decay": 0.999,
        "loss_type": "corn",
        "use_class_weighting": True,
        "use_mixup": True,
        "model": {
            "arch": arch,
            "pretrained": True,
            "use_cbam": True,
            "cbam_num_stages": 2,
            "num_thresholds": 4,
            "head_hidden_dim": 512,
            "dropout": 0.4,
            "channels_last": ARCH_REGISTRY[arch].channels_last,
            "in_chans": in_chans,
            "img_size": 384,
        },
        "phases": {
            "phase1_frozen": phase1,
            "phase2_full_training": phase2,
        },
    }
    config["model"] = _deep_merge(config["model"], overrides.get("model", {}))
    return config


def build_lodo_config(holdout: str) -> dict:
    """Build the LODO-axis config dict for one holdout source.

    Contains only the holdout identity + manifest paths. The training
    schedule and model config come from the model-axis yaml at merge time.
    """
    if holdout not in SOURCES:
        raise ValueError(
            f"Unknown holdout source {holdout!r}. Valid: {list(SOURCES)}."
        )
    return {
        "holdout_source": holdout,
        "manifest_train": f"data/splits/lodo_{holdout}_train.csv",
        "manifest_val": f"data/splits/lodo_{holdout}_val.csv",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--out-dir", default="configs",
                        help="Root output dir; model yamls go in <out>/models/, "
                             "LODO yamls go in <out>/lodo/.")
    parser.add_argument("--archs", nargs="+", default=list(ARCH_REGISTRY.keys()),
                        choices=list(ARCH_REGISTRY.keys()))
    parser.add_argument("--holdouts", nargs="+", default=list(SOURCES), choices=list(SOURCES))
    parser.add_argument("--in-chans", type=int, default=3)
    args = parser.parse_args(argv)

    models_dir = os.path.join(args.out_dir, "models")
    lodo_dir = os.path.join(args.out_dir, "lodo")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(lodo_dir, exist_ok=True)

    n_model, n_lodo = 0, 0
    for arch in args.archs:
        cfg = build_model_config(arch, in_chans=args.in_chans)
        path = os.path.join(models_dir, f"{arch}.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)
        print(f"Wrote {path}")
        n_model += 1

    for holdout in args.holdouts:
        cfg = build_lodo_config(holdout)
        path = os.path.join(lodo_dir, f"{holdout}.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)
        print(f"Wrote {path}")
        n_lodo += 1

    print(f"\nWrote {n_model} model configs ({models_dir}/) "
          f"and {n_lodo} LODO configs ({lodo_dir}/). "
          f"Cartesian product = {n_model * n_lodo} training runs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
