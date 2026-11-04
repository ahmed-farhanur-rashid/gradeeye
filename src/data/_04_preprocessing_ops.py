"""
_04_preprocessing_ops: re-exports the per-stage image preprocessing primitives
so callers can do:

    from src.data._04_preprocessing_ops import (
        crop_pad_resize, color_correction_pipeline, apply_anisotropic_filter,
    )

This is purely a convenience module — the implementations live in
`src/preprocessing/{crop_and_resize,color_correction,anisotropic_filter,normalize}.py`.

Library code only — no argparse / CLI.
"""
from __future__ import annotations

from src.preprocessing.crop_and_resize import crop_pad_resize
from src.preprocessing.color_correction import color_correction_pipeline
from src.preprocessing.anisotropic_filter import apply_anisotropic_filter
from src.preprocessing.normalize import normalize_image

__all__ = [
    "crop_pad_resize",
    "color_correction_pipeline",
    "apply_anisotropic_filter",
    "normalize_image",
]