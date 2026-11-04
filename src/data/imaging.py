"""Neutral retina crop + resize, perceptual fingerprints, and the *online* preprocessing ops.

What the OLD pipeline did (read from ``src/preprocessing/*`` and ``src/data/_01_preprocess.py``
before they were archived) -- reported here because this module replaces it:

    1. border crop   (grey > 0.08*255, open/close 5x5, largest contour bbox)
    2. pad to square (centred, black) and resize to 384x384 with INTER_AREA
    3. Ben Graham    (4*img - 4*GaussianBlur(sigma = W/10) + 128)      <- BAKED IN
    4. CLAHE         (green channel only, clip 2.0, 8x8 tiles)         <- BAKED IN
    5. circular mask (disc inscribed in the square, margin 2 px)       <- BAKED IN
    6. (anisotropic filter: off by default)
    then PNG on disk, ImageNet mean/std normalisation at load time.

The NEW pipeline bakes in only steps 1-2 ("neutral": crop + resize). Steps 3-5 are
online flags (``preprocess_mode``) so changing them never needs re-preprocessing:

    none              -> pixels exactly as cached
    ben_graham        -> step 3 + step 5
    clahe             -> step 4 only
    ben_graham_clahe  -> steps 3 + 4 + 5  (== the OLD baked-in pipeline)
"""
from __future__ import annotations

import cv2
import numpy as np

PREPROCESS_MODES = ("none", "ben_graham", "clahe", "ben_graham_clahe")


# --------------------------------------------------------------------------- #
# crop / resize (neutral)
# --------------------------------------------------------------------------- #
def detect_retina_bbox(img: np.ndarray, thresh_ratio: float = 0.08) -> tuple[int, int, int, int]:
    """(x, y, w, h) of the retina disc. Falls back to the full image if detection fails.

    Logic is a faithful port of the old ``detect_retina_bbox`` (BGR or RGB input are
    equivalent here because the grey conversion is only used for thresholding).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h_img, w_img = gray.shape[:2]
    thr = max(1, int(thresh_ratio * 255))
    _, mask = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0, 0, w_img, h_img
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if w < 0.1 * w_img or h < 0.1 * h_img:
        return 0, 0, w_img, h_img
    return int(x), int(y), int(w), int(h)


def _pad_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(h, w)
    canvas = np.zeros((s, s) + img.shape[2:], dtype=img.dtype)
    y0, x0 = (s - h) // 2, (s - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = img
    return canvas


def crop_square_resize(img: np.ndarray, size: int = 384, thresh_ratio: float = 0.08,
                       square_mode: str = "pad", bbox: tuple[int, int, int, int] | None = None,
                       interpolation: int = cv2.INTER_AREA) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crop to the retina bbox, make square, resize to ``size``.

    ``bbox`` may be passed in (computed on the *image*) so the identical geometry can be
    applied to segmentation masks. ``square_mode``: "pad" (keep aspect, black bars - the old
    behaviour) or "stretch".
    """
    if bbox is None:
        bbox = detect_retina_bbox(img, thresh_ratio)
    x, y, w, h = bbox
    out = img[y:y + h, x:x + w]
    if square_mode == "pad":
        out = _pad_square(out)
    elif square_mode != "stretch":
        raise ValueError(f"square_mode must be 'pad' or 'stretch', got {square_mode!r}")
    out = cv2.resize(out, (size, size), interpolation=interpolation)
    return out, bbox


# --------------------------------------------------------------------------- #
# perceptual fingerprint (256 bit)
# --------------------------------------------------------------------------- #
def _disc_mask(size: int, margin: int = 2) -> np.ndarray:
    m = np.zeros((size, size), np.uint8)
    cv2.circle(m, (size // 2, size // 2), size // 2 - margin, 1, thickness=-1)
    return m


_HASH_SIDE = 64
_HASH_LOW = 16


def phash256(img_rgb: np.ndarray) -> np.ndarray:
    """32-byte (256-bit) DCT fingerprint of a (square, cropped) fundus image.

    A plain whole-image pHash is a weak fingerprint for fundus photos (every image is a
    bright disc on black), so the image is first reduced to local-contrast structure:
    green channel -> subtract a heavy Gaussian blur -> zero outside the retina disc ->
    64x64 -> DCT -> keep the 16x16 lowest-frequency block -> threshold at its median.
    NOT invariant to rotation/flip (documented limitation). Returns uint8[32].
    """
    g = img_rgb[..., 1].astype(np.float32)
    s = g.shape[0]
    g = g - cv2.GaussianBlur(g, (0, 0), max(s / 30.0, 1.0))
    g = g * _disc_mask(s)
    g = cv2.resize(g, (_HASH_SIDE, _HASH_SIDE), interpolation=cv2.INTER_AREA)
    d = cv2.dct(g)[:_HASH_LOW, :_HASH_LOW].reshape(-1)
    bits = (d > np.median(d[1:])).astype(np.uint8)          # 256 bits (DC included)
    return np.packbits(bits)


def unpack_hash_bits(packed: np.ndarray) -> np.ndarray:
    """uint8[M, 32] -> uint8[M, 256] bits."""
    return np.unpackbits(packed, axis=1)


# --------------------------------------------------------------------------- #
# online preprocessing (CPU, uint8 RGB in -> uint8 RGB out); used by the loader
# --------------------------------------------------------------------------- #
def ben_graham_rgb(img: np.ndarray, sigma_fraction: float = 10.0, alpha: float = 4.0,
                   beta: float = -4.0, gamma: float = 128.0) -> np.ndarray:
    f = img.astype(np.float32)
    sigma = max(f.shape[1] / sigma_fraction, 1.0)
    blurred = cv2.GaussianBlur(f, (0, 0), sigma)
    out = cv2.addWeighted(f, alpha, blurred, beta, gamma)
    return np.clip(out, 0, 255).astype(np.uint8)


def clahe_green_rgb(img: np.ndarray, clip_limit: float = 2.0, tiles: int = 8) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles))
    out = img.copy()
    out[..., 1] = clahe.apply(np.ascontiguousarray(img[..., 1]))
    return out


def circular_mask_rgb(img: np.ndarray, margin: int = 2) -> np.ndarray:
    return img * _disc_mask(img.shape[0], margin)[..., None]


def apply_preprocess_mode(img_rgb: np.ndarray, mode: str) -> np.ndarray:
    """Apply an online preprocessing mode to ONE uint8 RGB image (H, W, 3)."""
    if mode == "none":
        return img_rgb
    if mode == "ben_graham":
        return circular_mask_rgb(ben_graham_rgb(img_rgb))
    if mode == "clahe":
        return clahe_green_rgb(img_rgb)
    if mode == "ben_graham_clahe":
        return circular_mask_rgb(clahe_green_rgb(ben_graham_rgb(img_rgb)))
    raise ValueError(f"preprocess_mode must be one of {PREPROCESS_MODES}, got {mode!r}")

