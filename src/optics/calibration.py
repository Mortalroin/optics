"""White/dark correction for multispectral image cubes."""

from __future__ import annotations

import numpy as np


def _as_float_array(value: np.ndarray | float) -> np.ndarray:
    return np.asarray(value, dtype=np.float32)


def white_dark_correct(
    sample: np.ndarray,
    dark: np.ndarray | float,
    reference: np.ndarray | float,
    *,
    eps: float = 1e-6,
    clip: bool = True,
) -> np.ndarray:
    """Apply white/dark correction to reflectance or transmittance data.

    The same equation is used for reflectance and transmittance:

    corrected = (sample - dark) / (reference - dark)

    For reflectance, `reference` is the white board image. For transmittance,
    it is the no-sample backlight reference image.
    """

    sample_f = _as_float_array(sample)
    dark_f = _as_float_array(dark)
    ref_f = _as_float_array(reference)
    denom = np.where(np.abs(ref_f - dark_f) < eps, eps, ref_f - dark_f)
    corrected = (sample_f - dark_f) / denom
    if clip:
        corrected = np.clip(corrected, 0.0, 1.5)
    return corrected.astype(np.float32)


def normalize_cube(cube: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
    """Normalize each channel to [0, 1] for mask generation or display."""

    arr = _as_float_array(cube)
    if arr.ndim != 3:
        raise ValueError(f"Expected H x W x C cube, got shape {arr.shape}")
    out = np.empty_like(arr, dtype=np.float32)
    for channel in range(arr.shape[-1]):
        plane = arr[..., channel]
        lo = float(np.nanpercentile(plane, 1))
        hi = float(np.nanpercentile(plane, 99))
        out[..., channel] = np.clip((plane - lo) / max(hi - lo, eps), 0, 1)
    return out

