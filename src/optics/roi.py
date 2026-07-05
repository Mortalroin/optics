"""ROI generation helpers."""

from __future__ import annotations

import numpy as np

from .calibration import normalize_cube


def fixed_roi_mask(
    shape: tuple[int, int] | tuple[int, int, int],
    x: int,
    y: int,
    width: int,
    height: int,
) -> np.ndarray:
    """Create a rectangular ROI mask."""

    h, w = int(shape[0]), int(shape[1])
    mask = np.zeros((h, w), dtype=bool)
    x0 = max(0, int(x))
    y0 = max(0, int(y))
    x1 = min(w, x0 + max(0, int(width)))
    y1 = min(h, y0 + max(0, int(height)))
    mask[y0:y1, x0:x1] = True
    return mask


def threshold_roi_mask(
    cube: np.ndarray,
    *,
    channel: int | None = None,
    threshold: float = 0.08,
    invert: bool = False,
) -> np.ndarray:
    """Segment a simple sample ROI from a clean background."""

    norm = normalize_cube(cube)
    image = norm.mean(axis=-1) if channel is None else norm[..., int(channel)]
    mask = image < threshold if invert else image > threshold
    return remove_border(mask)


def remove_border(mask: np.ndarray, border: int = 2) -> np.ndarray:
    """Drop edge pixels that are commonly unstable in bottle images."""

    out = np.asarray(mask, dtype=bool).copy()
    if border <= 0:
        return out
    out[:border, :] = False
    out[-border:, :] = False
    out[:, :border] = False
    out[:, -border:] = False
    return out


def reject_highlights(
    cube: np.ndarray,
    mask: np.ndarray,
    *,
    percentile: float = 99.0,
) -> np.ndarray:
    """Remove over-bright pixels inside an ROI."""

    brightness = np.asarray(cube, dtype=np.float32).mean(axis=-1)
    masked_values = brightness[np.asarray(mask, dtype=bool)]
    if masked_values.size == 0:
        return np.asarray(mask, dtype=bool)
    limit = float(np.nanpercentile(masked_values, percentile))
    return np.asarray(mask, dtype=bool) & (brightness <= limit)

