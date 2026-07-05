"""Feature extraction for calibrated multispectral PET images."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from .config import CHANNEL_WAVELENGTHS


def safe_ratio(numerator: np.ndarray | float, denominator: np.ndarray | float) -> float:
    return float(np.asarray(numerator).mean() / (np.asarray(denominator).mean() + 1e-8))


def _channel_name(prefix: str, wavelength: int, stat: str) -> str:
    return f"{prefix}{wavelength}_{stat}"


def _masked_pixels(cube: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    arr = np.asarray(cube, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected H x W x C cube, got shape {arr.shape}")
    if mask is None:
        pixels = arr.reshape(-1, arr.shape[-1])
    else:
        mask_arr = np.asarray(mask, dtype=bool)
        if mask_arr.shape != arr.shape[:2]:
            raise ValueError(f"Mask shape {mask_arr.shape} does not match {arr.shape[:2]}")
        pixels = arr[mask_arr]
    if pixels.size == 0:
        raise ValueError("ROI mask selected no pixels")
    return pixels


def spectral_statistics(
    cube: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    wavelengths: Sequence[int] = CHANNEL_WAVELENGTHS,
    prefix: str = "T",
) -> dict[str, float]:
    """Compute per-channel statistics from an ROI."""

    pixels = _masked_pixels(cube, mask)
    if pixels.shape[-1] != len(wavelengths):
        raise ValueError("Number of wavelengths must match cube channels")

    feats: dict[str, float] = {}
    stats = {
        "mean": np.nanmean,
        "median": np.nanmedian,
        "std": np.nanstd,
        "min": np.nanmin,
        "max": np.nanmax,
    }
    quantiles = {"q25": 25, "q75": 75}
    for idx, wavelength in enumerate(wavelengths):
        values = pixels[:, idx]
        for stat_name, func in stats.items():
            feats[_channel_name(prefix, wavelength, stat_name)] = float(func(values))
        for stat_name, q in quantiles.items():
            feats[_channel_name(prefix, wavelength, stat_name)] = float(
                np.nanpercentile(values, q)
            )
    return feats


def yellowing_features(
    channel_means: Mapping[int, float],
    *,
    prefix: str = "T",
) -> dict[str, float]:
    """Mechanism-guided features for blue attenuation and red/blue change."""

    c = channel_means
    feats = {
        f"{prefix}650_over_{prefix}450": safe_ratio(c[650], c[450]),
        f"{prefix}750_over_{prefix}450": safe_ratio(c[750], c[450]),
        f"{prefix}650_over_{prefix}500": safe_ratio(c[650], c[500]),
        f"{prefix}650_minus_{prefix}450_norm": float(
            (c[650] - c[450]) / (c[650] + c[450] + 1e-8)
        ),
        f"{prefix}750_minus_{prefix}450_norm": float(
            (c[750] - c[450]) / (c[750] + c[450] + 1e-8)
        ),
        f"{prefix}450_over_visible_mid": safe_ratio(
            c[450], np.mean([c[550], c[600], c[650]])
        ),
        f"{prefix}450_over_{prefix}650": safe_ratio(c[450], c[650]),
        f"{prefix}450_over_{prefix}750": safe_ratio(c[450], c[750]),
    }
    return feats


def approximate_lab_features(
    channel_means: Mapping[int, float],
    reference_lab: tuple[float, float, float] | None = None,
) -> dict[str, float]:
    """Approximate Lab-like color features from six visible/NIR channels."""

    b = float(channel_means[450])
    g = float((channel_means[500] + channel_means[550]) / 2)
    r = float((channel_means[600] + channel_means[650]) / 2)
    nir = float(channel_means[750])
    total = r + g + b + 1e-8

    l_star = float(100.0 * np.clip(total / 3.0, 0, 1.5) / 1.5)
    a_star = float(120.0 * (r - g) / total)
    b_star = float(120.0 * (r + g - 2 * b) / total)
    yi_like = float(100.0 * (r + 0.5 * g - b) / total)
    haze_hint = float(max(0.0, 1.0 - (r + g + b) / (3.0 * (nir + 1e-8))))

    feats = {
        "L_star_like": l_star,
        "a_star_like": a_star,
        "b_star_like": b_star,
        "YI_like": yi_like,
        "nir_haze_hint": haze_hint,
    }
    if reference_lab is not None:
        ref_l, ref_a, ref_b = reference_lab
        feats["deltaE_like"] = float(
            np.sqrt((l_star - ref_l) ** 2 + (a_star - ref_a) ** 2 + (b_star - ref_b) ** 2)
        )
    return feats


def texture_haze_features(cube: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float]:
    """Compute lightweight texture and haze-like features from ROI intensity."""

    arr = np.asarray(cube, dtype=np.float32)
    gray = arr[..., : min(5, arr.shape[-1])].mean(axis=-1)
    if mask is not None:
        mask_arr = np.asarray(mask, dtype=bool)
        values = gray[mask_arr]
    else:
        mask_arr = np.ones(gray.shape, dtype=bool)
        values = gray.reshape(-1)
    if values.size == 0:
        raise ValueError("ROI mask selected no pixels")

    gy, gx = np.gradient(gray)
    grad = np.sqrt(gx * gx + gy * gy)
    grad_values = grad[mask_arr]

    hist, _ = np.histogram(values, bins=32, density=False)
    prob = hist.astype(np.float64) / max(hist.sum(), 1)
    entropy = -float(np.sum(prob[prob > 0] * np.log2(prob[prob > 0])))

    centered = gray - float(np.nanmean(values))
    fft = np.fft.rfft2(centered)
    energy = np.abs(fft) ** 2
    if energy.size <= 1:
        high_freq_ratio = 0.0
    else:
        high_freq_ratio = float(energy.ravel()[energy.size // 4 :].sum() / (energy.sum() + 1e-8))

    return {
        "roi_mean_intensity": float(np.nanmean(values)),
        "roi_std_intensity": float(np.nanstd(values)),
        "roi_local_variance": float(np.nanvar(values)),
        "roi_contrast_p95_p5": float(np.nanpercentile(values, 95) - np.nanpercentile(values, 5)),
        "roi_entropy": entropy,
        "edge_sharpness": float(np.nanmean(grad_values)),
        "high_frequency_ratio": high_freq_ratio,
        "haze_like_score": float(1.0 / (np.nanstd(values) + np.nanmean(grad_values) + 1e-6)),
    }


def polarization_features(
    parallel_cube: np.ndarray,
    cross_cube: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    wavelengths: Sequence[int] = CHANNEL_WAVELENGTHS,
) -> dict[str, float]:
    """Features from parallel and cross-polarized acquisitions."""

    par = _masked_pixels(parallel_cube, mask)
    cross = _masked_pixels(cross_cube, mask)
    feats: dict[str, float] = {}
    for idx, wavelength in enumerate(wavelengths):
        p = par[:, idx]
        c = cross[:, idx]
        p_mean = float(np.nanmean(p))
        c_mean = float(np.nanmean(c))
        feats[f"P{wavelength}_parallel_mean"] = p_mean
        feats[f"P{wavelength}_cross_mean"] = c_mean
        feats[f"P{wavelength}_diff_mean"] = float(np.nanmean(p - c))
        feats[f"P{wavelength}_cross_over_parallel"] = safe_ratio(c_mean, p_mean)
        feats[f"P{wavelength}_npd"] = float((p_mean - c_mean) / (p_mean + c_mean + 1e-8))
    return feats


def extract_features(
    cube: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    wavelengths: Sequence[int] = CHANNEL_WAVELENGTHS,
    prefix: str = "T",
    reference_lab: tuple[float, float, float] | None = None,
    parallel_cube: np.ndarray | None = None,
    cross_cube: np.ndarray | None = None,
) -> dict[str, float]:
    """Extract all available sample-level features from one calibrated cube."""

    feats = spectral_statistics(cube, mask, wavelengths=wavelengths, prefix=prefix)
    means = {
        wavelength: feats[_channel_name(prefix, wavelength, "mean")]
        for wavelength in wavelengths
    }
    feats.update(yellowing_features(means, prefix=prefix))
    feats.update(approximate_lab_features(means, reference_lab=reference_lab))
    feats.update(texture_haze_features(cube, mask))
    if parallel_cube is not None and cross_cube is not None:
        feats.update(polarization_features(parallel_cube, cross_cube, mask, wavelengths=wavelengths))
    return feats

