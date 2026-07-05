"""Aging labels and score helpers."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def grade_from_hours(hours: float) -> str:
    """Map aging duration to the six grades in the experiment plan."""

    if hours <= 0:
        return "G0"
    if hours <= 24:
        return "G1"
    if hours <= 48:
        return "G2"
    if hours <= 96:
        return "G3"
    if hours <= 168:
        return "G4"
    return "G5"


def minmax_normalize(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    lo = values.min()
    hi = values.max()
    if pd.isna(lo) or pd.isna(hi) or abs(float(hi - lo)) < 1e-12:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (values - lo) / (hi - lo)


def aging_score(
    frame: pd.DataFrame,
    columns: Iterable[str] = ("YI", "deltaE", "haze"),
    weights: Iterable[float] | None = None,
) -> pd.Series:
    """Compute the normalized aging score from YI, deltaE, and haze."""

    cols = [c for c in columns if c in frame.columns]
    if not cols:
        raise ValueError("No aging-score columns found in the data frame")
    if weights is None:
        weights_arr = np.full(len(cols), 1.0 / len(cols))
    else:
        weights_arr = np.asarray(list(weights), dtype=float)
        if len(weights_arr) != len(cols):
            raise ValueError("weights length must match available columns")
        weights_arr = weights_arr / weights_arr.sum()

    score = pd.Series(np.zeros(len(frame)), index=frame.index, dtype=float)
    for col, weight in zip(cols, weights_arr):
        score += minmax_normalize(frame[col]) * float(weight)
    return score.clip(0, 1)


def grade_from_score(score: float) -> str:
    """Map a 0-1 aging score to five score-based grades."""

    if score < 0.2:
        return "G0"
    if score < 0.4:
        return "G1"
    if score < 0.6:
        return "G2"
    if score < 0.8:
        return "G3"
    return "G4"

