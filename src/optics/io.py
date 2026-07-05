"""Input/output helpers for cubes, CSV files, and JSON reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image


def load_cube(path: str | Path) -> np.ndarray:
    """Load a multispectral cube from .npy, .npz, or a multi-page image."""

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        cube = np.load(path)
    elif suffix == ".npz":
        data = np.load(path)
        key = "cube" if "cube" in data.files else data.files[0]
        cube = data[key]
    elif suffix in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}:
        cube = np.asarray(Image.open(path))
    else:
        raise ValueError(f"Unsupported cube format: {path}")

    cube = np.asarray(cube, dtype=np.float32)
    if cube.ndim != 3:
        raise ValueError(f"Expected H x W x C cube from {path}, got {cube.shape}")
    return cube


def read_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def write_json(payload: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def ensure_parent(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path

