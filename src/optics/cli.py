"""Command line interface for the PET aging detection project."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .calibration import white_dark_correct
from .config import CHANNEL_WAVELENGTHS
from .features import extract_features
from .io import ensure_parent, load_cube, read_csv, write_json
from .labels import aging_score, grade_from_hours
from .models import train_classification, train_regression
from .roi import fixed_roi_mask, reject_highlights, threshold_roi_mask


def cmd_make_demo_data(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    rows = []
    aging_hours = np.array([0, 24, 48, 96, 168, 336], dtype=float)
    for idx in range(args.samples):
        hours = float(rng.choice(aging_hours))
        severity = hours / aging_hours.max()
        blue_loss = 0.30 * severity + rng.normal(0, 0.02)
        red_gain = 0.16 * severity + rng.normal(0, 0.02)
        base = 0.72 + rng.normal(0, 0.03)
        means = {
            450: base - blue_loss,
            500: base - 0.18 * severity,
            550: base - 0.08 * severity,
            600: base + 0.04 * severity,
            650: base + red_gain,
            750: base + 0.08 * severity,
        }
        row = {
            "sample_id": f"S{idx + 1:04d}",
            "age_hours": hours,
            "grade": grade_from_hours(hours),
        }
        for wavelength in CHANNEL_WAVELENGTHS:
            mean = float(np.clip(means[wavelength], 0.05, 1.2))
            row[f"T{wavelength}_mean"] = mean
            row[f"T{wavelength}_std"] = float(abs(rng.normal(0.025 + 0.03 * severity, 0.004)))
        row["T650_over_T450"] = row["T650_mean"] / (row["T450_mean"] + 1e-8)
        row["T450_over_T650"] = row["T450_mean"] / (row["T650_mean"] + 1e-8)
        row["T650_minus_T450_norm"] = (
            (row["T650_mean"] - row["T450_mean"])
            / (row["T650_mean"] + row["T450_mean"] + 1e-8)
        )
        row["roi_entropy"] = float(3.0 + 1.2 * severity + rng.normal(0, 0.15))
        row["edge_sharpness"] = float(0.2 - 0.08 * severity + rng.normal(0, 0.02))
        row["haze_like_score"] = float(1.0 + 2.2 * severity + rng.normal(0, 0.25))
        row["YI"] = float(4 + 38 * severity + rng.normal(0, 2.5))
        row["deltaE"] = float(1 + 28 * severity + rng.normal(0, 2.0))
        row["haze"] = float(0.8 + 22 * severity + rng.normal(0, 1.5))
        rows.append(row)

    output = ensure_parent(args.output)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Wrote demo data: {output}")


def _manifest_roi(row: pd.Series, cube: np.ndarray) -> np.ndarray:
    roi_cols = {"roi_x", "roi_y", "roi_w", "roi_h"}
    if roi_cols.issubset(set(row.index)) and not row[list(roi_cols)].isna().any():
        return fixed_roi_mask(
            cube.shape,
            int(row["roi_x"]),
            int(row["roi_y"]),
            int(row["roi_w"]),
            int(row["roi_h"]),
        )
    return threshold_roi_mask(cube)


def cmd_extract_features(args: argparse.Namespace) -> None:
    manifest = read_csv(args.manifest)
    rows = []
    for _, row in manifest.iterrows():
        cube = load_cube(row["cube_path"])
        dark = load_cube(row["dark_path"]) if pd.notna(row.get("dark_path")) else 0.0
        reference_col = "white_path" if pd.notna(row.get("white_path")) else "reference_path"
        reference = load_cube(row[reference_col]) if reference_col in row and pd.notna(row[reference_col]) else 1.0
        corrected = white_dark_correct(cube, dark=dark, reference=reference)
        mask = _manifest_roi(row, corrected)
        if args.reject_highlights:
            mask = reject_highlights(corrected, mask)
        prefix = "R" if str(row.get("mode", "")).lower().startswith("reflect") else "T"
        feats = extract_features(corrected, mask=mask, prefix=prefix)
        out = {"sample_id": row.get("sample_id", "")}
        for col in manifest.columns:
            if col not in {"cube_path", "white_path", "reference_path", "dark_path"}:
                out[col] = row[col]
        out.update(feats)
        rows.append(out)

    output = ensure_parent(args.output)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Wrote features: {output}")


def cmd_train(args: argparse.Namespace) -> None:
    frame = read_csv(args.features)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    id_cols = {"sample_id", "mode", "grade", "age_hours"}
    exclude = set(args.exclude_columns or []) | id_cols
    exclude.add(args.class_label)
    exclude.update(args.regression_targets or [])
    feature_cols = [
        c
        for c in frame.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(frame[c])
    ]
    if args.include_score and {"YI", "deltaE", "haze"}.issubset(frame.columns):
        frame["aging_score"] = aging_score(frame, ("YI", "deltaE", "haze"))

    reports = {}
    if args.class_label:
        reports["classification"] = train_classification(
            frame,
            label_col=args.class_label,
            output_dir=output,
            feature_cols=feature_cols,
            random_state=args.seed,
        )
    if args.regression_targets:
        targets = [target for target in args.regression_targets if target in frame.columns]
        if targets:
            reports["regression"] = train_regression(
                frame,
                target_cols=targets,
                output_dir=output,
                feature_cols=feature_cols,
                random_state=args.seed,
            )
    write_json(reports, output / "metrics.json")
    print(f"Wrote training report: {output / 'metrics.json'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PET multispectral aging detection")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("make-demo-data", help="Create a synthetic feature CSV")
    demo.add_argument("--output", required=True)
    demo.add_argument("--samples", type=int, default=180)
    demo.add_argument("--seed", type=int, default=42)
    demo.set_defaults(func=cmd_make_demo_data)

    extract = sub.add_parser("extract-features", help="Extract features from image cubes")
    extract.add_argument("--manifest", required=True)
    extract.add_argument("--output", required=True)
    extract.add_argument("--reject-highlights", action="store_true")
    extract.set_defaults(func=cmd_extract_features)

    train = sub.add_parser("train", help="Train baseline models")
    train.add_argument("--features", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--class-label", default="grade")
    train.add_argument("--regression-targets", nargs="*", default=["YI", "deltaE", "haze"])
    train.add_argument("--exclude-columns", nargs="*", default=[])
    train.add_argument("--include-score", action="store_true")
    train.add_argument("--seed", type=int, default=42)
    train.set_defaults(func=cmd_train)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

