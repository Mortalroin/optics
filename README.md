# PET multispectral aging detection

This project implements the Week 4 plan for low-cost PET bottle yellowing
and aging detection with six-channel 400-800 nm multispectral data.

It supports two early workflows:

1. Extract calibrated features from multispectral image cubes.
2. Train classification and regression baselines from a feature CSV.

Core tasks:

- Aging-grade classification: G0-G5 or coarse aging classes.
- Aging-index regression: YI, deltaE, haze, FTIR index.
- Baselines: logistic regression, SVM, random forest, KNN, PLSR, SVR,
  gradient boosting, MLP, and optional XGBoost.
- Extendable feature sets: spectral statistics, yellowing ratios, color-like
  features, haze/texture features, and optional polarization features.

## Project layout

```text
src/optics/
  calibration.py    White/dark correction for reflectance and transmittance
  roi.py            Fixed ROI and simple threshold masks
  features.py       Spectral, yellowing, color, texture, haze, polarization features
  labels.py         Aging labels and aging-score helpers
  models.py         Classification/regression baselines and metrics
  cli.py            Command line entry point
tests/
  test_core.py      Lightweight tests for labels, calibration, and features
```

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

If you only need feature extraction, `numpy`, `pandas`, and `Pillow` are enough.
Training requires `scikit-learn`.

## Data formats

### Feature CSV

The training command expects one row per sample. Feature columns are numeric.
Label columns are configured by CLI flags.

Required for classification:

```text
sample_id,age_hours,grade,T450_mean,T500_mean,...,YI,deltaE,haze
```

Required for regression:

```text
YI,deltaE,haze
```

### Image manifest CSV

Use this when you have six-channel cubes saved as `.npy` or `.npz`.

```text
sample_id,cube_path,white_path,dark_path,mode,roi_x,roi_y,roi_w,roi_h,grade,YI,deltaE,haze
S001,data/raw/S001.npy,data/raw/white.npy,data/raw/dark.npy,transmittance,30,20,180,160,G0,1.2,0.0,0.8
```

Expected cube shape is `H x W x 6`, with channels:

```text
450, 500, 550, 600, 650, 750 nm
```

## Commands

On Windows PowerShell, either activate the virtual environment first:

```powershell
.\.venv\Scripts\Activate.ps1
pet-aging --help
```

Or call the generated executable directly without activation:

```powershell
.\.venv\Scripts\pet-aging.exe --help
```

Create a synthetic feature table for checking the pipeline:

```powershell
pet-aging make-demo-data --output data/demo_features.csv --samples 180
```

Train all configured baselines:

```powershell
pet-aging train `
  --features data/demo_features.csv `
  --output runs/demo `
  --class-label grade `
  --regression-targets YI deltaE haze
```

Extract features from image cubes:

```powershell
pet-aging extract-features `
  --manifest data/manifest.csv `
  --output data/features.csv
```

## Suggested experiment sequence

1. Prepare transparent PET sheets and aging groups: 0, 24, 48, 96, 168, 336 h.
2. Measure YI, deltaE, haze, and optionally FTIR index.
3. Capture six-channel reflectance and transmittance cubes.
4. Apply white/dark correction and ROI extraction.
5. Extract spectral and yellowing features.
6. Train SVM, random forest, and XGBoost classification baselines.
7. Train PLSR, SVR, and tree regressors for YI, deltaE, and haze.
8. Add texture/haze and polarization features for the enhanced stage.
