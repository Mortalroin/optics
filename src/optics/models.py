"""Training utilities for classification and regression baselines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import joblib
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from sklearn.metrics import mean_absolute_error, mean_squared_error, precision_score
    from sklearn.metrics import r2_score, recall_score
    from sklearn.model_selection import train_test_split
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.svm import SVC, SVR
except ModuleNotFoundError as exc:  # pragma: no cover
    _SKLEARN_IMPORT_ERROR = exc
else:
    _SKLEARN_IMPORT_ERROR = None


def require_sklearn() -> None:
    if _SKLEARN_IMPORT_ERROR is not None:
        raise RuntimeError(
            "Training requires scikit-learn and joblib. Install requirements.txt first."
        ) from _SKLEARN_IMPORT_ERROR


def numeric_feature_columns(
    frame: pd.DataFrame,
    *,
    exclude: set[str],
) -> list[str]:
    """Select numeric feature columns while excluding labels and identifiers."""

    cols: list[str] = []
    for col in frame.columns:
        if col in exclude:
            continue
        if pd.api.types.is_numeric_dtype(frame[col]):
            cols.append(col)
    if not cols:
        raise ValueError("No numeric feature columns found")
    return cols


def _pipeline(model: Any, *, scale: bool = True) -> Any:
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def classification_models(random_state: int = 42) -> dict[str, Any]:
    require_sklearn()
    models: dict[str, Any] = {
        "logistic_regression": _pipeline(
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state)
        ),
        "svm_rbf": _pipeline(SVC(kernel="rbf", C=5.0, gamma="scale", class_weight="balanced")),
        "random_forest": _pipeline(
            RandomForestClassifier(
                n_estimators=300,
                random_state=random_state,
                class_weight="balanced",
                min_samples_leaf=2,
            ),
            scale=False,
        ),
        "knn": _pipeline(KNeighborsClassifier(n_neighbors=5)),
        "mlp": _pipeline(
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=1200,
                random_state=random_state,
                early_stopping=True,
            )
        ),
    }
    try:
        from xgboost import XGBClassifier
    except ModuleNotFoundError:
        return models
    models["xgboost"] = _pipeline(
        XGBClassifier(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=random_state,
        ),
        scale=False,
    )
    return models


def regression_models(random_state: int = 42, n_targets: int = 1) -> dict[str, Any]:
    require_sklearn()
    models: dict[str, Any] = {
        "ridge": _pipeline(Ridge(alpha=1.0)),
        "plsr": _pipeline(PLSRegression(n_components=3)),
        "svr": _pipeline(MultiOutputRegressor(SVR(kernel="rbf", C=10.0, gamma="scale"))),
        "random_forest": _pipeline(
            RandomForestRegressor(
                n_estimators=300,
                random_state=random_state,
                min_samples_leaf=2,
            ),
            scale=False,
        ),
        "gradient_boosting": _pipeline(
            MultiOutputRegressor(
                GradientBoostingRegressor(random_state=random_state, learning_rate=0.05)
            ),
            scale=False,
        ),
        "mlp": _pipeline(
            MLPRegressor(
                hidden_layer_sizes=(96, 48),
                max_iter=1500,
                random_state=random_state,
                early_stopping=True,
            )
        ),
    }
    try:
        from xgboost import XGBRegressor
    except ModuleNotFoundError:
        return models
    xgb = XGBRegressor(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=random_state,
    )
    models["xgboost"] = _pipeline(MultiOutputRegressor(xgb), scale=False)
    return models


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    require_sklearn()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: list[str],
) -> dict[str, Any]:
    require_sklearn()
    metrics: dict[str, Any] = {}
    for idx, name in enumerate(target_names):
        yt = y_true[:, idx]
        yp = y_pred[:, idx]
        metrics[name] = {
            "r2": float(r2_score(yt, yp)),
            "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
            "mae": float(mean_absolute_error(yt, yp)),
            "pearson_r": float(np.corrcoef(yt, yp)[0, 1]) if len(yt) > 1 else float("nan"),
        }
    return metrics


def train_classification(
    frame: pd.DataFrame,
    *,
    label_col: str,
    output_dir: str | Path,
    feature_cols: list[str] | None = None,
    random_state: int = 42,
    test_size: float = 0.25,
) -> dict[str, Any]:
    require_sklearn()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if feature_cols is None:
        feature_cols = numeric_feature_columns(frame, exclude={label_col})
    X = frame[feature_cols]
    y_raw = frame[label_col].astype(str)

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)
    stratify = y if len(np.unique(y)) > 1 and min(np.bincount(y)) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    report: dict[str, Any] = {
        "task": "classification",
        "label_col": label_col,
        "features": feature_cols,
        "classes": encoder.classes_.tolist(),
        "models": {},
    }
    for name, model in classification_models(random_state=random_state).items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        report["models"][name] = classification_metrics(y_test, pred)
        joblib.dump(model, output_dir / f"classifier_{name}.joblib")
    joblib.dump(encoder, output_dir / "label_encoder.joblib")
    return report


def train_regression(
    frame: pd.DataFrame,
    *,
    target_cols: list[str],
    output_dir: str | Path,
    feature_cols: list[str] | None = None,
    random_state: int = 42,
    test_size: float = 0.25,
) -> dict[str, Any]:
    require_sklearn()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if feature_cols is None:
        feature_cols = numeric_feature_columns(frame, exclude=set(target_cols))
    X = frame[feature_cols]
    y = frame[target_cols].astype(float).to_numpy()
    if y.ndim == 1:
        y = y[:, None]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    report: dict[str, Any] = {
        "task": "regression",
        "target_cols": target_cols,
        "features": feature_cols,
        "models": {},
    }
    for name, model in regression_models(random_state=random_state, n_targets=y.shape[1]).items():
        model.fit(X_train, y_train)
        pred = np.asarray(model.predict(X_test))
        if pred.ndim == 1:
            pred = pred[:, None]
        report["models"][name] = regression_metrics(y_test, pred, target_cols)
        joblib.dump(model, output_dir / f"regressor_{name}.joblib")
    return report
