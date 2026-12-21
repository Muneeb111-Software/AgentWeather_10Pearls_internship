"""Train and evaluate Phase 4 Step 2 linear ML forecasting models on validation only."""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from agentweather.models.config import (
    CIRCULAR_TARGET,
    HORIZON_FEATURE_COLUMNS,
    HORIZONS,
    LINEAR_BASELINE_COMPARISON_PATH,
    LINEAR_MODELS_DIR,
    LINEAR_VALIDATION_BY_HORIZON_PATH,
    LINEAR_VALIDATION_OVERALL_PATH,
    PROBABILITY_TARGET,
    RANDOM_STATE,
    REGRESSION_TARGETS,
    TARGET_COLUMNS_BY_NAME,
    VALIDATION_BASELINE_OVERALL_PATH,
)
from agentweather.models.data_loader import load_train_and_validation_data
from agentweather.models.horizon_dataset import (
    assert_disjoint_origins,
    build_long_horizon_features,
    build_long_horizon_targets,
    build_long_wind_targets_sincos,
    reshape_long_predictions_to_matrix,
)
from agentweather.models.metrics import (
    compute_circular_metrics,
    compute_precipitation_diagnostics,
    compute_probability_metrics,
    compute_regression_metrics,
    reconstruct_wind_direction_deg,
)
from agentweather.models.train_baselines import (
    _extract_future_wind_speed_matrix,
    _extract_target_matrix,
)

RIDGE_ALPHA = 10.0
LOGISTIC_C = 1.0
LOGISTIC_MAX_ITER = 1000


@dataclass(frozen=True)
class LinearModelSpec:
    """Configuration defining one linear forecasting model experiment."""

    target: str
    model_name: str
    model_type: str
    target_transform: str
    inverse_transform: str
    post_processing: str
    clip_min: float | None = None
    clip_max: float | None = None
    class_weight: str | None = None


def get_linear_model_specs() -> list[LinearModelSpec]:
    """Return the ordered list of approved Phase 4 Step 2 linear models."""
    return [
        LinearModelSpec(
            target="us_aqi",
            model_name="ridge_raw",
            model_type="Ridge",
            target_transform="none",
            inverse_transform="none",
            post_processing="clip >= 0.0",
            clip_min=0.0,
        ),
        LinearModelSpec(
            target="us_aqi",
            model_name="ridge_log1p",
            model_type="TransformedTargetRegressor(Ridge)",
            target_transform="log1p",
            inverse_transform="expm1",
            post_processing="clip >= 0.0",
            clip_min=0.0,
        ),
        LinearModelSpec(
            target="temperature_2m",
            model_name="ridge_raw",
            model_type="Ridge",
            target_transform="none",
            inverse_transform="none",
            post_processing="none",
        ),
        LinearModelSpec(
            target="precipitation",
            model_name="ridge_raw",
            model_type="Ridge",
            target_transform="none",
            inverse_transform="none",
            post_processing="clip >= 0.0",
            clip_min=0.0,
        ),
        LinearModelSpec(
            target="precipitation",
            model_name="ridge_log1p",
            model_type="TransformedTargetRegressor(Ridge)",
            target_transform="log1p",
            inverse_transform="expm1",
            post_processing="clip >= 0.0",
            clip_min=0.0,
        ),
        LinearModelSpec(
            target="rain_flag",
            model_name="logistic_regression",
            model_type="LogisticRegression",
            target_transform="none",
            inverse_transform="none",
            post_processing="predict_proba[:, 1]",
            class_weight=None,
        ),
        LinearModelSpec(
            target="rain_flag",
            model_name="logistic_regression_balanced",
            model_type="LogisticRegression",
            target_transform="none",
            inverse_transform="none",
            post_processing="predict_proba[:, 1] (class_weight=balanced experiment)",
            class_weight="balanced",
        ),
        LinearModelSpec(
            target="relative_humidity_2m",
            model_name="ridge_raw",
            model_type="Ridge",
            target_transform="none",
            inverse_transform="none",
            post_processing="clip [0.0, 100.0]",
            clip_min=0.0,
            clip_max=100.0,
        ),
        LinearModelSpec(
            target="uv_index",
            model_name="ridge_raw",
            model_type="Ridge",
            target_transform="none",
            inverse_transform="none",
            post_processing="clip >= 0.0",
            clip_min=0.0,
        ),
        LinearModelSpec(
            target="wind_speed_10m",
            model_name="ridge_raw",
            model_type="Ridge",
            target_transform="none",
            inverse_transform="none",
            post_processing="clip >= 0.0",
            clip_min=0.0,
        ),
        LinearModelSpec(
            target="wind_speed_10m",
            model_name="ridge_log1p",
            model_type="TransformedTargetRegressor(Ridge)",
            target_transform="log1p",
            inverse_transform="expm1",
            post_processing="clip >= 0.0",
            clip_min=0.0,
        ),
        LinearModelSpec(
            target="wind_direction_10m",
            model_name="ridge_sincos",
            model_type="Ridge(multioutput=[sin, cos])",
            target_transform="deg_to_sin_cos",
            inverse_transform="atan2_mod_360",
            post_processing="normalize [0, 360)",
        ),
    ]


def build_estimator(spec: LinearModelSpec) -> Any:
    """Construct a fresh Scikit-learn pipeline for ``spec``."""
    if spec.target == PROBABILITY_TARGET:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=LOGISTIC_C,
                        class_weight=spec.class_weight,
                        max_iter=LOGISTIC_MAX_ITER,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

    base_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=RIDGE_ALPHA, random_state=RANDOM_STATE)),
        ]
    )
    if spec.target_transform == "log1p":
        return TransformedTargetRegressor(
            regressor=base_pipeline,
            func=np.log1p,
            inverse_func=np.expm1,
            check_inverse=False,
        )
    return base_pipeline


def predict_with_postprocessing(
    estimator: Any,
    x_long: pd.DataFrame,
    spec: LinearModelSpec,
    n_origins: int,
) -> np.ndarray:
    """Generate ``(n_origins, 24)`` predictions with exact inverse transform and constraints."""
    if spec.target == PROBABILITY_TARGET:
        raw_probs = estimator.predict_proba(x_long)[:, 1]
        return reshape_long_predictions_to_matrix(raw_probs, n_origins=n_origins)

    if spec.target == CIRCULAR_TARGET:
        sincos_pred = estimator.predict(x_long)
        if sincos_pred.ndim != 2 or sincos_pred.shape[1] != 2:
            raise ValueError(f"Expected (N*24, 2) sin/cos predictions, got {sincos_pred.shape}.")
        angles_deg = reconstruct_wind_direction_deg(sincos_pred[:, 0], sincos_pred[:, 1])
        return reshape_long_predictions_to_matrix(angles_deg, n_origins=n_origins)

    raw_pred = estimator.predict(x_long)
    if spec.clip_min is not None or spec.clip_max is not None:
        raw_pred = np.clip(raw_pred, a_min=spec.clip_min, a_max=spec.clip_max)
    return reshape_long_predictions_to_matrix(raw_pred, n_origins=n_origins)


def _evaluate_linear_predictions(
    spec: LinearModelSpec,
    y_true_mat: np.ndarray,
    y_pred_mat: np.ndarray,
    wind_speed_mat: np.ndarray | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute overall and per-horizon metrics for one linear model."""
    if y_true_mat.shape != y_pred_mat.shape:
        raise ValueError(
            f"Shape mismatch for {spec.target}/{spec.model_name}: {y_true_mat.shape} vs {y_pred_mat.shape}."
        )
    if not np.isfinite(y_pred_mat).all():
        raise ValueError(f"Non-finite predictions in {spec.target}/{spec.model_name}.")

    def _calc(yt: np.ndarray, yp: np.ndarray, ws: np.ndarray | None) -> dict[str, float]:
        if spec.target in REGRESSION_TARGETS:
            m = compute_regression_metrics(yt, yp)
            if spec.target == "precipitation":
                m.update(compute_precipitation_diagnostics(yt, yp))
            return m
        if spec.target == PROBABILITY_TARGET:
            return compute_probability_metrics(yt, yp)
        if spec.target == CIRCULAR_TARGET:
            return compute_circular_metrics(yt, yp, wind_speed=ws)
        raise ValueError(f"Unknown target '{spec.target}'.")

    ws_flat = wind_speed_mat.ravel() if wind_speed_mat is not None else None
    overall_metrics = _calc(y_true_mat.ravel(), y_pred_mat.ravel(), ws_flat)
    overall_row: dict[str, Any] = {
        "target": spec.target,
        "model": spec.model_name,
        "model_type": spec.model_type,
        "target_transform": spec.target_transform,
        "inverse_transform": spec.inverse_transform,
        "post_processing": spec.post_processing,
        "n_origins": y_true_mat.shape[0],
        "n_horizons": y_true_mat.shape[1],
        **overall_metrics,
    }

    horizon_rows: list[dict[str, Any]] = []
    for col_idx, horizon in enumerate(HORIZONS):
        ws_col = wind_speed_mat[:, col_idx] if wind_speed_mat is not None else None
        h_metrics = _calc(y_true_mat[:, col_idx], y_pred_mat[:, col_idx], ws_col)
        horizon_rows.append(
            {
                "target": spec.target,
                "model": spec.model_name,
                "horizon": horizon,
                "horizon_col": f"h{horizon:02d}",
                "n_origins": y_true_mat.shape[0],
                **h_metrics,
            }
        )

    return overall_row, horizon_rows


def _save_model_and_metadata(
    estimator: Any,
    spec: LinearModelSpec,
    models_dir: Path,
    n_train_origins: int,
    n_val_origins: int,
) -> tuple[Path, Path]:
    """Serialize trained model pipeline and companion JSON metadata."""
    target_dir = models_dir / spec.target
    target_dir.mkdir(parents=True, exist_ok=True)

    artifact_path = target_dir / f"{spec.model_name}.joblib"
    metadata_path = target_dir / f"{spec.model_name}_metadata.json"

    joblib.dump(estimator, artifact_path)

    hyperparams: dict[str, Any]
    if spec.target == PROBABILITY_TARGET:
        hyperparams = {
            "C": LOGISTIC_C,
            "class_weight": spec.class_weight,
            "max_iter": LOGISTIC_MAX_ITER,
        }
    else:
        hyperparams = {"alpha": RIDGE_ALPHA}

    metadata = {
        "target": spec.target,
        "model_name": spec.model_name,
        "model_type": spec.model_type,
        "hyperparameters": hyperparams,
        "feature_columns": HORIZON_FEATURE_COLUMNS,
        "n_features": len(HORIZON_FEATURE_COLUMNS),
        "horizon_feature": "horizon (1..24) + target_hour_sin_pkt + target_hour_cos_pkt (Asia/Karachi)",
        "target_transform": spec.target_transform,
        "inverse_transform": spec.inverse_transform,
        "post_processing": spec.post_processing,
        "clip_min": spec.clip_min,
        "clip_max": spec.clip_max,
        "random_state": RANDOM_STATE,
        "n_train_origins": n_train_origins,
        "n_val_origins": n_val_origins,
        "n_train_long_rows": n_train_origins * len(HORIZONS),
        "n_val_long_rows": n_val_origins * len(HORIZONS),
        "artifact_file": artifact_path.name,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return artifact_path, metadata_path


def build_baseline_comparison(
    linear_overall_df: pd.DataFrame,
    baseline_overall_df: pd.DataFrame,
) -> pd.DataFrame:
    """Combine Step 1 baselines and Step 2 linear models for validation comparison."""
    base_sub = baseline_overall_df.copy()
    base_sub["family"] = "baseline"

    lin_sub = linear_overall_df.copy()
    lin_sub["family"] = "linear"

    combined = pd.concat([base_sub, lin_sub], ignore_index=True, sort=False)
    preferred_cols = [
        "target",
        "family",
        "model",
        "model_type",
        "target_transform",
        "n_origins",
        "n_horizons",
        "mae",
        "rmse",
        "r2",
        "wet_mae",
        "dry_mae",
        "brier_score",
        "log_loss",
        "roc_auc",
        "pr_auc",
        "circular_mae_deg",
        "circular_rmse_deg",
        "non_calm_circular_mae_deg",
    ]
    ordered_cols = [c for c in preferred_cols if c in combined.columns]
    extra_cols = [c for c in combined.columns if c not in ordered_cols]
    return combined[ordered_cols + extra_cols]


def train_and_evaluate_linear_models(
    data: dict[str, pd.DataFrame],
    models_dir: Path = LINEAR_MODELS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, list[tuple[Path, Path]]]:
    """Train all Step 2 linear models on Train and evaluate exclusively on Validation."""
    x_train_orig = data["X_train"]
    y_train_orig = data["y_train"]
    x_val_orig = data["X_val"]
    y_val_orig = data["y_val"]
    base_df = data["base_df"]

    assert_disjoint_origins(x_train_orig["origin_time"], x_val_orig["origin_time"])

    x_train_long, train_meta = build_long_horizon_features(x_train_orig)
    x_val_long, val_meta = build_long_horizon_features(x_val_orig)
    assert_disjoint_origins(train_meta["origin_time"], val_meta["origin_time"])

    n_train_origins = len(x_train_orig)
    n_val_origins = len(x_val_orig)
    val_future_ws = _extract_future_wind_speed_matrix(x_val_orig["origin_time"], base_df)

    overall_rows: list[dict[str, Any]] = []
    horizon_rows: list[dict[str, Any]] = []
    saved_artifacts: list[tuple[Path, Path]] = []

    for spec in get_linear_model_specs():
        if spec.target == CIRCULAR_TARGET:
            y_train_target, _ = build_long_wind_targets_sincos(y_train_orig)
        else:
            y_train_target = build_long_horizon_targets(y_train_orig, spec.target)

        estimator = build_estimator(spec)
        estimator.fit(x_train_long, y_train_target)

        y_val_true_mat = _extract_target_matrix(y_val_orig, spec.target)
        y_val_pred_mat = predict_with_postprocessing(
            estimator, x_val_long, spec, n_origins=n_val_origins
        )

        ws_arg = val_future_ws if spec.target == CIRCULAR_TARGET else None
        o_row, h_rows = _evaluate_linear_predictions(
            spec=spec,
            y_true_mat=y_val_true_mat,
            y_pred_mat=y_val_pred_mat,
            wind_speed_mat=ws_arg,
        )
        overall_rows.append(o_row)
        horizon_rows.extend(h_rows)

        artifact_path, metadata_path = _save_model_and_metadata(
            estimator=estimator,
            spec=spec,
            models_dir=models_dir,
            n_train_origins=n_train_origins,
            n_val_origins=n_val_origins,
        )
        saved_artifacts.append((artifact_path, metadata_path))

    return pd.DataFrame(overall_rows), pd.DataFrame(horizon_rows), saved_artifacts


def main() -> int:
    """Execute linear model training, validation evaluation, and report export."""
    try:
        if not VALIDATION_BASELINE_OVERALL_PATH.is_file():
            raise FileNotFoundError(
                f"Missing Step 1 baseline report: {VALIDATION_BASELINE_OVERALL_PATH}"
            )

        data = load_train_and_validation_data()
        overall_df, by_horizon_df, saved_artifacts = train_and_evaluate_linear_models(data)

        baseline_overall_df = pd.read_csv(VALIDATION_BASELINE_OVERALL_PATH)
        comparison_df = build_baseline_comparison(overall_df, baseline_overall_df)

        LINEAR_VALIDATION_OVERALL_PATH.parent.mkdir(parents=True, exist_ok=True)
        overall_df.to_csv(LINEAR_VALIDATION_OVERALL_PATH, index=False)
        by_horizon_df.to_csv(LINEAR_VALIDATION_BY_HORIZON_PATH, index=False)
        comparison_df.to_csv(LINEAR_BASELINE_COMPARISON_PATH, index=False)
    except Exception as exc:
        print(f"Linear model training/evaluation failed: {exc}", file=sys.stderr)
        return 1

    print("Phase 4 Step 2 linear model training & validation evaluation completed.")
    print(f"Train origins: {len(data['X_train'])} -> long rows: {len(data['X_train']) * len(HORIZONS)}")
    print(f"Val origins:   {len(data['X_val'])} -> long rows: {len(data['X_val']) * len(HORIZONS)}")
    print(f"Saved {len(saved_artifacts)} model artifacts + metadata under: {LINEAR_MODELS_DIR}")
    print(f"Overall report:    {LINEAR_VALIDATION_OVERALL_PATH}")
    print(f"By-horizon report: {LINEAR_VALIDATION_BY_HORIZON_PATH}")
    print(f"Comparison report: {LINEAR_BASELINE_COMPARISON_PATH}")
    print("\n=== LINEAR VALIDATION OVERALL METRICS ===")
    print(overall_df.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
