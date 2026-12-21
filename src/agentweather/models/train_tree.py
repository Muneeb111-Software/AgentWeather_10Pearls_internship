"""Train and evaluate Phase 4 Step 3 tree-based forecasting models on validation only."""

import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from agentweather.models.config import (
    CIRCULAR_TARGET,
    HORIZON_FEATURE_COLUMNS,
    HORIZONS,
    LINEAR_VALIDATION_OVERALL_PATH,
    PROBABILITY_TARGET,
    RANDOM_STATE,
    REGRESSION_TARGETS,
    TRAIN_USABLE_ROWS,
    TREE_BASELINE_COMPARISON_PATH,
    TREE_MODELS_DIR,
    TREE_VALIDATION_BY_HORIZON_PATH,
    TREE_VALIDATION_OVERALL_PATH,
    VALIDATION_BASELINE_OVERALL_PATH,
    VALIDATION_ROWS,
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

TREE_HYPERPARAMETERS: dict[str, Any] = {
    "learning_rate": 0.05,
    "max_iter": 150,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 50,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": RANDOM_STATE,
}

HORIZON_ARCHITECTURE_DESC = (
    "Shared horizon-conditioned long format: 91 origin features + numeric horizon (1..24) "
    "+ deterministic Asia/Karachi target_hour_sin_pkt + target_hour_cos_pkt (94 features)"
)


@dataclass(frozen=True)
class TreeModelSpec:
    """Configuration defining one Phase 4 Step 3 tree-based model experiment."""

    target: str
    model_name: str
    model_type: str
    target_transform: str
    inverse_transform: str
    post_processing: str
    clip_min: float | None = None
    clip_max: float | None = None


def get_tree_model_specs() -> list[TreeModelSpec]:
    """Return the ordered list of approved Phase 4 Step 3 tree-based models."""
    return [
        TreeModelSpec(
            target="us_aqi",
            model_name="hist_gbr_raw",
            model_type="HistGradientBoostingRegressor",
            target_transform="none",
            inverse_transform="none",
            post_processing="none",
        ),
        TreeModelSpec(
            target="temperature_2m",
            model_name="hist_gbr_raw",
            model_type="HistGradientBoostingRegressor",
            target_transform="none",
            inverse_transform="none",
            post_processing="none",
        ),
        TreeModelSpec(
            target="precipitation",
            model_name="hist_gbr_raw",
            model_type="HistGradientBoostingRegressor",
            target_transform="none",
            inverse_transform="none",
            post_processing="clip >= 0.0",
            clip_min=0.0,
        ),
        TreeModelSpec(
            target="precipitation",
            model_name="hist_gbr_log1p",
            model_type="TransformedTargetRegressor(HistGradientBoostingRegressor)",
            target_transform="log1p",
            inverse_transform="expm1",
            post_processing="clip >= 0.0",
            clip_min=0.0,
        ),
        TreeModelSpec(
            target="rain_flag",
            model_name="hist_gbc",
            model_type="HistGradientBoostingClassifier",
            target_transform="none",
            inverse_transform="none",
            post_processing="predict_proba[:, pos_class_idx]",
        ),
        TreeModelSpec(
            target="relative_humidity_2m",
            model_name="hist_gbr_raw",
            model_type="HistGradientBoostingRegressor",
            target_transform="none",
            inverse_transform="none",
            post_processing="clip [0.0, 100.0]",
            clip_min=0.0,
            clip_max=100.0,
        ),
        TreeModelSpec(
            target="uv_index",
            model_name="hist_gbr_raw",
            model_type="HistGradientBoostingRegressor",
            target_transform="none",
            inverse_transform="none",
            post_processing="clip >= 0.0",
            clip_min=0.0,
        ),
        TreeModelSpec(
            target="wind_speed_10m",
            model_name="hist_gbr_raw",
            model_type="HistGradientBoostingRegressor",
            target_transform="none",
            inverse_transform="none",
            post_processing="clip >= 0.0",
            clip_min=0.0,
        ),
        TreeModelSpec(
            target="wind_direction_10m",
            model_name="hist_gbr_sincos",
            model_type="2x HistGradientBoostingRegressor (sin, cos)",
            target_transform="deg_to_sin_cos",
            inverse_transform="atan2_mod_360",
            post_processing="normalize [0, 360)",
        ),
    ]


def build_tree_estimator(
    spec: TreeModelSpec,
    hyperparameters: dict[str, Any] | None = None,
) -> Any:
    """Construct fresh Scikit-learn tree estimator(s) for ``spec``."""
    params = dict(TREE_HYPERPARAMETERS)
    if hyperparameters is not None:
        params.update(hyperparameters)

    if spec.target == PROBABILITY_TARGET:
        return HistGradientBoostingClassifier(**params)

    if spec.target == CIRCULAR_TARGET:
        return (
            HistGradientBoostingRegressor(**params),
            HistGradientBoostingRegressor(**params),
        )

    base_regressor = HistGradientBoostingRegressor(**params)
    if spec.target_transform == "log1p":
        return TransformedTargetRegressor(
            regressor=base_regressor,
            func=np.log1p,
            inverse_func=np.expm1,
            check_inverse=False,
        )
    return base_regressor


def extract_positive_class_probabilities(estimator: Any, x_long: pd.DataFrame) -> np.ndarray:
    """Extract P(rain_flag == 1) explicitly using ``estimator.classes_``."""
    classes = np.asarray(estimator.classes_)
    matches = np.where(classes == 1)[0]
    if len(matches) != 1:
        raise ValueError(
            f"Expected unique positive class label 1 in estimator.classes_, got {classes.tolist()}."
        )
    pos_idx = int(matches[0])
    probs = estimator.predict_proba(x_long)[:, pos_idx]
    return np.asarray(probs, dtype=float)


def predict_tree_with_postprocessing(
    estimator: Any,
    x_long: pd.DataFrame,
    spec: TreeModelSpec,
    n_origins: int,
) -> np.ndarray:
    """Generate ``(n_origins, 24)`` predictions with inverse transforms and constraints."""
    if spec.target == PROBABILITY_TARGET:
        raw_probs = extract_positive_class_probabilities(estimator, x_long)
        return reshape_long_predictions_to_matrix(raw_probs, n_origins=n_origins)

    if spec.target == CIRCULAR_TARGET:
        if not isinstance(estimator, tuple) or len(estimator) != 2:
            raise ValueError("Circular wind_direction_10m estimator must be a (sin, cos) tuple.")
        sin_est, cos_est = estimator
        sin_pred = sin_est.predict(x_long)
        cos_pred = cos_est.predict(x_long)
        angles_deg = reconstruct_wind_direction_deg(sin_pred, cos_pred)
        return reshape_long_predictions_to_matrix(angles_deg, n_origins=n_origins)

    raw_pred = estimator.predict(x_long)
    if spec.clip_min is not None or spec.clip_max is not None:
        raw_pred = np.clip(raw_pred, a_min=spec.clip_min, a_max=spec.clip_max)
    return reshape_long_predictions_to_matrix(raw_pred, n_origins=n_origins)


def _evaluate_tree_predictions(
    spec: TreeModelSpec,
    y_true_mat: np.ndarray,
    y_pred_mat: np.ndarray,
    wind_speed_mat: np.ndarray | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute overall and per-horizon metrics for one tree model specification."""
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


def _get_package_versions() -> dict[str, str]:
    """Return runtime library versions for metadata reproducibility."""
    return {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }


def _format_origin_range(origins: pd.Series) -> dict[str, str]:
    """Return ISO-8601 UTC start and end strings for an origin timestamp series."""
    utc_times = pd.to_datetime(origins, utc=True)
    return {
        "start": utc_times.iloc[0].isoformat(),
        "end": utc_times.iloc[-1].isoformat(),
    }


def _build_metadata_dict(
    spec: TreeModelSpec,
    model_name: str,
    model_class: str,
    target_component: str,
    hyperparameters: dict[str, Any],
    artifact_file: str,
    n_train_origins: int,
    n_val_origins: int,
    train_range: dict[str, str],
    val_range: dict[str, str],
    paired_component_artifact: str | None = None,
) -> dict[str, Any]:
    """Build complete companion metadata payload for one saved tree estimator."""
    payload: dict[str, Any] = {
        "target": spec.target,
        "target_component": target_component,
        "model_name": model_name,
        "model_class": model_class,
        "model_parameters": hyperparameters,
        "feature_columns": HORIZON_FEATURE_COLUMNS,
        "n_features": len(HORIZON_FEATURE_COLUMNS),
        "horizon_conditioned_architecture": HORIZON_ARCHITECTURE_DESC,
        "target_transform": spec.target_transform,
        "inverse_transform": spec.inverse_transform,
        "post_processing": spec.post_processing,
        "output_constraints": {
            "clip_min": spec.clip_min,
            "clip_max": spec.clip_max,
        },
        "random_state": hyperparameters["random_state"],
        "n_train_origins": n_train_origins,
        "n_train_long_rows": n_train_origins * len(HORIZONS),
        "n_val_origins": n_val_origins,
        "n_val_long_rows": n_val_origins * len(HORIZONS),
        "train_origin_range_utc": train_range,
        "validation_origin_range_utc": val_range,
        "package_versions": _get_package_versions(),
        "artifact_file": artifact_file,
    }
    if paired_component_artifact is not None:
        payload["paired_component_artifact"] = paired_component_artifact
    return payload


def _save_tree_artifacts(
    estimator: Any,
    spec: TreeModelSpec,
    models_dir: Path,
    hyperparameters: dict[str, Any],
    n_train_origins: int,
    n_val_origins: int,
    train_range: dict[str, str],
    val_range: dict[str, str],
) -> list[tuple[Path, Path]]:
    """Serialize trained tree estimator(s) and companion JSON metadata."""
    target_dir = models_dir / spec.target
    target_dir.mkdir(parents=True, exist_ok=True)
    saved: list[tuple[Path, Path]] = []

    if spec.target == CIRCULAR_TARGET:
        sin_est, cos_est = estimator
        components = [
            ("hist_gbr_sin", sin_est, "sin(theta)", "hist_gbr_cos.joblib"),
            ("hist_gbr_cos", cos_est, "cos(theta)", "hist_gbr_sin.joblib"),
        ]
        for comp_name, comp_est, comp_desc, paired_name in components:
            art_path = target_dir / f"{comp_name}.joblib"
            meta_path = target_dir / f"{comp_name}_metadata.json"
            joblib.dump(comp_est, art_path)
            meta = _build_metadata_dict(
                spec=spec,
                model_name=comp_name,
                model_class="HistGradientBoostingRegressor",
                target_component=comp_desc,
                hyperparameters=hyperparameters,
                artifact_file=art_path.name,
                n_train_origins=n_train_origins,
                n_val_origins=n_val_origins,
                train_range=train_range,
                val_range=val_range,
                paired_component_artifact=paired_name,
            )
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            saved.append((art_path, meta_path))
        return saved

    art_path = target_dir / f"{spec.model_name}.joblib"
    meta_path = target_dir / f"{spec.model_name}_metadata.json"
    joblib.dump(estimator, art_path)

    target_component = "binary_rain_flag" if spec.target == PROBABILITY_TARGET else (
        "log1p(y)" if spec.target_transform == "log1p" else "raw"
    )
    meta = _build_metadata_dict(
        spec=spec,
        model_name=spec.model_name,
        model_class=spec.model_type,
        target_component=target_component,
        hyperparameters=hyperparameters,
        artifact_file=art_path.name,
        n_train_origins=n_train_origins,
        n_val_origins=n_val_origins,
        train_range=train_range,
        val_range=val_range,
    )
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    saved.append((art_path, meta_path))
    return saved


def build_tree_baseline_comparison(
    tree_overall_df: pd.DataFrame,
    linear_overall_df: pd.DataFrame,
    baseline_overall_df: pd.DataFrame,
) -> pd.DataFrame:
    """Combine Step 1 baselines, Step 2 linear models, and Step 3 tree models."""
    base_sub = baseline_overall_df.copy()
    base_sub["family"] = "baseline"

    lin_sub = linear_overall_df.copy()
    lin_sub["family"] = "linear"

    tree_sub = tree_overall_df.copy()
    tree_sub["family"] = "tree"

    combined = pd.concat([base_sub, lin_sub, tree_sub], ignore_index=True, sort=False)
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


def train_and_evaluate_tree_models(
    data: dict[str, pd.DataFrame],
    models_dir: Path = TREE_MODELS_DIR,
    hyperparameters: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[tuple[Path, Path]]]:
    """Train all Step 3 tree models on Train and evaluate exclusively on Validation."""
    x_train_orig = data["X_train"]
    y_train_orig = data["y_train"]
    x_val_orig = data["X_val"]
    y_val_orig = data["y_val"]
    base_df = data["base_df"]

    if not x_train_orig["origin_time"].equals(y_train_orig["origin_time"]):
        raise ValueError("Train features and targets origin_time columns do not align.")
    if not x_val_orig["origin_time"].equals(y_val_orig["origin_time"]):
        raise ValueError("Validation features and targets origin_time columns do not align.")

    assert_disjoint_origins(x_train_orig["origin_time"], x_val_orig["origin_time"])

    x_train_long, train_meta = build_long_horizon_features(x_train_orig)
    x_val_long, val_meta = build_long_horizon_features(x_val_orig)
    assert_disjoint_origins(train_meta["origin_time"], val_meta["origin_time"])

    n_train_origins = len(x_train_orig)
    n_val_origins = len(x_val_orig)
    expected_train_shape = (n_train_origins * len(HORIZONS), len(HORIZON_FEATURE_COLUMNS))
    expected_val_shape = (n_val_origins * len(HORIZONS), len(HORIZON_FEATURE_COLUMNS))
    if x_train_long.shape != expected_train_shape:
        raise ValueError(f"Expected x_train_long shape {expected_train_shape}, got {x_train_long.shape}.")
    if x_val_long.shape != expected_val_shape:
        raise ValueError(f"Expected x_val_long shape {expected_val_shape}, got {x_val_long.shape}.")
    if list(x_train_long.columns) != HORIZON_FEATURE_COLUMNS:
        raise ValueError("x_train_long column ordering does not match HORIZON_FEATURE_COLUMNS.")

    params_used = dict(TREE_HYPERPARAMETERS)
    if hyperparameters is not None:
        params_used.update(hyperparameters)

    train_range = _format_origin_range(x_train_orig["origin_time"])
    val_range = _format_origin_range(x_val_orig["origin_time"])
    val_future_ws = _extract_future_wind_speed_matrix(x_val_orig["origin_time"], base_df)

    overall_rows: list[dict[str, Any]] = []
    horizon_rows: list[dict[str, Any]] = []
    saved_artifacts: list[tuple[Path, Path]] = []

    for spec in get_tree_model_specs():
        estimator = build_tree_estimator(spec, hyperparameters=params_used)

        if spec.target == CIRCULAR_TARGET:
            y_train_sincos, _ = build_long_wind_targets_sincos(y_train_orig)
            sin_est, cos_est = estimator
            sin_est.fit(x_train_long, y_train_sincos[:, 0])
            cos_est.fit(x_train_long, y_train_sincos[:, 1])
        else:
            y_train_target = build_long_horizon_targets(y_train_orig, spec.target)
            estimator.fit(x_train_long, y_train_target)

        y_val_true_mat = _extract_target_matrix(y_val_orig, spec.target)
        y_val_pred_mat = predict_tree_with_postprocessing(
            estimator, x_val_long, spec, n_origins=n_val_origins
        )

        ws_arg = val_future_ws if spec.target == CIRCULAR_TARGET else None
        o_row, h_rows = _evaluate_tree_predictions(
            spec=spec,
            y_true_mat=y_val_true_mat,
            y_pred_mat=y_val_pred_mat,
            wind_speed_mat=ws_arg,
        )
        overall_rows.append(o_row)
        horizon_rows.extend(h_rows)

        saved_pairs = _save_tree_artifacts(
            estimator=estimator,
            spec=spec,
            models_dir=models_dir,
            hyperparameters=params_used,
            n_train_origins=n_train_origins,
            n_val_origins=n_val_origins,
            train_range=train_range,
            val_range=val_range,
        )
        saved_artifacts.extend(saved_pairs)

    return pd.DataFrame(overall_rows), pd.DataFrame(horizon_rows), saved_artifacts


def _verify_expected_production_dimensions(data: dict[str, pd.DataFrame]) -> None:
    """Validate approved Train and Validation origin/horizon dimensions before training."""
    n_train = len(data["X_train"])
    n_val = len(data["X_val"])
    if n_train != TRAIN_USABLE_ROWS:
        raise ValueError(f"Expected {TRAIN_USABLE_ROWS} training origins, got {n_train}.")
    if n_val != VALIDATION_ROWS:
        raise ValueError(f"Expected {VALIDATION_ROWS} validation origins, got {n_val}.")
    if len(data["y_train"]) != TRAIN_USABLE_ROWS or len(data["y_val"]) != VALIDATION_ROWS:
        raise ValueError("Target origin counts do not match approved splits.")
    if n_train * len(HORIZONS) != 379_584:
        raise ValueError(f"Expected 379584 training long rows, got {n_train * len(HORIZONS)}.")
    if n_val * len(HORIZONS) != 122_112:
        raise ValueError(f"Expected 122112 validation long rows, got {n_val * len(HORIZONS)}.")
    if len(HORIZON_FEATURE_COLUMNS) != 94:
        raise ValueError(f"Expected 94 horizon features, got {len(HORIZON_FEATURE_COLUMNS)}.")


def main() -> int:
    """Execute tree-based model training, validation evaluation, and report export."""
    try:
        if not VALIDATION_BASELINE_OVERALL_PATH.is_file():
            raise FileNotFoundError(
                f"Missing Step 1 baseline report: {VALIDATION_BASELINE_OVERALL_PATH}"
            )
        if not LINEAR_VALIDATION_OVERALL_PATH.is_file():
            raise FileNotFoundError(
                f"Missing Step 2 linear report: {LINEAR_VALIDATION_OVERALL_PATH}"
            )

        data = load_train_and_validation_data()
        _verify_expected_production_dimensions(data)

        overall_df, by_horizon_df, saved_artifacts = train_and_evaluate_tree_models(data)

        baseline_overall_df = pd.read_csv(VALIDATION_BASELINE_OVERALL_PATH)
        linear_overall_df = pd.read_csv(LINEAR_VALIDATION_OVERALL_PATH)
        comparison_df = build_tree_baseline_comparison(
            tree_overall_df=overall_df,
            linear_overall_df=linear_overall_df,
            baseline_overall_df=baseline_overall_df,
        )

        TREE_VALIDATION_OVERALL_PATH.parent.mkdir(parents=True, exist_ok=True)
        overall_df.to_csv(TREE_VALIDATION_OVERALL_PATH, index=False)
        by_horizon_df.to_csv(TREE_VALIDATION_BY_HORIZON_PATH, index=False)
        comparison_df.to_csv(TREE_BASELINE_COMPARISON_PATH, index=False)
    except Exception as exc:
        print(f"Tree model training/evaluation failed: {exc}", file=sys.stderr)
        return 1

    print("Phase 4 Step 3 tree-based model training & validation evaluation completed.")
    print(f"Train origins: {len(data['X_train'])} -> long rows: {len(data['X_train']) * len(HORIZONS)}")
    print(f"Val origins:   {len(data['X_val'])} -> long rows: {len(data['X_val']) * len(HORIZONS)}")
    print(f"Saved {len(saved_artifacts)} model artifacts + metadata under: {TREE_MODELS_DIR}")
    print(f"Overall report:    {TREE_VALIDATION_OVERALL_PATH}")
    print(f"By-horizon report: {TREE_VALIDATION_BY_HORIZON_PATH}")
    print(f"Comparison report: {TREE_BASELINE_COMPARISON_PATH}")
    print("\n=== TREE VALIDATION OVERALL METRICS ===")
    print(overall_df.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
