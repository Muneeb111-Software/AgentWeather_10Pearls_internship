"""Phase 4 Step 5: One-time final evaluation of frozen candidates on the Test split.

Loads frozen model artifacts and JSON metadata from Steps 2-4 without retraining,
fitting, calibration, or modifying any model configuration. Evaluates all 8 targets
(including both precipitation co-candidates) plus the seasonal_naive_24h UV benchmark
on the held-out 2025 TEST split (8,736 origins x 24 horizons = 209,664 pairs).
"""

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor

from agentweather.models.baselines import predict_seasonal_naive
from agentweather.models.compare_and_select import (
    FrozenCandidateConfig,
    get_frozen_candidate_configurations,
    verify_frozen_candidates,
)
from agentweather.models.config import (
    CIRCULAR_TARGET,
    FINAL_TEST_EVALUATION_REPORT_PATH,
    HORIZON_FEATURE_COLUMNS,
    HORIZONS,
    MODEL_FAMILY_COMPARISON_PATH,
    MODEL_HORIZON_COMPARISON_PATH,
    PROBABILITY_TARGET,
    PROJECT_ROOT,
    REGRESSION_TARGETS,
    TARGETS,
    TEST_END_UTC,
    TEST_EVALUATION_BY_HORIZON_PATH,
    TEST_EVALUATION_OVERALL_PATH,
    TEST_ROWS,
    TEST_START_UTC,
    TRAIN_END_UTC,
    VALIDATION_END_UTC,
)
from agentweather.models.data_loader import load_test_evaluation_data
from agentweather.models.horizon_dataset import (
    build_long_horizon_features,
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
from agentweather.models.train_tree import extract_positive_class_probabilities


def recover_runtime_spec_from_metadata(
    meta_path: Path,
) -> dict[str, Any]:
    """Recover feature order, transforms, and output constraints from saved metadata."""
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing candidate metadata file: {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feature_columns = meta.get("feature_columns")
    if feature_columns != HORIZON_FEATURE_COLUMNS:
        raise ValueError(
            f"Metadata feature_columns mismatch in {meta_path}: expected 94 horizon features."
        )

    if "output_constraints" in meta and isinstance(meta["output_constraints"], dict):
        clip_min = meta["output_constraints"].get("clip_min")
        clip_max = meta["output_constraints"].get("clip_max")
    else:
        clip_min = meta.get("clip_min")
        clip_max = meta.get("clip_max")

    return {
        "target": meta["target"],
        "feature_columns": list(feature_columns),
        "target_transform": meta.get("target_transform", "none"),
        "inverse_transform": meta.get("inverse_transform", "none"),
        "post_processing": meta.get("post_processing", "none"),
        "clip_min": clip_min,
        "clip_max": clip_max,
        "artifact_file": meta.get("artifact_file"),
    }


def load_and_predict_candidate(
    cand: FrozenCandidateConfig,
    x_test_long: pd.DataFrame,
    n_origins: int,
    project_root: Path = PROJECT_ROOT,
) -> np.ndarray:
    """Reload frozen candidate artifact(s), recover metadata rules, and predict ``(N, 24)``."""
    if cand.target == CIRCULAR_TARGET:
        if len(cand.artifact_paths) != 2 or len(cand.metadata_paths) != 2:
            raise ValueError("Circular wind_direction_10m candidate requires 2 artifacts & metadata files.")

        sin_meta = recover_runtime_spec_from_metadata(project_root / cand.metadata_paths[0])
        cos_meta = recover_runtime_spec_from_metadata(project_root / cand.metadata_paths[1])
        sin_est = joblib.load(project_root / cand.artifact_paths[0])
        cos_est = joblib.load(project_root / cand.artifact_paths[1])

        sin_pred = sin_est.predict(x_test_long[sin_meta["feature_columns"]])
        cos_pred = cos_est.predict(x_test_long[cos_meta["feature_columns"]])
        angles_deg = reconstruct_wind_direction_deg(sin_pred, cos_pred)
        pred_mat = reshape_long_predictions_to_matrix(angles_deg, n_origins=n_origins)
        if not np.isfinite(pred_mat).all() or np.any((pred_mat < 0.0) | (pred_mat >= 360.0)):
            raise ValueError(f"Invalid wind direction predictions for {cand.target}/{cand.model}.")
        return pred_mat

    meta_spec = recover_runtime_spec_from_metadata(project_root / cand.metadata_paths[0])
    est = joblib.load(project_root / cand.artifact_paths[0])
    x_ordered = x_test_long[meta_spec["feature_columns"]]

    if cand.target == PROBABILITY_TARGET:
        raw_probs = extract_positive_class_probabilities(est, x_ordered)
        pred_mat = reshape_long_predictions_to_matrix(raw_probs, n_origins=n_origins)
        if not np.isfinite(pred_mat).all() or np.any((pred_mat < 0.0) | (pred_mat > 1.0)):
            raise ValueError(f"Invalid rain probability predictions for {cand.target}/{cand.model}.")
        return pred_mat

    # Confirm TransformedTargetRegressor already handles expm1 when log1p is configured.
    if meta_spec["target_transform"] == "log1p":
        if not isinstance(est, TransformedTargetRegressor):
            raise ValueError(
                f"Expected TransformedTargetRegressor for log1p candidate {cand.target}/{cand.model}."
            )

    raw_pred = np.asarray(est.predict(x_ordered), dtype=float)
    clip_min = meta_spec["clip_min"]
    clip_max = meta_spec["clip_max"]
    if clip_min is not None or clip_max is not None:
        raw_pred = np.clip(raw_pred, a_min=clip_min, a_max=clip_max)

    pred_mat = reshape_long_predictions_to_matrix(raw_pred, n_origins=n_origins)
    if not np.isfinite(pred_mat).all():
        raise ValueError(f"Non-finite test predictions for {cand.target}/{cand.model}.")
    if clip_min is not None and np.any(pred_mat < clip_min):
        raise ValueError(f"Predictions violate clip_min={clip_min} for {cand.target}/{cand.model}.")
    if clip_max is not None and np.any(pred_mat > clip_max):
        raise ValueError(f"Predictions violate clip_max={clip_max} for {cand.target}/{cand.model}.")
    return pred_mat


def _evaluate_model_predictions(
    target: str,
    family: str,
    model: str,
    selection_status: str,
    model_class: str,
    target_transform: str,
    inverse_transform: str,
    post_processing: str,
    artifact_paths: str,
    metadata_paths: str,
    y_true_mat: np.ndarray,
    y_pred_mat: np.ndarray,
    wind_speed_mat: np.ndarray | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute overall and per-horizon metrics for one evaluated model."""
    if y_true_mat.shape != y_pred_mat.shape:
        raise ValueError(
            f"Shape mismatch for {target}/{model}: {y_true_mat.shape} vs {y_pred_mat.shape}."
        )
    if not np.isfinite(y_pred_mat).all():
        raise ValueError(f"Non-finite predictions in {target}/{model}.")

    def _calc(yt: np.ndarray, yp: np.ndarray, ws: np.ndarray | None) -> dict[str, float]:
        if target in REGRESSION_TARGETS:
            m = compute_regression_metrics(yt, yp)
            if target == "precipitation":
                m.update(compute_precipitation_diagnostics(yt, yp))
            return m
        if target == PROBABILITY_TARGET:
            return compute_probability_metrics(yt, yp)
        if target == CIRCULAR_TARGET:
            return compute_circular_metrics(yt, yp, wind_speed=ws)
        raise ValueError(f"Unknown target '{target}'.")

    ws_flat = wind_speed_mat.ravel() if wind_speed_mat is not None else None
    overall_metrics = _calc(y_true_mat.ravel(), y_pred_mat.ravel(), ws_flat)
    overall_row: dict[str, Any] = {
        "target": target,
        "family": family,
        "model": model,
        "selection_status": selection_status,
        "model_class": model_class,
        "target_transform": target_transform,
        "inverse_transform": inverse_transform,
        "post_processing": post_processing,
        "n_origins": y_true_mat.shape[0],
        "n_horizons": y_true_mat.shape[1],
        "n_pairs": y_true_mat.shape[0] * y_true_mat.shape[1],
        **overall_metrics,
        "artifact_paths": artifact_paths,
        "metadata_paths": metadata_paths,
    }

    horizon_rows: list[dict[str, Any]] = []
    for col_idx, horizon in enumerate(HORIZONS):
        ws_col = wind_speed_mat[:, col_idx] if wind_speed_mat is not None else None
        h_metrics = _calc(y_true_mat[:, col_idx], y_pred_mat[:, col_idx], ws_col)
        horizon_rows.append(
            {
                "target": target,
                "family": family,
                "model": model,
                "selection_status": selection_status,
                "horizon": horizon,
                "horizon_col": f"h{horizon:02d}",
                "n_origins": y_true_mat.shape[0],
                **h_metrics,
            }
        )

    return overall_row, horizon_rows


def _attach_validation_comparisons(
    test_overall_df: pd.DataFrame,
    test_horizon_df: pd.DataFrame,
    family_comp_df: pd.DataFrame,
    horizon_comp_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach Step 4 validation metrics and Test-minus-Validation deltas."""
    val_metric_cols = [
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
        "calm_circular_mae_deg",
    ]
    key_cols_overall = ["target", "family", "model"]
    val_o_sub = family_comp_df[key_cols_overall + [c for c in val_metric_cols if c in family_comp_df.columns]].rename(
        columns={c: f"val_{c}" for c in val_metric_cols if c in family_comp_df.columns}
    )
    overall_merged = test_overall_df.merge(
        val_o_sub, on=key_cols_overall, how="left", validate="one_to_one"
    )
    for c in (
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
    ):
        val_col = f"val_{c}"
        if c in overall_merged.columns and val_col in overall_merged.columns:
            overall_merged[f"delta_{c}"] = overall_merged[c] - overall_merged[val_col]

    key_cols_horizon = ["target", "family", "model", "horizon"]
    val_h_sub = horizon_comp_df[key_cols_horizon + [c for c in val_metric_cols if c in horizon_comp_df.columns]].rename(
        columns={c: f"val_{c}" for c in val_metric_cols if c in horizon_comp_df.columns}
    )
    horizon_merged = test_horizon_df.merge(
        val_h_sub, on=key_cols_horizon, how="left", validate="one_to_one"
    )
    return overall_merged, horizon_merged


def run_test_evaluation(
    data: dict[str, pd.DataFrame],
    family_comp_df: pd.DataFrame,
    horizon_comp_df: pd.DataFrame,
    candidates: list[FrozenCandidateConfig] | None = None,
    project_root: Path = PROJECT_ROOT,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate all frozen candidates plus UV seasonal_naive_24h on the Test split."""
    if candidates is None:
        candidates = get_frozen_candidate_configurations()

    verified_candidates = verify_frozen_candidates(candidates, project_root=project_root)

    x_test_orig = data["X_test"]
    y_test_orig = data["y_test"]
    base_df = data["base_df"]

    if not x_test_orig["origin_time"].equals(y_test_orig["origin_time"]):
        raise ValueError("Test feature and target origin_time columns do not align.")

    test_origins = pd.to_datetime(x_test_orig["origin_time"], utc=True)
    if (test_origins <= TRAIN_END_UTC).any() or (test_origins <= VALIDATION_END_UTC).any():
        raise ValueError("Test origins overlap training or validation timeline.")

    n_origins = len(x_test_orig)
    x_test_long, test_meta = build_long_horizon_features(x_test_orig)
    if len(x_test_long) != n_origins * len(HORIZONS):
        raise ValueError("Expanded test long-format row count mismatch.")
    if test_meta["horizon"].iloc[: len(HORIZONS)].tolist() != HORIZONS:
        raise ValueError("Test long-format horizon ordering mismatch.")

    test_future_ws = _extract_future_wind_speed_matrix(test_origins, base_df)

    overall_rows: list[dict[str, Any]] = []
    horizon_rows: list[dict[str, Any]] = []

    for cand in candidates:
        y_true_mat = _extract_target_matrix(y_test_orig, cand.target)
        y_pred_mat = load_and_predict_candidate(
            cand=cand,
            x_test_long=x_test_long,
            n_origins=n_origins,
            project_root=project_root,
        )
        ws_arg = test_future_ws if cand.target == CIRCULAR_TARGET else None
        o_row, h_rows = _evaluate_model_predictions(
            target=cand.target,
            family=cand.family,
            model=cand.model,
            selection_status=cand.selection_status,
            model_class=cand.model_class,
            target_transform=cand.target_transform,
            inverse_transform=cand.inverse_transform,
            post_processing=cand.post_processing,
            artifact_paths="; ".join(cand.artifact_paths),
            metadata_paths="; ".join(cand.metadata_paths),
            y_true_mat=y_true_mat,
            y_pred_mat=y_pred_mat,
            wind_speed_mat=ws_arg,
        )
        overall_rows.append(o_row)
        horizon_rows.extend(h_rows)

    # Evaluate the approved seasonal_naive_24h UV benchmark alongside tree/hist_gbr_raw
    uv_true_mat = _extract_target_matrix(y_test_orig, "uv_index")
    uv_naive_pred_mat = predict_seasonal_naive(test_origins, base_df, target="uv_index")
    o_uv, h_uv = _evaluate_model_predictions(
        target="uv_index",
        family="baseline",
        model="seasonal_naive_24h",
        selection_status="benchmark_mae_contender",
        model_class="SeasonalNaive24h",
        target_transform="none",
        inverse_transform="none",
        post_processing="none",
        artifact_paths="",
        metadata_paths="",
        y_true_mat=uv_true_mat,
        y_pred_mat=uv_naive_pred_mat,
    )
    overall_rows.append(o_uv)
    horizon_rows.extend(h_uv)

    test_overall_df = pd.DataFrame(overall_rows)
    test_horizon_df = pd.DataFrame(horizon_rows)
    overall_with_val, horizon_with_val = _attach_validation_comparisons(
        test_overall_df=test_overall_df,
        test_horizon_df=test_horizon_df,
        family_comp_df=family_comp_df,
        horizon_comp_df=horizon_comp_df,
    )
    return overall_with_val, horizon_with_val, verified_candidates


def _fmt_test_horizons(
    horizon_df: pd.DataFrame,
    target: str,
    family: str,
    model: str,
    metric: str,
    horizons: tuple[int, ...] = (1, 6, 12, 24),
) -> str:
    """Format h01/h06/h12/h24 test metrics compactly."""
    sub = horizon_df[
        (horizon_df["target"] == target)
        & (horizon_df["family"] == family)
        & (horizon_df["model"] == model)
        & (horizon_df["horizon"].isin(horizons))
    ].sort_values("horizon")
    return ", ".join(f"h{int(r.horizon):02d}={getattr(r, metric):.4f}" for r in sub.itertuples(index=False))


def render_final_test_report(
    overall_df: pd.DataFrame,
    horizon_df: pd.DataFrame,
    verified_candidates: list[dict[str, Any]],
) -> str:
    """Render the Phase 4 Step 5 final Markdown test evaluation report."""
    n_origins = int(overall_df["n_origins"].iloc[0])
    n_pairs = int(overall_df["n_pairs"].iloc[0])

    lines: list[str] = [
        "# AgentWeather Phase 4 Step 5 — Final Test Evaluation Report",
        "",
        "## 1. Evaluation Protocol and Dataset Boundaries",
        "",
        "- **Test period:** `2025-01-01 00:00:00 UTC` through `2025-12-30 23:00:00 UTC` (`2025` full-year held-out evaluation).",
        f"- **Dimensions evaluated:** `{n_origins:,}` test forecast origins × `24` horizons (`h01`–`h24`) = `{n_pairs:,}` origin-horizon evaluation pairs.",
        "- **Frozen configurations:** Zero retraining, zero hyperparameter tuning, zero test-split calibration, and zero candidate changes after test evaluation.",
        "- **Runtime recovery:** Feature columns (`94`), transforms (`log1p`/`expm1`, `deg_to_sin_cos`/`atan2_mod_360`), and clipping rules were recovered directly from saved `_metadata.json` files.",
        "- **Sign convention for deltas:** `delta = Test - Validation` (negative `delta` means lower error on Test for MAE/RMSE/Brier/LogLoss/Circular MAE; positive `delta` means higher score on Test for R²/ROC-AUC/PR-AUC).",
        "",
        "## 2. Overall Test Results vs Validation Summary",
        "",
        "| Target | Family / Model | Status | Test Primary Metrics | Validation Comparison (`delta = Test - Val`) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]

    for r in overall_df.itertuples(index=False):
        if r.target == "precipitation":
            test_s = f"MAE={r.mae:.4f}, RMSE={r.rmse:.4f}, R²={r.r2:.4f}, WetMAE={r.wet_mae:.4f}, DryMAE={r.dry_mae:.4f}"
            val_s = (
                f"Val MAE={r.val_mae:.4f} ({r.delta_mae:+.4f}), "
                f"Val RMSE={r.val_rmse:.4f} ({r.delta_rmse:+.4f}), "
                f"Val R²={r.val_r2:.4f} ({r.delta_r2:+.4f})"
            )
        elif r.target == PROBABILITY_TARGET:
            test_s = f"Brier={r.brier_score:.4f}, LogLoss={r.log_loss:.4f}, ROC-AUC={r.roc_auc:.4f}, PR-AUC={r.pr_auc:.4f}"
            val_s = (
                f"Val Brier={r.val_brier_score:.4f} ({r.delta_brier_score:+.4f}), "
                f"Val LogLoss={r.val_log_loss:.4f} ({r.delta_log_loss:+.4f}), "
                f"Val ROC-AUC={r.val_roc_auc:.4f} ({r.delta_roc_auc:+.4f}), "
                f"Val PR-AUC={r.val_pr_auc:.4f} ({r.delta_pr_auc:+.4f})"
            )
        elif r.target == CIRCULAR_TARGET:
            test_s = (
                f"CircMAE={r.circular_mae_deg:.4f}°, CircRMSE={r.circular_rmse_deg:.4f}°, "
                f"NonCalm={r.non_calm_circular_mae_deg:.4f}°, Calm={r.calm_circular_mae_deg:.4f}°"
            )
            val_s = (
                f"Val CircMAE={r.val_circular_mae_deg:.4f}° ({r.delta_circular_mae_deg:+.4f}°), "
                f"Val CircRMSE={r.val_circular_rmse_deg:.4f}° ({r.delta_circular_rmse_deg:+.4f}°)"
            )
        else:
            test_s = f"MAE={r.mae:.4f}, RMSE={r.rmse:.4f}, R²={r.r2:.4f}"
            val_s = (
                f"Val MAE={r.val_mae:.4f} ({r.delta_mae:+.4f}), "
                f"Val RMSE={r.val_rmse:.4f} ({r.delta_rmse:+.4f}), "
                f"Val R²={r.val_r2:.4f} ({r.delta_r2:+.4f})"
            )
        lines.append(f"| `{r.target}` | `{r.family}/{r.model}` | `{r.selection_status}` | {test_s} | {val_s} |")

    lines.extend(["", "## 3. Target-by-Target Test Evaluation & Horizon Degradation", ""])

    for target in TARGETS:
        sub_o = overall_df[overall_df["target"] == target]
        lines.append(f"### 3.{TARGETS.index(target) + 1} `{target}`")
        for r in sub_o.itertuples(index=False):
            if target == "precipitation":
                lines.append(
                    f"- **`{r.family}/{r.model}` ({r.selection_status}):** "
                    f"Test MAE=`{r.mae:.4f}` (Val `{r.val_mae:.4f}`), RMSE=`{r.rmse:.4f}` (Val `{r.val_rmse:.4f}`), "
                    f"R²=`{r.r2:.4f}` (Val `{r.val_r2:.4f}`). "
                    f"Wet hours (`{int(r.wet_count):,}` pairs, `>=0.1 mm`): WetMAE=`{r.wet_mae:.4f}` (Val `{r.val_wet_mae:.4f}`); "
                    f"Dry hours (`{int(r.dry_count):,}` pairs): DryMAE=`{r.dry_mae:.4f}` (Val `{r.val_dry_mae:.4f}`)."
                )
                lines.append(
                    f"  - Horizon MAE (`h01`→`h24`): {_fmt_test_horizons(horizon_df, target, r.family, r.model, 'mae')}"
                )
                lines.append(
                    f"  - Horizon RMSE (`h01`→`h24`): {_fmt_test_horizons(horizon_df, target, r.family, r.model, 'rmse')}"
                )
            elif target == PROBABILITY_TARGET:
                lines.append(
                    f"- **`{r.family}/{r.model}` ({r.selection_status}):** "
                    f"Brier=`{r.brier_score:.4f}` (Val `{r.val_brier_score:.4f}`), "
                    f"LogLoss=`{r.log_loss:.4f}` (Val `{r.val_log_loss:.4f}`), "
                    f"ROC-AUC=`{r.roc_auc:.4f}` (Val `{r.val_roc_auc:.4f}`), "
                    f"PR-AUC=`{r.pr_auc:.4f}` (Val `{r.val_pr_auc:.4f}`)."
                )
                lines.append(
                    f"  - Horizon LogLoss (`h01`→`h24`): {_fmt_test_horizons(horizon_df, target, r.family, r.model, 'log_loss')}"
                )
                lines.append(
                    f"  - Horizon ROC-AUC (`h01`→`h24`): {_fmt_test_horizons(horizon_df, target, r.family, r.model, 'roc_auc')}"
                )
            elif target == CIRCULAR_TARGET:
                lines.append(
                    f"- **`{r.family}/{r.model}` ({r.selection_status}):** "
                    f"CircMAE=`{r.circular_mae_deg:.4f}°` (Val `{r.val_circular_mae_deg:.4f}°`), "
                    f"CircRMSE=`{r.circular_rmse_deg:.4f}°` (Val `{r.val_circular_rmse_deg:.4f}°`). "
                    f"Non-calm (`{int(r.non_calm_count):,}` pairs, `>=1.0 km/h`): `{r.non_calm_circular_mae_deg:.4f}°` (Val `{r.val_non_calm_circular_mae_deg:.4f}°`); "
                    f"Calm (`{int(r.calm_count):,}` pairs): `{r.calm_circular_mae_deg:.4f}°` (Val `{r.val_calm_circular_mae_deg:.4f}°`)."
                )
                lines.append(
                    f"  - Horizon CircMAE (`h01`→`h24`): {_fmt_test_horizons(horizon_df, target, r.family, r.model, 'circular_mae_deg')}"
                )
            else:
                lines.append(
                    f"- **`{r.family}/{r.model}` ({r.selection_status}):** "
                    f"Test MAE=`{r.mae:.4f}` (Val `{r.val_mae:.4f}`), RMSE=`{r.rmse:.4f}` (Val `{r.val_rmse:.4f}`), "
                    f"R²=`{r.r2:.4f}` (Val `{r.val_r2:.4f}`)."
                )
                lines.append(
                    f"  - Horizon MAE (`h01`→`h24`): {_fmt_test_horizons(horizon_df, target, r.family, r.model, 'mae')}"
                )
                lines.append(
                    f"  - Horizon RMSE (`h01`→`h24`): {_fmt_test_horizons(horizon_df, target, r.family, r.model, 'rmse')}"
                )
        lines.append("")

    # Explicit UV comparison callout
    uv_tree = overall_df[(overall_df["target"] == "uv_index") & (overall_df["model"] == "hist_gbr_raw")].iloc[0]
    uv_naive = overall_df[(overall_df["target"] == "uv_index") & (overall_df["model"] == "seasonal_naive_24h")].iloc[0]
    lines.extend(
        [
            "## 4. UV Index: Frozen Tree Candidate vs Seasonal-Naive Benchmark",
            "",
            f"- **`tree/hist_gbr_raw`:** Test MAE=`{uv_tree['mae']:.4f}`, RMSE=`{uv_tree['rmse']:.4f}`, R²=`{uv_tree['r2']:.4f}`.",
            f"- **`baseline/seasonal_naive_24h`:** Test MAE=`{uv_naive['mae']:.4f}`, RMSE=`{uv_naive['rmse']:.4f}`, R²=`{uv_naive['r2']:.4f}`.",
            f"- **Finding:** On the full 2025 year, `tree/hist_gbr_raw` outperforms `seasonal_naive_24h` on RMSE (`{uv_tree['rmse']:.4f}` vs `{uv_naive['rmse']:.4f}`) and R² (`{uv_tree['r2']:.4f}` vs `{uv_naive['r2']:.4f}`), while `seasonal_naive_24h` difference on MAE is `{uv_tree['mae'] - uv_naive['mae']:+.4f}`.",
            "",
            "## 5. Frozen Candidate Artifact Integrity",
            "",
            f"- Verified `{len(verified_candidates)}` frozen candidate entries (`10` `.joblib` models + `10` metadata JSONs) reloaded identically from disk without modification.",
            "",
        ]
    )
    return "\n".join(lines)


def _verify_test_dimensions(data: dict[str, pd.DataFrame]) -> None:
    """Enforce exact approved 8,736-origin x 24-horizon Test dimensions."""
    x_test = data["X_test"]
    y_test = data["y_test"]
    if len(x_test) != TEST_ROWS or len(y_test) != TEST_ROWS:
        raise ValueError(f"Expected {TEST_ROWS} test origins, got X={len(x_test)}, y={len(y_test)}.")
    if x_test["origin_time"].iloc[0] != TEST_START_UTC or x_test["origin_time"].iloc[-1] != TEST_END_UTC:
        raise ValueError("Test origin boundaries do not match approved 2025 dates.")


def main() -> int:
    """Execute one-time Phase 4 Step 5 final evaluation on the held-out Test split."""
    try:
        if not MODEL_FAMILY_COMPARISON_PATH.is_file() or not MODEL_HORIZON_COMPARISON_PATH.is_file():
            raise FileNotFoundError("Missing Step 4 comparison reports required for validation comparison.")

        data = load_test_evaluation_data()
        _verify_test_dimensions(data)

        family_comp_df = pd.read_csv(MODEL_FAMILY_COMPARISON_PATH)
        horizon_comp_df = pd.read_csv(MODEL_HORIZON_COMPARISON_PATH)

        overall_df, by_horizon_df, verified_candidates = run_test_evaluation(
            data=data,
            family_comp_df=family_comp_df,
            horizon_comp_df=horizon_comp_df,
        )
        report_md = render_final_test_report(
            overall_df=overall_df,
            horizon_df=by_horizon_df,
            verified_candidates=verified_candidates,
        )

        TEST_EVALUATION_OVERALL_PATH.parent.mkdir(parents=True, exist_ok=True)
        overall_df.to_csv(TEST_EVALUATION_OVERALL_PATH, index=False)
        by_horizon_df.to_csv(TEST_EVALUATION_BY_HORIZON_PATH, index=False)
        FINAL_TEST_EVALUATION_REPORT_PATH.write_text(report_md, encoding="utf-8")
    except Exception as exc:
        print(f"Final test evaluation failed: {exc}", file=sys.stderr)
        return 1

    print("Phase 4 Step 5 final test evaluation completed.")
    print(f"Test origins: {len(data['X_test'])} -> pairs: {len(data['X_test']) * len(HORIZONS)}")
    print(f"Overall report:    {TEST_EVALUATION_OVERALL_PATH} ({overall_df.shape})")
    print(f"By-horizon report: {TEST_EVALUATION_BY_HORIZON_PATH} ({by_horizon_df.shape})")
    print(f"Markdown report:   {FINAL_TEST_EVALUATION_REPORT_PATH}")
    print("\n=== TEST EVALUATION OVERALL METRICS ===")
    print(overall_df.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
