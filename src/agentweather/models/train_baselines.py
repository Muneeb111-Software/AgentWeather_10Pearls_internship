"""Run validation-only baseline evaluation for AgentWeather Phase 4."""

import sys

import numpy as np
import pandas as pd

from agentweather.models.baselines import (
    RainClimatologyBaseline,
    predict_persistence,
    predict_seasonal_naive,
)
from agentweather.models.config import (
    CIRCULAR_TARGET,
    HORIZONS,
    PROBABILITY_TARGET,
    REGRESSION_TARGETS,
    REPORTS_PHASE4_DIR,
    TARGET_COLUMNS_BY_NAME,
    TARGETS,
    VALIDATION_BASELINE_BY_HORIZON_PATH,
    VALIDATION_BASELINE_OVERALL_PATH,
)
from agentweather.models.data_loader import load_train_and_validation_data
from agentweather.models.metrics import (
    compute_circular_metrics,
    compute_probability_metrics,
    compute_regression_metrics,
)


def _extract_target_matrix(targets_df: pd.DataFrame, target: str) -> np.ndarray:
    """Return ``(N, 24)`` ground-truth array ordered ``h01..h24``."""
    return targets_df[TARGET_COLUMNS_BY_NAME[target]].to_numpy(dtype=float)


def _extract_future_wind_speed_matrix(
    origins: pd.Series,
    base_df: pd.DataFrame,
    horizons: list[int] = HORIZONS,
) -> np.ndarray:
    """Retrieve realized wind_speed_10m at ``t0 + h`` strictly for validation calm diagnostics."""
    base_ws = base_df.set_index("time")["wind_speed_10m"]
    ws_mat = np.empty((len(origins), len(horizons)), dtype=float)
    for col_idx, horizon in enumerate(horizons):
        target_times = origins + pd.Timedelta(hours=horizon)
        ws_mat[:, col_idx] = base_ws.loc[target_times].to_numpy(dtype=float)
    return ws_mat


def _evaluate_predictions(
    target: str,
    model_name: str,
    y_true_mat: np.ndarray,
    y_pred_mat: np.ndarray,
    wind_speed_mat: np.ndarray | None = None,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Compute overall and per-horizon metrics for one target and baseline."""
    if y_true_mat.shape != y_pred_mat.shape:
        raise ValueError(
            f"Shape mismatch for {target}/{model_name}: {y_true_mat.shape} vs {y_pred_mat.shape}."
        )
    if not np.isfinite(y_pred_mat).all():
        raise ValueError(f"Non-finite predictions in {target}/{model_name}.")

    if target in REGRESSION_TARGETS:
        overall_metrics = compute_regression_metrics(y_true_mat.ravel(), y_pred_mat.ravel())
    elif target == PROBABILITY_TARGET:
        overall_metrics = compute_probability_metrics(y_true_mat.ravel(), y_pred_mat.ravel())
    elif target == CIRCULAR_TARGET:
        ws_flat = wind_speed_mat.ravel() if wind_speed_mat is not None else None
        overall_metrics = compute_circular_metrics(
            y_true_mat.ravel(), y_pred_mat.ravel(), wind_speed=ws_flat
        )
    else:
        raise ValueError(f"Unknown target '{target}'.")

    overall_row: dict[str, object] = {
        "target": target,
        "model": model_name,
        "n_origins": y_true_mat.shape[0],
        "n_horizons": y_true_mat.shape[1],
        **overall_metrics,
    }

    horizon_rows: list[dict[str, object]] = []
    for col_idx, horizon in enumerate(HORIZONS):
        y_t = y_true_mat[:, col_idx]
        y_p = y_pred_mat[:, col_idx]
        if target in REGRESSION_TARGETS:
            h_metrics = compute_regression_metrics(y_t, y_p)
        elif target == PROBABILITY_TARGET:
            h_metrics = compute_probability_metrics(y_t, y_p)
        else:
            ws_col = wind_speed_mat[:, col_idx] if wind_speed_mat is not None else None
            h_metrics = compute_circular_metrics(y_t, y_p, wind_speed=ws_col)

        horizon_rows.append(
            {
                "target": target,
                "model": model_name,
                "horizon": horizon,
                "horizon_col": f"h{horizon:02d}",
                "n_origins": y_true_mat.shape[0],
                **h_metrics,
            }
        )

    return overall_row, horizon_rows


def evaluate_validation_baselines(
    data: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all baseline models on the validation split and return summary tables."""
    x_val = data["X_val"]
    y_val = data["y_val"]
    base_df = data["base_df"]
    val_origins = x_val["origin_time"]

    climatology = RainClimatologyBaseline().fit(base_df)
    val_future_ws = _extract_future_wind_speed_matrix(val_origins, base_df)

    overall_rows: list[dict[str, object]] = []
    horizon_rows: list[dict[str, object]] = []

    for target in TARGETS:
        y_true_mat = _extract_target_matrix(y_val, target)
        ws_arg = val_future_ws if target == CIRCULAR_TARGET else None

        candidates: list[tuple[str, np.ndarray]] = [
            ("persistence", predict_persistence(x_val, target)),
            ("seasonal_naive_24h", predict_seasonal_naive(val_origins, base_df, target)),
        ]
        if target == PROBABILITY_TARGET:
            candidates.append(
                ("rain_climatology_overall", climatology.predict_overall(val_origins))
            )
            candidates.append(
                ("rain_climatology_pkt_hourly", climatology.predict_pkt_hourly(val_origins))
            )

        for model_name, y_pred_mat in candidates:
            overall_row, h_rows = _evaluate_predictions(
                target=target,
                model_name=model_name,
                y_true_mat=y_true_mat,
                y_pred_mat=y_pred_mat,
                wind_speed_mat=ws_arg,
            )
            overall_rows.append(overall_row)
            horizon_rows.extend(h_rows)

    overall_df = pd.DataFrame(overall_rows)
    by_horizon_df = pd.DataFrame(horizon_rows)
    return overall_df, by_horizon_df


def main() -> int:
    """Execute validation baseline evaluation and write Phase 4 reports."""
    try:
        data = load_train_and_validation_data()
        overall_df, by_horizon_df = evaluate_validation_baselines(data)

        REPORTS_PHASE4_DIR.mkdir(parents=True, exist_ok=True)
        overall_df.to_csv(VALIDATION_BASELINE_OVERALL_PATH, index=False)
        by_horizon_df.to_csv(VALIDATION_BASELINE_BY_HORIZON_PATH, index=False)
    except Exception as exc:
        print(f"Validation baseline evaluation failed: {exc}", file=sys.stderr)
        return 1

    print("Validation baseline evaluation completed successfully.")
    print(f"Train usable rows: {len(data['X_train'])}")
    print(f"Validation rows:   {len(data['X_val'])}")
    print(f"Overall report:    {VALIDATION_BASELINE_OVERALL_PATH}")
    print(f"By-horizon report: {VALIDATION_BASELINE_BY_HORIZON_PATH}")
    print("\n=== OVERALL VALIDATION BASELINE METRICS ===")
    print(overall_df.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
