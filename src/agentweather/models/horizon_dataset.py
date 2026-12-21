"""Shared horizon-conditioned dataset expansion for AgentWeather Phase 4."""

import numpy as np
import pandas as pd

from agentweather.models.config import (
    FEATURE_COLUMNS,
    HORIZON_FEATURE_COLUMNS,
    HORIZONS,
    PKT_TIMEZONE,
    TARGET_COLUMNS_BY_NAME,
)


def build_long_horizon_features(
    features_df: pd.DataFrame,
    horizons: list[int] = HORIZONS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expand origin features into ``(N * len(horizons), 94)`` horizon-conditioned rows.

    Each origin row ``t0`` is expanded in deterministic ``h01..h24`` order with:
    - The 91 origin features available at ``t0``
    - Numeric ``horizon`` (1..24)
    - Deterministic ``target_hour_sin_pkt`` and ``target_hour_cos_pkt`` computed from
      ``(origin_time + horizon hours)`` converted to ``Asia/Karachi``.
    """
    if features_df.empty:
        raise ValueError("features_df is empty.")
    if "origin_time" not in features_df.columns:
        raise ValueError("features_df must contain 'origin_time'.")

    missing = [col for col in FEATURE_COLUMNS if col not in features_df.columns]
    if missing:
        raise ValueError(f"features_df missing required feature(s): {', '.join(missing[:5])}")

    origin_times = pd.to_datetime(features_df["origin_time"], utc=True)
    n_origins = len(features_df)
    n_horizons = len(horizons)

    base_matrix = features_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    expanded_base = np.repeat(base_matrix, n_horizons, axis=0)

    horizon_arr = np.tile(np.asarray(horizons, dtype=float), n_origins)
    repeated_origins = origin_times.repeat(n_horizons).reset_index(drop=True)
    target_times = repeated_origins + pd.to_timedelta(horizon_arr.astype(int), unit="h")
    target_pkt_hours = target_times.dt.tz_convert(PKT_TIMEZONE).dt.hour.to_numpy(dtype=float)

    angle = 2.0 * np.pi * target_pkt_hours / 24.0
    target_hour_sin = np.sin(angle)
    target_hour_cos = np.cos(angle)

    long_matrix = np.column_stack(
        [expanded_base, horizon_arr, target_hour_sin, target_hour_cos]
    )
    x_long = pd.DataFrame(long_matrix, columns=HORIZON_FEATURE_COLUMNS)

    if x_long.isna().any().any() or not np.isfinite(x_long.to_numpy(dtype=float)).all():
        raise ValueError("Expanded long-format feature matrix contains NaN or non-finite values.")

    meta_df = pd.DataFrame(
        {
            "origin_time": repeated_origins,
            "horizon": horizon_arr.astype(int),
            "target_time": target_times,
        }
    )
    return x_long, meta_df


def build_long_horizon_targets(
    targets_df: pd.DataFrame,
    target: str,
    horizons: list[int] = HORIZONS,
) -> np.ndarray:
    """Stack ``(N, 24)`` horizon targets into ``(N * 24,)`` aligned with ``build_long_horizon_features``."""
    cols = TARGET_COLUMNS_BY_NAME[target] if horizons == HORIZONS else [f"{target}_h{h:02d}" for h in horizons]
    missing = [col for col in cols if col not in targets_df.columns]
    if missing:
        raise ValueError(f"targets_df missing target column(s): {', '.join(missing[:5])}")

    mat = targets_df[cols].to_numpy(dtype=float)
    if np.isnan(mat).any() or not np.isfinite(mat).all():
        raise ValueError(f"Target '{target}' contains NaN or non-finite values.")
    return mat.reshape(-1)


def build_long_wind_targets_sincos(
    targets_df: pd.DataFrame,
    horizons: list[int] = HORIZONS,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw target wind degrees into ``(N * 24, 2)`` sin/cos targets and raw degrees."""
    raw_deg = build_long_horizon_targets(targets_df, "wind_direction_10m", horizons=horizons)
    radians = np.deg2rad(raw_deg)
    sincos = np.column_stack([np.sin(radians), np.cos(radians)])
    return sincos, raw_deg


def reshape_long_predictions_to_matrix(
    y_pred_long: np.ndarray,
    n_origins: int,
    n_horizons: int = len(HORIZONS),
) -> np.ndarray:
    """Reshape ``(N * 24,)`` predictions back into ``(N, 24)`` matching ``h01..h24``."""
    arr = np.asarray(y_pred_long, dtype=float)
    expected_len = n_origins * n_horizons
    if arr.shape != (expected_len,):
        raise ValueError(f"Expected prediction length {expected_len}, got shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("Predictions contain NaN or non-finite values.")
    return arr.reshape(n_origins, n_horizons)


def assert_disjoint_origins(
    train_origins: pd.Series,
    val_origins: pd.Series,
) -> None:
    """Verify zero overlap between training and validation forecast origins."""
    train_set = set(pd.to_datetime(train_origins, utc=True))
    val_set = set(pd.to_datetime(val_origins, utc=True))
    overlap = train_set & val_set
    if overlap:
        raise ValueError(
            f"Leakage detected: {len(overlap)} forecast origin(s) appear in both train and validation."
        )
