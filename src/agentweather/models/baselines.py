"""Leakage-free baseline forecasting methods for AgentWeather Phase 4."""

import numpy as np
import pandas as pd

from agentweather.models.config import (
    CIRCULAR_TARGET,
    HORIZONS,
    PKT_TIMEZONE,
    PROBABILITY_TARGET,
    TARGETS,
    TRAIN_CLIMATOLOGY_OBS_END_UTC,
    TRAIN_CLIMATOLOGY_OBS_START_UTC,
)
from agentweather.models.metrics import normalize_degrees, reconstruct_wind_direction_deg


def _repeat_across_horizons(values: np.ndarray, n_horizons: int = len(HORIZONS)) -> np.ndarray:
    """Broadcast 1D origin-time values across ``n_horizons`` columns."""
    arr = np.asarray(values, dtype=float)
    return np.repeat(arr[:, np.newaxis], n_horizons, axis=1)


def predict_persistence(
    features_df: pd.DataFrame,
    target: str,
    horizons: list[int] = HORIZONS,
) -> np.ndarray:
    """Predict ``y(t0 + h) = y(t0)`` using only features available at ``t0``."""
    if target not in TARGETS:
        raise ValueError(f"Unsupported target '{target}'.")

    if target == CIRCULAR_TARGET:
        origin_values = reconstruct_wind_direction_deg(
            features_df["wind_dir_sin"].to_numpy(dtype=float),
            features_df["wind_dir_cos"].to_numpy(dtype=float),
        )
    elif target == PROBABILITY_TARGET:
        origin_values = features_df["rain_flag"].to_numpy(dtype=float)
    else:
        origin_values = features_df[target].to_numpy(dtype=float)

    preds = _repeat_across_horizons(origin_values, n_horizons=len(horizons))
    if not np.isfinite(preds).all():
        raise ValueError(f"Persistence predictions for '{target}' contain non-finite values.")
    return preds


def predict_seasonal_naive(
    origins: pd.Series,
    base_df: pd.DataFrame,
    target: str,
    horizons: list[int] = HORIZONS,
) -> np.ndarray:
    """Predict ``y(t0 + h) = y(t0 + h - 24h)``, enforcing ``source_time <= t0``."""
    if target not in TARGETS:
        raise ValueError(f"Unsupported target '{target}'.")
    if target not in base_df.columns:
        raise ValueError(f"Target column '{target}' not found in base_df.")

    origin_times = pd.to_datetime(origins, utc=True)
    if (origin_times.isna()).any():
        raise ValueError("Origin timestamps contain missing/invalid values.")

    base_series = base_df.set_index("time")[target]
    n_rows = len(origin_times)
    preds = np.empty((n_rows, len(horizons)), dtype=float)

    for col_idx, horizon in enumerate(horizons):
        if horizon < 1 or horizon > 24:
            raise ValueError(f"Seasonal naive requires horizon in 1..24, got {horizon}.")

        # For h in 1..24, t0 + h - 24h is always <= t0.
        source_times = origin_times + pd.Timedelta(hours=horizon - 24)
        if not (source_times <= origin_times).all():
            raise ValueError(
                f"Leakage detected: seasonal-naive source time exceeds origin_time for h={horizon}."
            )

        missing_mask = ~source_times.isin(base_series.index)
        if missing_mask.any():
            raise ValueError(
                f"Missing {int(missing_mask.sum())} historical source timestamp(s) in base_df "
                f"for '{target}' at horizon h={horizon}."
            )

        values = base_series.loc[source_times].to_numpy(dtype=float)
        if target == CIRCULAR_TARGET:
            values = normalize_degrees(values)
        preds[:, col_idx] = values

    if not np.isfinite(preds).all():
        raise ValueError(f"Seasonal-naive predictions for '{target}' contain non-finite values.")
    return preds


class RainClimatologyBaseline:
    """Fit overall and Asia/Karachi hourly rain frequencies on unique training hours."""

    def __init__(self) -> None:
        self.overall_prob: float | None = None
        self.pkt_hour_probs: dict[int, float] | None = None
        self.n_unique_observations: int = 0

    def fit(
        self,
        base_df: pd.DataFrame,
        obs_start_utc: pd.Timestamp = TRAIN_CLIMATOLOGY_OBS_START_UTC,
        obs_end_utc: pd.Timestamp = TRAIN_CLIMATOLOGY_OBS_END_UTC,
    ) -> "RainClimatologyBaseline":
        """Fit rain probabilities exclusively on unique training observation timestamps."""
        times = pd.to_datetime(base_df["time"], utc=True)
        mask = (times >= obs_start_utc) & (times <= obs_end_utc)
        train_obs = base_df.loc[mask, ["time", "rain_flag"]].copy()

        if train_obs.empty:
            raise ValueError("No training observations found in climatology interval.")
        if int(train_obs["time"].duplicated().sum()) > 0:
            raise ValueError("Climatology training observations contain duplicate timestamps.")
        if not set(train_obs["rain_flag"].unique()).issubset({0, 1}):
            raise ValueError("rain_flag must contain only 0 and 1.")

        self.n_unique_observations = len(train_obs)
        self.overall_prob = float(train_obs["rain_flag"].mean())

        pkt_times = pd.to_datetime(train_obs["time"], utc=True).dt.tz_convert(PKT_TIMEZONE)
        train_obs["pkt_hour"] = pkt_times.dt.hour
        hourly_means = train_obs.groupby("pkt_hour")["rain_flag"].mean()

        if set(hourly_means.index) != set(range(24)):
            raise ValueError("Climatology fit must cover all 24 Asia/Karachi hours (0..23).")

        self.pkt_hour_probs = {int(hr): float(prob) for hr, prob in hourly_means.items()}
        return self

    def predict_overall(
        self,
        origins: pd.Series,
        horizons: list[int] = HORIZONS,
    ) -> np.ndarray:
        """Predict constant training wet-hour probability across all origins and horizons."""
        if self.overall_prob is None:
            raise RuntimeError("RainClimatologyBaseline must be fitted before calling predict_overall.")
        return np.full((len(origins), len(horizons)), self.overall_prob, dtype=float)

    def predict_pkt_hourly(
        self,
        origins: pd.Series,
        horizons: list[int] = HORIZONS,
    ) -> np.ndarray:
        """Predict training wet-hour probability conditioned on target hour in Asia/Karachi."""
        if self.pkt_hour_probs is None:
            raise RuntimeError(
                "RainClimatologyBaseline must be fitted before calling predict_pkt_hourly."
            )

        origin_times = pd.to_datetime(origins, utc=True)
        preds = np.empty((len(origin_times), len(horizons)), dtype=float)

        for col_idx, horizon in enumerate(horizons):
            target_times_pkt = (origin_times + pd.Timedelta(hours=horizon)).dt.tz_convert(
                PKT_TIMEZONE
            )
            pkt_hours = target_times_pkt.dt.hour
            preds[:, col_idx] = pkt_hours.map(self.pkt_hour_probs).to_numpy(dtype=float)

        if not np.isfinite(preds).all():
            raise ValueError("PKT-hourly climatology predictions contain non-finite values.")
        return preds
