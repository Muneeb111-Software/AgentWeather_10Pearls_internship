"""Adapt validated forecast inputs to Phase 3 and Phase 4 feature schemas."""

from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from agentweather.features.build_features import (
    FEATURE_COLUMNS,
    FINAL_FEATURE_COLUMNS,
    build_full_feature_timeline,
)
from agentweather.ingestion.forecast_input import (
    EXPECTED_INPUT_RECORDS,
    ForecastInputBatch,
)
from agentweather.models.config import HORIZON_FEATURE_COLUMNS
from agentweather.models.horizon_dataset import build_long_horizon_features

EXPECTED_HORIZONS = tuple(range(1, 25))


class ForecastFeatureAdapterError(ValueError):
    """Raised when a validated input batch cannot produce a complete origin matrix."""


@dataclass(frozen=True)
class ForecastFeatureBatch:
    """One origin's ordered 24x94 matrix and its timestamp/provenance metadata."""

    features: pd.DataFrame
    horizon_metadata: pd.DataFrame
    origin_time_utc: pd.Timestamp
    input_provenance: dict[str, Any]


def build_forecast_feature_batch(
    input_batch: ForecastInputBatch,
) -> ForecastFeatureBatch:
    """Build one origin's causal Phase 3 features and expand them across 24 horizons."""
    if not isinstance(input_batch, ForecastInputBatch):
        raise TypeError("input_batch must be a validated ForecastInputBatch.")
    if not isinstance(input_batch.data, pd.DataFrame):
        raise ForecastFeatureAdapterError("Forecast input batch data must be a DataFrame.")
    if "time" not in input_batch.data.columns:
        raise ForecastFeatureAdapterError("Forecast input batch is missing the 'time' column.")

    origin_time = pd.Timestamp(input_batch.origin_time_utc)
    if pd.isna(origin_time) or origin_time.tzinfo is None:
        raise ForecastFeatureAdapterError("Forecast origin must be a UTC-aware timestamp.")
    if origin_time.utcoffset() != timedelta(0):
        raise ForecastFeatureAdapterError("Forecast origin must have UTC offset +00:00.")
    origin_time = origin_time.tz_convert("UTC")
    if origin_time != origin_time.floor("h"):
        raise ForecastFeatureAdapterError("Forecast origin must be on an exact UTC hour.")

    timestamps = input_batch.data["time"]
    if not isinstance(timestamps.dtype, pd.DatetimeTZDtype) or str(timestamps.dt.tz) != "UTC":
        raise ForecastFeatureAdapterError("Input timestamps must be UTC-aware datetimes.")
    input_times = pd.DatetimeIndex(timestamps)
    expected_times = pd.date_range(
        end=origin_time,
        periods=EXPECTED_INPUT_RECORDS,
        freq="h",
        tz="UTC",
    )
    if not input_times.equals(expected_times):
        raise ForecastFeatureAdapterError(
            "Input batch must contain the exact 169-hour UTC window ending at t0."
        )
    if (input_times > origin_time).any():
        raise ForecastFeatureAdapterError("Input batch contains timestamps later than t0.")

    timeline = build_full_feature_timeline(
        input_batch.data,
        expected_records=EXPECTED_INPUT_RECORDS,
    )
    if list(timeline.columns) != FINAL_FEATURE_COLUMNS:
        raise ForecastFeatureAdapterError("Phase 3 feature columns do not match the expected schema.")
    if not timeline["origin_time"].equals(pd.Series(expected_times, name="origin_time")):
        raise ForecastFeatureAdapterError("Phase 3 feature timeline timestamps differ from the input window.")

    origin_features = timeline.iloc[[-1]].copy()
    if origin_features["origin_time"].iloc[0] != origin_time:
        raise ForecastFeatureAdapterError("Final Phase 3 feature row does not correspond to t0.")
    numeric_features = origin_features[FEATURE_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(numeric_features).all():
        raise ForecastFeatureAdapterError(
            "Final origin feature row contains warm-up NaNs or non-finite values."
        )

    horizon_features, horizon_metadata = build_long_horizon_features(origin_features)
    if horizon_features.shape != (len(EXPECTED_HORIZONS), len(HORIZON_FEATURE_COLUMNS)):
        raise ForecastFeatureAdapterError(
            "Horizon expansion must produce exactly 24 rows and 94 features."
        )
    if list(horizon_features.columns) != HORIZON_FEATURE_COLUMNS:
        raise ForecastFeatureAdapterError("Horizon feature columns do not match the Phase 4 schema.")
    if len(horizon_metadata) != len(EXPECTED_HORIZONS):
        raise ForecastFeatureAdapterError("Horizon metadata must contain exactly 24 rows.")
    if horizon_metadata["horizon"].tolist() != list(EXPECTED_HORIZONS):
        raise ForecastFeatureAdapterError("Horizon rows must be ordered h01 through h24.")

    expected_target_times = pd.DatetimeIndex(
        [origin_time + pd.Timedelta(hours=horizon) for horizon in EXPECTED_HORIZONS]
    )
    if not pd.DatetimeIndex(horizon_metadata["origin_time"]).equals(
        pd.DatetimeIndex([origin_time] * len(EXPECTED_HORIZONS))
    ):
        raise ForecastFeatureAdapterError("Horizon metadata contains an unexpected forecast origin.")
    if not pd.DatetimeIndex(horizon_metadata["target_time"]).equals(expected_target_times):
        raise ForecastFeatureAdapterError("Horizon timestamps must be t0+1h through t0+24h.")
    if (pd.DatetimeIndex(horizon_metadata["target_time"]) <= origin_time).any():
        raise ForecastFeatureAdapterError("Horizon metadata contains a target timestamp not after t0.")
    if not np.isfinite(horizon_features.to_numpy(dtype=float)).all():
        raise ForecastFeatureAdapterError("Horizon feature matrix contains non-finite values.")

    return ForecastFeatureBatch(
        features=horizon_features,
        horizon_metadata=horizon_metadata,
        origin_time_utc=origin_time,
        input_provenance=deepcopy(input_batch.provenance),
    )
