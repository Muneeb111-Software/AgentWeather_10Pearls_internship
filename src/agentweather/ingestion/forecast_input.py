"""Offline validation and assembly for AgentWeather forecast input batches."""

from dataclasses import dataclass
from datetime import datetime, timedelta
import math
from typing import Any, Mapping

import numpy as np
import pandas as pd

from agentweather.features.build_features import BASE_REQUIRED_COLUMNS

INPUT_WINDOW_HOURS = 168
EXPECTED_INPUT_RECORDS = INPUT_WINDOW_HOURS + 1
SOURCE_NAMES = ("weather", "air_quality", "uv")

SOURCE_REQUIRED_COLUMNS = {
    "weather": (
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "rain",
        "pressure_msl",
        "cloud_cover",
        "wind_speed_10m",
        "wind_direction_10m",
        "wind_gusts_10m",
    ),
    "air_quality": ("pm2_5", "pm10", "us_aqi"),
    "uv": ("uv_index", "uv_index_clear_sky"),
}

PHYSICAL_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "temperature_2m": (-90.0, 60.0),
    "relative_humidity_2m": (0.0, 100.0),
    "precipitation": (0.0, None),
    "rain": (0.0, None),
    "pressure_msl": (800.0, 1100.0),
    "cloud_cover": (0.0, 100.0),
    "wind_speed_10m": (0.0, None),
    "wind_direction_10m": (0.0, 360.0),
    "wind_gusts_10m": (0.0, None),
    "pm2_5": (0.0, None),
    "pm10": (0.0, None),
    "us_aqi": (0.0, None),
    "uv_index": (0.0, None),
    "uv_index_clear_sky": (0.0, None),
}


class ForecastInputValidationError(ValueError):
    """Raised when a source batch fails its forecast-input contract."""

    def __init__(self, message: str, *, source: str | None = None) -> None:
        super().__init__(message)
        self.validation_result: dict[str, Any] = {
            "passed": False,
            "errors": [message],
        }
        if source is not None:
            self.validation_result["source"] = source


@dataclass(frozen=True)
class ForecastInputSourceMetadata:
    """Provider provenance supplied alongside one synthetic or future live source."""

    source_id: str
    retrieved_at_utc: datetime
    endpoint: str | None = None
    requested_coordinates: tuple[float, float] | None = None
    returned_coordinates: tuple[float, float] | None = None
    model_or_domain: str | None = None
    known_limitations: tuple[str, ...] = ()


@dataclass(frozen=True)
class ForecastInputBatch:
    """Validated merged historical window and its source/validation provenance."""

    data: pd.DataFrame
    origin_time_utc: pd.Timestamp
    provenance: dict[str, Any]


def _raise_validation_error(message: str, source: str | None = None) -> None:
    raise ForecastInputValidationError(message, source=source)


def _validate_utc_datetime(value: datetime, field_name: str) -> pd.Timestamp:
    if not isinstance(value, datetime) or value.tzinfo is None:
        _raise_validation_error(f"'{field_name}' must be a timezone-aware UTC datetime.")
    if value.utcoffset() != timedelta(0):
        _raise_validation_error(f"'{field_name}' must have UTC offset +00:00.")
    return pd.Timestamp(value).tz_convert("UTC")


def _validate_coordinates(
    value: tuple[float, float] | None,
    field_name: str,
) -> list[float] | None:
    if value is None:
        return None
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        _raise_validation_error(f"'{field_name}' must be a (latitude, longitude) pair.")

    latitude, longitude = value
    if (
        isinstance(latitude, bool)
        or isinstance(longitude, bool)
        or not isinstance(latitude, (int, float))
        or not isinstance(longitude, (int, float))
        or not math.isfinite(float(latitude))
        or not math.isfinite(float(longitude))
        or not -90.0 <= float(latitude) <= 90.0
        or not -180.0 <= float(longitude) <= 180.0
    ):
        _raise_validation_error(f"'{field_name}' contains invalid geographic coordinates.")
    return [float(latitude), float(longitude)]


def _validate_source_metadata(
    metadata: Mapping[str, ForecastInputSourceMetadata],
) -> dict[str, dict[str, Any]]:
    if not isinstance(metadata, Mapping) or set(metadata) != set(SOURCE_NAMES):
        _raise_validation_error(
            f"source_metadata must contain exactly: {', '.join(SOURCE_NAMES)}."
        )

    serialized: dict[str, dict[str, Any]] = {}
    for source_name in SOURCE_NAMES:
        item = metadata[source_name]
        if not isinstance(item, ForecastInputSourceMetadata):
            _raise_validation_error(
                f"Metadata for '{source_name}' must be ForecastInputSourceMetadata.",
                source_name,
            )
        if not isinstance(item.source_id, str) or not item.source_id.strip():
            _raise_validation_error(f"'{source_name}' source_id must be non-empty.", source_name)
        if item.endpoint is not None and (
            not isinstance(item.endpoint, str) or not item.endpoint.strip()
        ):
            _raise_validation_error(f"'{source_name}' endpoint must be non-empty when supplied.", source_name)
        if item.model_or_domain is not None and (
            not isinstance(item.model_or_domain, str) or not item.model_or_domain.strip()
        ):
            _raise_validation_error(
                f"'{source_name}' model_or_domain must be non-empty when supplied.",
                source_name,
            )
        if not isinstance(item.known_limitations, tuple) or any(
            not isinstance(limitation, str) or not limitation.strip()
            for limitation in item.known_limitations
        ):
            _raise_validation_error(
                f"'{source_name}' known_limitations must be a tuple of non-empty strings.",
                source_name,
            )

        retrieved_at = _validate_utc_datetime(
            item.retrieved_at_utc,
            f"{source_name}.retrieved_at_utc",
        )
        serialized[source_name] = {
            "source_id": item.source_id.strip(),
            "endpoint": item.endpoint.strip() if item.endpoint is not None else None,
            "retrieved_at_utc": retrieved_at.isoformat().replace("+00:00", "Z"),
            "requested_coordinates": _validate_coordinates(
                item.requested_coordinates,
                f"{source_name}.requested_coordinates",
            ),
            "returned_coordinates": _validate_coordinates(
                item.returned_coordinates,
                f"{source_name}.returned_coordinates",
            ),
            "model_or_domain": (
                item.model_or_domain.strip() if item.model_or_domain is not None else None
            ),
            "known_limitations": list(item.known_limitations),
        }
    return serialized


def _parse_source_timestamps(
    df: pd.DataFrame,
    source_name: str,
    completed_hour_cutoff: pd.Timestamp,
) -> pd.DatetimeIndex:
    if not isinstance(df, pd.DataFrame):
        _raise_validation_error(f"'{source_name}' input must be a pandas DataFrame.", source_name)
    if df.columns.has_duplicates:
        _raise_validation_error(f"'{source_name}' input contains duplicate column names.", source_name)
    if "time" not in df.columns:
        _raise_validation_error(f"'{source_name}' input is missing required column 'time'.", source_name)

    parsed: list[pd.Timestamp] = []
    for row_index, value in enumerate(df["time"]):
        if pd.isna(value) or isinstance(value, (bool, int, float, np.number)):
            _raise_validation_error(
                f"'{source_name}' timestamp at row {row_index} must be a valid UTC-aware value.",
                source_name,
            )
        try:
            timestamp = pd.Timestamp(value)
        except (TypeError, ValueError, OverflowError) as exc:
            _raise_validation_error(
                f"'{source_name}' timestamp at row {row_index} is invalid: {exc}",
                source_name,
            )

        if timestamp.tzinfo is None or timestamp.utcoffset() != timedelta(0):
            _raise_validation_error(
                f"'{source_name}' timestamps must be UTC-aware with zero offset.",
                source_name,
            )
        timestamp = timestamp.tz_convert("UTC")
        if timestamp != timestamp.floor("h"):
            _raise_validation_error(
                f"'{source_name}' contains a non-hour timestamp: {timestamp.isoformat()}.",
                source_name,
            )
        if timestamp > completed_hour_cutoff:
            _raise_validation_error(
                f"'{source_name}' contains a future or incomplete-hour record: "
                f"{timestamp.isoformat()} > {completed_hour_cutoff.isoformat()}.",
                source_name,
            )
        parsed.append(timestamp)

    timestamps = pd.DatetimeIndex(parsed)
    if timestamps.has_duplicates:
        _raise_validation_error(f"'{source_name}' contains duplicate timestamps.", source_name)
    if not timestamps.is_monotonic_increasing:
        _raise_validation_error(
            f"'{source_name}' timestamps must be strictly increasing.", source_name
        )
    return timestamps


def _validate_source_values(df: pd.DataFrame, source_name: str) -> None:
    required_columns = SOURCE_REQUIRED_COLUMNS[source_name]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        _raise_validation_error(
            f"'{source_name}' input is missing required column(s): "
            f"{', '.join(missing_columns)}.",
            source_name,
        )

    for column in required_columns:
        values = df[column]
        if values.isna().any():
            _raise_validation_error(
                f"'{source_name}' column '{column}' contains missing values.",
                source_name,
            )
        if pd.api.types.is_bool_dtype(values) or not pd.api.types.is_numeric_dtype(values):
            _raise_validation_error(
                f"'{source_name}' column '{column}' must contain numeric non-boolean values.",
                source_name,
            )
        numeric_values = values.astype(float).to_numpy()
        if not np.isfinite(numeric_values).all():
            _raise_validation_error(
                f"'{source_name}' column '{column}' contains non-finite values.",
                source_name,
            )

        minimum, maximum = PHYSICAL_BOUNDS[column]
        invalid = np.zeros(len(values), dtype=bool)
        if minimum is not None:
            invalid |= numeric_values < minimum
        if maximum is not None:
            invalid |= numeric_values > maximum
        if invalid.any():
            bound = (
                f"[{minimum}, {maximum}]"
                if minimum is not None and maximum is not None
                else f">= {minimum}"
            )
            _raise_validation_error(
                f"'{source_name}' column '{column}' contains values outside {bound}.",
                source_name,
            )


def build_forecast_input_batch(
    weather_df: pd.DataFrame,
    air_quality_df: pd.DataFrame,
    uv_df: pd.DataFrame,
    *,
    source_metadata: Mapping[str, ForecastInputSourceMetadata],
    now_utc: datetime,
    max_origin_staleness_hours: int = 1,
) -> ForecastInputBatch:
    """Validate and merge exactly 169 historical hourly records from three sources.

    The origin is the minimum source latest timestamp, capped at the latest completed
    UTC hour. Each source must independently contain exactly the resulting window.
    """
    if (
        isinstance(max_origin_staleness_hours, bool)
        or not isinstance(max_origin_staleness_hours, int)
        or max_origin_staleness_hours < 0
    ):
        _raise_validation_error("max_origin_staleness_hours must be a non-negative integer.")

    current_time = _validate_utc_datetime(now_utc, "now_utc")
    completed_hour_cutoff = current_time.floor("h") - pd.Timedelta(hours=1)
    serialized_sources = _validate_source_metadata(source_metadata)

    source_frames = {
        "weather": weather_df,
        "air_quality": air_quality_df,
        "uv": uv_df,
    }
    source_timestamps: dict[str, pd.DatetimeIndex] = {}

    for source_name, df in source_frames.items():
        timestamps = _parse_source_timestamps(df, source_name, completed_hour_cutoff)
        _validate_source_values(df, source_name)
        source_timestamps[source_name] = timestamps

    latest_by_source = {
        source_name: timestamps[-1]
        for source_name, timestamps in source_timestamps.items()
        if len(timestamps) > 0
    }
    if len(latest_by_source) != len(SOURCE_NAMES):
        empty_sources = sorted(set(SOURCE_NAMES).difference(latest_by_source))
        _raise_validation_error(
            f"Source(s) have no timestamps: {', '.join(empty_sources)}."
        )

    latest_common = min(latest_by_source.values())
    origin_time = min(latest_common, completed_hour_cutoff)
    freshness = completed_hour_cutoff - origin_time
    maximum_staleness = pd.Timedelta(hours=max_origin_staleness_hours)
    if freshness > maximum_staleness:
        _raise_validation_error(
            f"Forecast origin {origin_time.isoformat()} is stale by {freshness.total_seconds() / 3600:g} "
            f"hours; maximum is {max_origin_staleness_hours} hour(s)."
        )

    expected_timestamps = pd.date_range(
        end=origin_time,
        periods=EXPECTED_INPUT_RECORDS,
        freq="h",
        tz="UTC",
    )
    for source_name, timestamps in source_timestamps.items():
        if len(timestamps) != EXPECTED_INPUT_RECORDS:
            _raise_validation_error(
                f"'{source_name}' must contain exactly {EXPECTED_INPUT_RECORDS} records, "
                f"got {len(timestamps)}.",
                source_name,
            )
        if not timestamps.equals(expected_timestamps):
            _raise_validation_error(
                f"'{source_name}' must contain the exact UTC window "
                f"{expected_timestamps[0].isoformat()} through {origin_time.isoformat()} "
                "with no missing or extra timestamps.",
                source_name,
            )

    prepared_sources: dict[str, pd.DataFrame] = {}
    for source_name, df in source_frames.items():
        prepared = df[["time", *SOURCE_REQUIRED_COLUMNS[source_name]]].copy()
        prepared["time"] = source_timestamps[source_name]
        prepared_sources[source_name] = prepared

    weather = prepared_sources["weather"]
    merged = weather.merge(
        prepared_sources["air_quality"],
        on="time",
        how="inner",
        validate="one_to_one",
    ).merge(
        prepared_sources["uv"],
        on="time",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != EXPECTED_INPUT_RECORDS:
        _raise_validation_error(
            f"Aligned input must contain exactly {EXPECTED_INPUT_RECORDS} records, got {len(merged)}."
        )
    if not pd.DatetimeIndex(merged["time"]).equals(expected_timestamps):
        _raise_validation_error("Aligned input timestamps differ from the validated UTC window.")

    merged["rain_flag"] = (merged["rain"] >= 0.1).astype("int64")
    merged = (
        merged.drop(columns=["rain"])
        .reset_index(drop=True)
    )
    merged = merged[BASE_REQUIRED_COLUMNS]

    for source_name, source_provenance in serialized_sources.items():
        source_provenance["latest_source_timestamp_utc"] = (
            latest_by_source[source_name].isoformat().replace("+00:00", "Z")
        )

    origin_iso = origin_time.isoformat().replace("+00:00", "Z")
    validation_result = {
        "passed": True,
        "errors": [],
        "record_count_per_source": EXPECTED_INPUT_RECORDS,
        "continuous_hourly_utc": True,
        "physical_bounds_passed": True,
        "missing_values_passed": True,
    }
    provenance: dict[str, Any] = {
        "sources": serialized_sources,
        "current_time_utc": current_time.isoformat().replace("+00:00", "Z"),
        "completed_hour_cutoff_utc": completed_hour_cutoff.isoformat().replace(
            "+00:00", "Z"
        ),
        "forecast_origin_t0_utc": origin_iso,
        "freshness_hours": freshness.total_seconds() / 3600,
        "max_origin_staleness_hours": max_origin_staleness_hours,
        "validation_result": validation_result,
    }
    return ForecastInputBatch(
        data=merged,
        origin_time_utc=origin_time,
        provenance=provenance,
    )
