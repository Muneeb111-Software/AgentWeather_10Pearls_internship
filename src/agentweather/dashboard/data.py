"""Read-only loading and preparation helpers for dashboard historical charts."""

from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HISTORICAL_FILENAME = (
    "abbottabad_merged_base_2022-08-05_to_2025-12-31.csv"
)
HISTORICAL_COLUMNS = (
    "time",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "pressure_msl",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "pm2_5",
    "pm10",
    "us_aqi",
    "uv_index",
    "uv_index_clear_sky",
    "rain_flag",
)
NUMERIC_COLUMNS = HISTORICAL_COLUMNS[1:]
CHART_LABELS = {
    "temperature_2m": "Temperature",
    "precipitation": "Precipitation",
    "rain_flag": "Rain occurrence",
    "relative_humidity_2m": "Relative humidity",
    "pressure_msl": "Sea-level pressure",
    "cloud_cover": "Cloud cover",
    "wind_speed_10m": "Wind speed",
    "wind_direction_10m": "Wind direction",
    "wind_gusts_10m": "Wind gusts",
    "us_aqi": "US AQI",
    "pm2_5": "PM2.5",
    "pm10": "PM10",
    "uv_index": "UV index",
}
CHART_UNITS = {
    "temperature_2m": "°C",
    "precipitation": "mm",
    "rain_flag": "probability",
    "relative_humidity_2m": "%",
    "pressure_msl": "hPa",
    "cloud_cover": "%",
    "wind_speed_10m": "km/h",
    "wind_direction_10m": "degrees",
    "wind_gusts_10m": "km/h",
    "us_aqi": "US AQI index",
    "pm2_5": "µg/m³",
    "pm10": "µg/m³",
    "uv_index": "index",
}


def project_root() -> Path:
    """Return the repository root based on this module's location."""
    return Path(__file__).resolve().parents[3]


def historical_data_path(root: Path | None = None) -> Path:
    """Prefer the local processed dataset, falling back to the public bundle."""
    project = root.resolve() if root is not None else project_root()
    local_path = project / "data" / "processed" / HISTORICAL_FILENAME
    if local_path.is_file():
        return local_path
    return project / "deployment_data" / HISTORICAL_FILENAME


def load_historical_data(path: Path | str | None = None) -> pd.DataFrame:
    """Load and validate the merged historical CSV without modifying its source."""
    source = historical_data_path() if path is None else Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Historical dataset is not available: {source}")

    try:
        columns = pd.read_csv(source, nrows=0).columns
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Historical dataset has no CSV header: {source}") from exc
    missing_columns = [column for column in HISTORICAL_COLUMNS if column not in columns]
    if missing_columns:
        raise ValueError(
            "Historical dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    data = pd.read_csv(source, usecols=list(HISTORICAL_COLUMNS))
    data = data.loc[:, HISTORICAL_COLUMNS].copy()
    if data.empty:
        raise ValueError("Historical dataset contains no records.")

    timestamps = pd.to_datetime(data["time"], utc=True, errors="coerce")
    invalid_timestamps = int(timestamps.isna().sum())
    if invalid_timestamps:
        raise ValueError(
            f"Historical dataset contains {invalid_timestamps} invalid timestamp(s)."
        )
    if timestamps.duplicated().any():
        raise ValueError("Historical dataset contains duplicate timestamps.")
    data["time"] = timestamps

    for column in NUMERIC_COLUMNS:
        if pd.api.types.is_bool_dtype(data[column]):
            raise ValueError(f"Historical column '{column}' must be numeric.")
        try:
            values = pd.to_numeric(data[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Historical column '{column}' contains non-numeric values."
            ) from exc
        numeric_values = values.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(numeric_values).any():
            raise ValueError(f"Historical column '{column}' contains infinite values.")
        data[column] = values

    return data.sort_values("time").reset_index(drop=True)


def _utc_day(value: date | datetime, name: str) -> pd.Timestamp:
    if isinstance(value, datetime):
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")
        else:
            timestamp = timestamp.tz_convert("UTC")
    elif isinstance(value, date):
        timestamp = pd.Timestamp(value).tz_localize("UTC")
    else:
        raise TypeError(f"{name} must be a date or datetime.")
    return timestamp.normalize()


def filter_date_range(
    data: pd.DataFrame,
    start_date: date | datetime,
    end_date: date | datetime,
) -> pd.DataFrame:
    """Return a copy containing all UTC timestamps on the inclusive date range."""
    if "time" not in data.columns or not isinstance(data["time"].dtype, pd.DatetimeTZDtype):
        raise ValueError("Historical data must contain timezone-aware timestamps.")
    if str(data["time"].dt.tz) != "UTC":
        raise ValueError("Historical timestamps must use UTC.")

    start = _utc_day(start_date, "start_date")
    end = _utc_day(end_date, "end_date")
    if start > end:
        raise ValueError("start_date must not be after end_date.")

    return data.loc[
        (data["time"] >= start) & (data["time"] < end + pd.Timedelta(days=1))
    ].copy()


def prepare_chart_data(data: pd.DataFrame, column: str) -> pd.DataFrame:
    """Prepare a chart's UTC time/value columns, excluding missing or non-finite values."""
    if column not in data.columns:
        raise ValueError(f"Historical data does not contain '{column}'.")
    if "time" not in data.columns:
        raise ValueError("Historical data does not contain timestamps.")

    values = pd.to_numeric(data[column], errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
        copy=True,
    )
    valid = np.isfinite(values)
    return pd.DataFrame(
        {
            "time": data.loc[valid, "time"].to_numpy(copy=True),
            "value": values[valid],
        }
    ).reset_index(drop=True)
