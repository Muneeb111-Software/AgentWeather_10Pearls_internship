"""Offline tests for the synthetic forecast input contract."""

import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.features.build_features import (  # noqa: E402
    BASE_REQUIRED_COLUMNS,
    build_full_feature_timeline,
)
from agentweather.ingestion.forecast_input import (  # noqa: E402
    EXPECTED_INPUT_RECORDS,
    ForecastInputSourceMetadata,
    ForecastInputValidationError,
    build_forecast_input_batch,
)

NOW_UTC = datetime(2025, 4, 10, 12, 30, tzinfo=timezone.utc)
CUTOFF_UTC = pd.Timestamp("2025-04-10T11:00:00Z")


def _source_frames(
    latest: pd.Timestamp = CUTOFF_UTC,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    times = pd.date_range(end=latest, periods=EXPECTED_INPUT_RECORDS, freq="h")
    idx = np.arange(EXPECTED_INPUT_RECORDS, dtype=float)
    weather = pd.DataFrame(
        {
            "time": times,
            "temperature_2m": 10.0 + idx / 100.0,
            "relative_humidity_2m": np.full(len(times), 55.0),
            "precipitation": np.zeros(len(times)),
            "rain": np.where(idx == 0, 0.099, np.where(idx == 1, 0.1, 0.0)),
            "pressure_msl": np.full(len(times), 1010.0),
            "cloud_cover": np.full(len(times), 40.0),
            "wind_speed_10m": np.full(len(times), 5.0),
            "wind_direction_10m": np.full(len(times), 180.0),
            "wind_gusts_10m": np.full(len(times), 8.0),
        }
    )
    air_quality = pd.DataFrame(
        {
            "time": times,
            "pm2_5": np.full(len(times), 20.0),
            "pm10": np.full(len(times), 35.0),
            "us_aqi": np.full(len(times), 70.0),
        }
    )
    uv = pd.DataFrame(
        {
            "time": times,
            "uv_index": np.full(len(times), 2.0),
            "uv_index_clear_sky": np.full(len(times), 3.0),
        }
    )
    return weather, air_quality, uv


def _source_metadata() -> dict[str, ForecastInputSourceMetadata]:
    retrieved = NOW_UTC - timedelta(minutes=2)
    return {
        source_name: ForecastInputSourceMetadata(
            source_id=f"synthetic-{source_name}",
            endpoint=f"https://synthetic.invalid/{source_name}",
            retrieved_at_utc=retrieved,
            requested_coordinates=(34.1688, 73.2215),
            returned_coordinates=(34.17, 73.22),
            model_or_domain="synthetic-test",
            known_limitations=("Synthetic data; no production compatibility claim.",),
        )
        for source_name in ("weather", "air_quality", "uv")
    }


def _build(
    weather: pd.DataFrame | None = None,
    air_quality: pd.DataFrame | None = None,
    uv: pd.DataFrame | None = None,
    *,
    now_utc: datetime = NOW_UTC,
    max_origin_staleness_hours: int = 1,
    metadata: dict[str, ForecastInputSourceMetadata] | None = None,
):
    default_weather, default_aq, default_uv = _source_frames()
    return build_forecast_input_batch(
        weather if weather is not None else default_weather,
        air_quality if air_quality is not None else default_aq,
        uv if uv is not None else default_uv,
        source_metadata=metadata if metadata is not None else _source_metadata(),
        now_utc=now_utc,
        max_origin_staleness_hours=max_origin_staleness_hours,
    )


class TestForecastInput(unittest.TestCase):
    """Verify source validation, origin freshness, exact alignment, and provenance."""

    def test_valid_window_merges_sources_and_derives_rain_flag_from_rain(self) -> None:
        weather, air_quality, uv = _source_frames()
        batch = _build(weather, air_quality, uv)

        self.assertEqual(len(batch.data), 169)
        self.assertEqual(list(batch.data.columns), BASE_REQUIRED_COLUMNS)
        self.assertEqual(batch.data["time"].iloc[0], CUTOFF_UTC - pd.Timedelta(hours=168))
        self.assertEqual(batch.data["time"].iloc[-1], CUTOFF_UTC)
        self.assertEqual(batch.origin_time_utc, CUTOFF_UTC)
        self.assertEqual(batch.data["rain_flag"].iloc[0], 0)
        self.assertEqual(batch.data["rain_flag"].iloc[1], 1)
        self.assertEqual(batch.data["precipitation"].iloc[0], 0.0)
        self.assertEqual(batch.data["rain_flag"].dtype, np.dtype("int64"))
        self.assertTrue(batch.provenance["validation_result"]["passed"])
        self.assertEqual(
            batch.provenance["sources"]["weather"]["source_id"],
            "synthetic-weather",
        )
        self.assertEqual(
            batch.provenance["sources"]["weather"]["requested_coordinates"],
            [34.1688, 73.2215],
        )
        self.assertEqual(
            batch.provenance["sources"]["uv"]["returned_coordinates"],
            [34.17, 73.22],
        )
        self.assertEqual(
            batch.provenance["sources"]["air_quality"]["latest_source_timestamp_utc"],
            "2025-04-10T11:00:00Z",
        )
        self.assertEqual(batch.provenance["freshness_hours"], 0)

    def test_staleness_limit_accepts_exact_boundary_and_rejects_beyond(self) -> None:
        accepted_latest = CUTOFF_UTC - pd.Timedelta(hours=1)
        accepted_frames = _source_frames(accepted_latest)
        accepted = _build(*accepted_frames)
        self.assertEqual(accepted.origin_time_utc, accepted_latest)
        self.assertEqual(accepted.provenance["freshness_hours"], 1)

        stale_frames = _source_frames(CUTOFF_UTC - pd.Timedelta(hours=2))
        with self.assertRaisesRegex(ForecastInputValidationError, "is stale by 2 hours"):
            _build(*stale_frames)

    def test_staleness_can_be_configured(self) -> None:
        latest = CUTOFF_UTC - pd.Timedelta(hours=2)
        batch = _build(
            *_source_frames(latest),
            max_origin_staleness_hours=2,
        )
        self.assertEqual(batch.provenance["max_origin_staleness_hours"], 2)
        with self.assertRaises(ForecastInputValidationError):
            _build(*_source_frames(latest), max_origin_staleness_hours=1)

    def test_each_source_must_contain_the_full_window_even_when_latest_matches(self) -> None:
        weather, air_quality, uv = _source_frames()
        weather = weather.iloc[1:].reset_index(drop=True)
        with self.assertRaisesRegex(ForecastInputValidationError, "exactly 169 records"):
            _build(weather, air_quality, uv)

    def test_later_source_latest_timestamp_is_rejected_not_silently_trimmed(self) -> None:
        weather, air_quality, uv = _source_frames()
        future = CUTOFF_UTC + pd.Timedelta(hours=1)
        weather.loc[len(weather)] = weather.iloc[-1].copy()
        weather.loc[len(weather) - 1, "time"] = future
        with self.assertRaisesRegex(ForecastInputValidationError, "future or incomplete-hour"):
            _build(weather, air_quality, uv)

    def test_source_newer_than_t0_is_not_silently_trimmed(self) -> None:
        weather, _, _ = _source_frames()
        air_quality, uv = _source_frames(CUTOFF_UTC - pd.Timedelta(hours=1))[1:]
        with self.assertRaisesRegex(ForecastInputValidationError, "exact UTC window"):
            _build(weather, air_quality, uv)

    def test_merged_window_produces_a_complete_phase3_origin_row(self) -> None:
        batch = _build()
        features = build_full_feature_timeline(batch.data, expected_records=169)

        self.assertEqual(features["origin_time"].iloc[-1], batch.origin_time_utc)
        self.assertFalse(features.iloc[-1].isna().any())

    def test_missing_duplicate_unordered_and_non_hour_timestamps_are_rejected(self) -> None:
        for mutation, expected in (
            (lambda df: df.drop(index=10).reset_index(drop=True), "exactly 169 records"),
            (
                lambda df: pd.concat([df, df.iloc[[10]]], ignore_index=True),
                "duplicate timestamps",
            ),
            (
                lambda df: df.iloc[::-1].reset_index(drop=True),
                "strictly increasing",
            ),
            (
                lambda df: df.assign(
                    time=df["time"].where(
                        df.index != 10,
                        df["time"] + pd.Timedelta(minutes=30),
                    )
                ),
                "non-hour timestamp",
            ),
        ):
            weather, air_quality, uv = _source_frames()
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(ForecastInputValidationError, expected):
                    _build(mutation(weather), air_quality, uv)

    def test_naive_and_non_utc_timestamps_are_rejected(self) -> None:
        weather, air_quality, uv = _source_frames()
        weather["time"] = weather["time"].dt.tz_localize(None)
        with self.assertRaisesRegex(ForecastInputValidationError, "UTC-aware"):
            _build(weather, air_quality, uv)

        weather, air_quality, uv = _source_frames()
        weather["time"] = weather["time"].dt.tz_convert("Asia/Karachi")
        with self.assertRaisesRegex(ForecastInputValidationError, "zero offset"):
            _build(weather, air_quality, uv)

    def test_missing_columns_values_non_finite_and_non_numeric_data_are_rejected(self) -> None:
        cases = (
            ("missing column", lambda df: df.drop(columns=["rain"]), "missing required column"),
            (
                "missing value",
                lambda df: df.assign(rain=df["rain"].mask(df.index == 0)),
                "contains missing values",
            ),
            (
                "infinite value",
                lambda df: df.assign(temperature_2m=df["temperature_2m"].mask(df.index == 0, np.inf)),
                "non-finite values",
            ),
            (
                "boolean value",
                lambda df: df.assign(rain=df["rain"].astype(bool)),
                "numeric non-boolean",
            ),
            (
                "string value",
                lambda df: df.assign(temperature_2m=df["temperature_2m"].astype(str)),
                "numeric non-boolean",
            ),
        )
        for name, mutate, expected in cases:
            weather, air_quality, uv = _source_frames()
            with self.subTest(name=name):
                with self.assertRaisesRegex(ForecastInputValidationError, expected):
                    _build(mutate(weather), air_quality, uv)

    def test_physical_bounds_are_enforced_for_each_source_variable(self) -> None:
        cases = (
            ("weather", "temperature_2m", -90.1),
            ("weather", "temperature_2m", 60.1),
            ("weather", "relative_humidity_2m", 100.1),
            ("weather", "precipitation", -0.1),
            ("weather", "rain", -0.1),
            ("weather", "pressure_msl", 799.9),
            ("weather", "pressure_msl", 1100.1),
            ("weather", "cloud_cover", -0.1),
            ("weather", "wind_speed_10m", -0.1),
            ("weather", "wind_direction_10m", 360.1),
            ("weather", "wind_gusts_10m", -0.1),
            ("air_quality", "pm2_5", -0.1),
            ("air_quality", "pm10", -0.1),
            ("air_quality", "us_aqi", -0.1),
            ("uv", "uv_index", -0.1),
            ("uv", "uv_index_clear_sky", -0.1),
        )
        for source_name, column, value in cases:
            with self.subTest(source=source_name, column=column, value=value):
                weather, air_quality, uv = _source_frames()
                frame = {
                    "weather": weather,
                    "air_quality": air_quality,
                    "uv": uv,
                }[source_name]
                frame.loc[0, column] = value
                with self.assertRaisesRegex(ForecastInputValidationError, column):
                    _build(weather, air_quality, uv)

    def test_invalid_freshness_configuration_and_current_time_are_rejected(self) -> None:
        for value in (-1, 1.5, True):
            with self.subTest(max_origin_staleness_hours=value):
                with self.assertRaises(ForecastInputValidationError):
                    _build(max_origin_staleness_hours=value)  # type: ignore[arg-type]

        with self.assertRaisesRegex(ForecastInputValidationError, "timezone-aware"):
            _build(now_utc=datetime(2025, 4, 10, 12, 30))
        with self.assertRaisesRegex(ForecastInputValidationError, "UTC offset"):
            _build(now_utc=datetime(2025, 4, 10, 17, 30, tzinfo=timezone(timedelta(hours=5))))

    def test_source_metadata_is_required_and_utc_aware(self) -> None:
        with self.assertRaisesRegex(ForecastInputValidationError, "exactly"):
            _build(metadata={})

        metadata = _source_metadata()
        metadata["uv"] = ForecastInputSourceMetadata(
            source_id="synthetic-uv",
            retrieved_at_utc=datetime(2025, 4, 10, 12, 30),
        )
        with self.assertRaisesRegex(ForecastInputValidationError, "retrieved_at_utc"):
            _build(metadata=metadata)


if __name__ == "__main__":
    unittest.main(verbosity=2)
