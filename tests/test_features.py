"""Unit and leakage-prevention tests for AgentWeather Phase 3 feature engineering."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.features.build_features import (
    CALENDAR_FEATURES,
    CURRENT_ORIGIN_FEATURES,
    FEATURE_COLUMNS,
    FINAL_FEATURE_COLUMNS,
    INTERACTION_FEATURES,
    LAG_FEATURES,
    MAX_LAG_HOURS,
    ROLLING_FEATURES,
    SPLIT_CONFIGS,
    build_full_feature_timeline,
    check_outputs_do_not_exist,
    compute_calendar_features,
    compute_dew_point_depression,
    compute_wind_circular_features,
    filter_and_validate_split_features,
    save_feature_splits,
    validate_split_feature_dataframe,
)


def make_synthetic_base(
    start: str = "2024-01-01 00:00:00",
    periods: int = 240,
) -> pd.DataFrame:
    """Create a continuous hourly UTC synthetic dataset matching merged_base schema."""
    times = pd.date_range(start=start, periods=periods, freq="h", tz="UTC")
    idx = np.arange(periods, dtype=float)
    precip = np.where(idx % 6 == 0, 0.5 + (idx % 3) * 0.25, 0.0)
    rain_flag = (precip >= 0.1).astype("int64")
    return pd.DataFrame({
        "time": times,
        "temperature_2m": 15.0 + 5.0 * np.sin(2.0 * np.pi * idx / 24.0) + 0.01 * idx,
        "relative_humidity_2m": (50 + (idx % 45)).astype("int64"),
        "precipitation": precip,
        "pressure_msl": 1010.0 + np.cos(2.0 * np.pi * idx / 12.0) + 0.02 * idx,
        "cloud_cover": ((idx * 7) % 101).astype("int64"),
        "wind_speed_10m": 2.0 + (idx % 8) * 0.5,
        "wind_direction_10m": ((idx * 15) % 360 + 1).astype("int64"),
        "wind_gusts_10m": 4.0 + (idx % 10) * 0.8,
        "pm2_5": 20.0 + (idx % 30) * 1.1,
        "pm10": 35.0 + (idx % 40) * 1.3,
        "us_aqi": (70 + (idx % 60)).astype("int64"),
        "uv_index": np.maximum(0.0, 5.0 * np.sin(2.0 * np.pi * idx / 24.0)),
        "uv_index_clear_sky": np.maximum(0.0, 6.0 * np.sin(2.0 * np.pi * idx / 24.0)),
        "rain_flag": rain_flag,
    })


class TestBuildFeatures(unittest.TestCase):
    """Test suite for deterministic, leakage-free historical feature engineering."""

    def test_01_calendar_features_pkt(self) -> None:
        # 2024-06-01 19:00 UTC == 2024-06-02 00:00 PKT (Sunday, weekend)
        # 2024-06-02 20:00 UTC == 2024-06-03 01:00 PKT (Monday, weekday)
        utc_times = pd.Series(
            pd.to_datetime(
                ["2024-06-01 19:00:00+00:00", "2024-06-02 20:00:00+00:00"],
                utc=True,
            )
        )
        cal = compute_calendar_features(utc_times)

        # Sunday 00:00 PKT -> hour=0, dow=6 (Sunday), weekend=1
        self.assertAlmostEqual(cal["hour_sin_pkt"].iloc[0], 0.0, places=12)
        self.assertAlmostEqual(cal["hour_cos_pkt"].iloc[0], 1.0, places=12)
        self.assertEqual(cal["is_weekend_pkt"].iloc[0], 1)

        # Monday 01:00 PKT -> hour=1, dow=0 (Monday), weekend=0
        self.assertAlmostEqual(cal["hour_sin_pkt"].iloc[1], np.sin(2.0 * np.pi / 24.0), places=12)
        self.assertAlmostEqual(cal["hour_cos_pkt"].iloc[1], np.cos(2.0 * np.pi / 24.0), places=12)
        self.assertAlmostEqual(cal["dow_sin_pkt"].iloc[1], 0.0, places=12)
        self.assertAlmostEqual(cal["dow_cos_pkt"].iloc[1], 1.0, places=12)
        self.assertEqual(cal["is_weekend_pkt"].iloc[1], 0)

    def test_02_leap_year_annual_encoding_and_new_year_transition(self) -> None:
        # Use PKT timestamps by subtracting 5 hours from UTC so PKT dates are exact:
        # 2024-12-31 00:00 PKT (leap year, doy=366/366) -> 2024-12-30 19:00 UTC
        # 2025-01-01 00:00 PKT (non-leap, doy=1/365)   -> 2024-12-31 19:00 UTC
        # 2023-12-31 00:00 PKT (non-leap, doy=365/365) -> 2023-12-30 19:00 UTC
        utc_times = pd.Series(
            pd.to_datetime(
                [
                    "2024-12-30 19:00:00+00:00",
                    "2024-12-31 19:00:00+00:00",
                    "2023-12-30 19:00:00+00:00",
                ],
                utc=True,
            )
        )
        cal = compute_calendar_features(utc_times)

        # Leap year Dec 31: fraction = 365 / 366 -> sin(-2pi/366), cos(-2pi/366)
        self.assertAlmostEqual(cal["doy_sin_pkt"].iloc[0], np.sin(2.0 * np.pi * 365.0 / 366.0), places=12)
        self.assertAlmostEqual(cal["doy_cos_pkt"].iloc[0], np.cos(2.0 * np.pi * 365.0 / 366.0), places=12)

        # Jan 1: fraction = 0 -> sin=0, cos=1
        self.assertAlmostEqual(cal["doy_sin_pkt"].iloc[1], 0.0, places=12)
        self.assertAlmostEqual(cal["doy_cos_pkt"].iloc[1], 1.0, places=12)

        # Non-leap year Dec 31: fraction = 364 / 365
        self.assertAlmostEqual(cal["doy_sin_pkt"].iloc[2], np.sin(2.0 * np.pi * 364.0 / 365.0), places=12)
        self.assertAlmostEqual(cal["doy_cos_pkt"].iloc[2], np.cos(2.0 * np.pi * 364.0 / 365.0), places=12)

        # Transition from Dec 31 2024 to Jan 1 2025 is one step on unit circle (< 0.02 Euclidean distance)
        dist = np.hypot(
            cal["doy_sin_pkt"].iloc[1] - cal["doy_sin_pkt"].iloc[0],
            cal["doy_cos_pkt"].iloc[1] - cal["doy_cos_pkt"].iloc[0],
        )
        self.assertAlmostEqual(dist, 2.0 * np.sin(np.pi / 366.0), places=12)

    def test_03_circular_wind_direction_equivalence(self) -> None:
        angles = pd.Series([0, 360, 90, 180, 270])
        wind = compute_wind_circular_features(angles)
        self.assertAlmostEqual(wind["wind_dir_sin"].iloc[0], wind["wind_dir_sin"].iloc[1], places=12)
        self.assertAlmostEqual(wind["wind_dir_cos"].iloc[0], wind["wind_dir_cos"].iloc[1], places=12)
        self.assertAlmostEqual(wind["wind_dir_sin"].iloc[2], 1.0, places=12)
        self.assertAlmostEqual(wind["wind_dir_cos"].iloc[3], -1.0, places=12)
        self.assertNotIn("wind_direction_10m", FINAL_FEATURE_COLUMNS)

    def test_04_lag_calculations(self) -> None:
        base = make_synthetic_base(periods=200)
        feat = build_full_feature_timeline(base, expected_records=200)

        idx = 180
        self.assertEqual(feat.loc[idx, "us_aqi"], base.loc[idx, "us_aqi"])
        self.assertEqual(feat.loc[idx, "us_aqi_lag_1h"], base.loc[idx - 1, "us_aqi"])
        self.assertEqual(feat.loc[idx, "us_aqi_lag_3h"], base.loc[idx - 3, "us_aqi"])
        self.assertEqual(feat.loc[idx, "us_aqi_lag_6h"], base.loc[idx - 6, "us_aqi"])
        self.assertEqual(feat.loc[idx, "us_aqi_lag_24h"], base.loc[idx - 24, "us_aqi"])
        self.assertEqual(feat.loc[idx, "us_aqi_lag_168h"], base.loc[idx - 168, "us_aqi"])
        self.assertEqual(feat.loc[idx, "uv_index_lag_24h"], base.loc[idx - 24, "uv_index"])

    def test_05_rolling_calculations_include_t0(self) -> None:
        base = make_synthetic_base(periods=200)
        feat = build_full_feature_timeline(base, expected_records=200)

        idx = 180
        # 6h window ending at idx includes rows [idx-5 .. idx] (6 observations)
        expected_pm25_mean6 = base.loc[idx - 5 : idx, "pm2_5"].mean()
        self.assertAlmostEqual(feat.loc[idx, "pm2_5_roll_mean_6h"], expected_pm25_mean6, places=12)

        expected_precip_sum3 = base.loc[idx - 2 : idx, "precipitation"].sum()
        self.assertAlmostEqual(feat.loc[idx, "precipitation_roll_sum_3h"], expected_precip_sum3, places=12)

        expected_wet_24 = base.loc[idx - 23 : idx, "rain_flag"].sum()
        self.assertEqual(feat.loc[idx, "rain_flag_wet_hours_24h"], expected_wet_24)

        expected_temp_std24 = base.loc[idx - 23 : idx, "temperature_2m"].std()
        self.assertAlmostEqual(feat.loc[idx, "temperature_2m_roll_std_24h"], expected_temp_std24, places=12)

    def test_06_dew_point_safe_at_rh_zero(self) -> None:
        temp = pd.Series([0.0, 20.0, 35.0])
        rh = pd.Series([0, 0, 100])
        orig_rh = rh.copy()

        dpd = compute_dew_point_depression(temp, rh)
        self.assertTrue(np.isfinite(dpd).all())
        self.assertTrue((dpd.iloc[:2] > 0.0).all())
        self.assertAlmostEqual(dpd.iloc[2], 0.0, places=12)
        # Original RH must remain unmodified
        self.assertTrue(rh.equals(orig_rh))

    def test_07_interaction_features(self) -> None:
        base = make_synthetic_base(periods=200)
        # Inject one negative wind_gust_excess row (gust < wind_speed)
        base.loc[180, "wind_speed_10m"] = 12.0
        base.loc[180, "wind_gusts_10m"] = 10.5

        feat = build_full_feature_timeline(base, expected_records=200)
        idx = 180
        self.assertAlmostEqual(feat.loc[idx, "wind_gust_excess"], -1.5, places=12)
        self.assertAlmostEqual(
            feat.loc[idx, "uv_cloud_attenuation"],
            base.loc[idx, "uv_index_clear_sky"] - base.loc[idx, "uv_index"],
            places=12,
        )
        self.assertAlmostEqual(
            feat.loc[idx, "pressure_change_3h"],
            base.loc[idx, "pressure_msl"] - base.loc[idx - 3, "pressure_msl"],
            places=12,
        )
        self.assertAlmostEqual(
            feat.loc[idx, "pressure_change_24h"],
            base.loc[idx, "pressure_msl"] - base.loc[idx - 24, "pressure_msl"],
            places=12,
        )
        self.assertAlmostEqual(
            feat.loc[idx, "pm25_ventilation_ratio"],
            base.loc[idx, "pm2_5"] / (base.loc[idx, "wind_speed_10m"] + 1.0),
            places=12,
        )
        self.assertAlmostEqual(
            feat.loc[idx, "rh_pm25_interaction"],
            base.loc[idx, "relative_humidity_2m"] * base.loc[idx, "pm2_5"],
            places=12,
        )
        precip_sum_6 = base.loc[idx - 5 : idx, "precipitation"].sum()
        self.assertAlmostEqual(
            feat.loc[idx, "pm10_wet_washout_ratio"],
            base.loc[idx, "pm10"] / (1.0 + precip_sum_6),
            places=12,
        )

    def test_08_feature_counts_and_names(self) -> None:
        self.assertEqual(len(CALENDAR_FEATURES), 7)
        self.assertEqual(len(CURRENT_ORIGIN_FEATURES), 15)
        self.assertEqual(len(LAG_FEATURES), 32)
        self.assertEqual(len(ROLLING_FEATURES), 29)
        self.assertEqual(len(INTERACTION_FEATURES), 8)
        self.assertEqual(len(FEATURE_COLUMNS), 91)
        self.assertEqual(len(FINAL_FEATURE_COLUMNS), 92)
        self.assertEqual(FINAL_FEATURE_COLUMNS[0], "origin_time")
        self.assertEqual(len(set(FINAL_FEATURE_COLUMNS)), 92)

    def test_09_split_boundaries_and_alignment(self) -> None:
        # Build synthetic timeline covering exact 2022-08-05 to 2025-12-31 boundaries
        base = make_synthetic_base(start="2022-08-05 00:00:00", periods=29_880)
        full_features = build_full_feature_timeline(base)
        splits = filter_and_validate_split_features(full_features)

        self.assertEqual(splits["train"].shape, (15_984, 92))
        self.assertEqual(splits["validation"].shape, (5_088, 92))
        self.assertEqual(splits["test"].shape, (8_736, 92))

        self.assertEqual(splits["train"]["origin_time"].iloc[0], SPLIT_CONFIGS["train"]["start"])
        self.assertEqual(splits["train"]["origin_time"].iloc[-1], SPLIT_CONFIGS["train"]["end"])
        self.assertEqual(splits["validation"]["origin_time"].iloc[0], SPLIT_CONFIGS["validation"]["start"])
        self.assertEqual(splits["validation"]["origin_time"].iloc[-1], SPLIT_CONFIGS["validation"]["end"])
        self.assertEqual(splits["test"]["origin_time"].iloc[0], SPLIT_CONFIGS["test"]["start"])
        self.assertEqual(splits["test"]["origin_time"].iloc[-1], SPLIT_CONFIGS["test"]["end"])

        # Confirm purge gaps & 2025-12-31 tail are excluded
        all_origins = set(splits["train"]["origin_time"]) | set(splits["validation"]["origin_time"]) | set(splits["test"]["origin_time"])
        self.assertNotIn(pd.Timestamp("2024-06-01 00:00:00", tz="UTC"), all_origins)
        self.assertNotIn(pd.Timestamp("2024-12-31 00:00:00", tz="UTC"), all_origins)
        self.assertNotIn(pd.Timestamp("2025-12-31 00:00:00", tz="UTC"), all_origins)

    def test_10_warmup_nan_behavior(self) -> None:
        base = make_synthetic_base(periods=200)
        feat = build_full_feature_timeline(base, expected_records=200)

        # First 168 rows contain expected warm-up NaNs; row 168 onward must have zero NaNs
        self.assertTrue(feat.iloc[:MAX_LAG_HOURS].isna().any().any())
        self.assertFalse(feat.iloc[MAX_LAG_HOURS:].isna().any().any())
        self.assertTrue(pd.isna(feat.loc[167, "us_aqi_lag_168h"]))
        self.assertFalse(pd.isna(feat.loc[168, "us_aqi_lag_168h"]))

        # Validation rejects unexpected NaN after warm-up
        bad_feat = feat.copy()
        bad_feat.loc[180, "pm2_5_roll_mean_24h"] = np.nan
        with self.assertRaises(ValueError):
            validate_split_feature_dataframe(
                split_df=bad_feat,
                split_name="synthetic_train",
                start_ts=bad_feat["origin_time"].iloc[0],
                end_ts=bad_feat["origin_time"].iloc[-1],
                expected_rows=len(bad_feat),
                warmup_rows=MAX_LAG_HOURS,
            )

    def test_11_overwrite_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            paths = {
                "train": tmp / "features_train.csv",
                "validation": tmp / "features_val.csv",
                "test": tmp / "features_test.csv",
            }
            paths["validation"].write_text("existing", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                check_outputs_do_not_exist(paths)

            dummy_df = pd.DataFrame({"origin_time": []})
            with self.assertRaises(FileExistsError):
                save_feature_splits(
                    {"train": dummy_df, "validation": dummy_df, "test": dummy_df},
                    paths,
                )
            # Also confirm mocked Path.exists triggers overwrite protection without touching disk
            with patch.object(Path, "exists", return_value=True):
                with self.assertRaises(FileExistsError):
                    check_outputs_do_not_exist()

    def test_12_leakage_future_perturbation(self) -> None:
        base_orig = make_synthetic_base(periods=250)
        base_pert = base_orig.copy()

        # Perturb all rows strictly after origin index t0 = 200
        t0_idx = 200
        for col in [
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
        ]:
            if col == "rain_flag":
                base_pert.loc[t0_idx + 1 :, col] = 1 - base_pert.loc[t0_idx + 1 :, col]
            elif col == "wind_direction_10m":
                base_pert.loc[t0_idx + 1 :, col] = (base_pert.loc[t0_idx + 1 :, col] + 90) % 360
            else:
                base_pert.loc[t0_idx + 1 :, col] = base_pert.loc[t0_idx + 1 :, col] + 999

        feat_orig = build_full_feature_timeline(base_orig, expected_records=250)
        feat_pert = build_full_feature_timeline(base_pert, expected_records=250)

        # Every feature value at timestamps <= t0 must be identical
        pd.testing.assert_frame_equal(
            feat_orig.iloc[: t0_idx + 1],
            feat_pert.iloc[: t0_idx + 1],
            check_exact=True,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
