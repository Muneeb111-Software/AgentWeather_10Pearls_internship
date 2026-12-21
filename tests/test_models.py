"""Unit tests for AgentWeather Phase 4 baseline infrastructure and metrics."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.features.build_features import build_full_feature_timeline
from agentweather.models.baselines import (
    RainClimatologyBaseline,
    predict_persistence,
    predict_seasonal_naive,
)
from agentweather.models.config import (
    FINAL_FEATURE_COLUMNS,
    FINAL_TARGET_COLUMNS,
    HORIZONS,
    TARGET_COLUMNS_BY_NAME,
    TARGETS,
    TRAIN_WARMUP_ROWS,
)
from agentweather.models.data_loader import load_and_align_split
from agentweather.models.metrics import (
    circular_angular_error_deg,
    compute_circular_metrics,
    compute_probability_metrics,
    compute_regression_metrics,
    normalize_degrees,
    reconstruct_wind_direction_deg,
)
from agentweather.preprocessing.prepare_forecasting_targets import build_full_horizon_targets


def make_synthetic_base(
    start: str = "2024-01-01 00:00:00",
    periods: int = 300,
) -> pd.DataFrame:
    """Create a synthetic merged base DataFrame matching the 15-column UTC schema."""
    times = pd.date_range(start=start, periods=periods, freq="h", tz="UTC")
    idx = np.arange(periods, dtype=float)
    precip = np.where(idx % 5 == 0, 0.5 + (idx % 4) * 0.2, 0.0)
    rain_flag = (precip >= 0.1).astype("int64")
    return pd.DataFrame({
        "time": times,
        "temperature_2m": 12.0 + 6.0 * np.sin(2.0 * np.pi * idx / 24.0) + 0.01 * idx,
        "relative_humidity_2m": (45 + (idx % 50)).astype("int64"),
        "precipitation": precip,
        "pressure_msl": 1012.0 + np.cos(2.0 * np.pi * idx / 12.0),
        "cloud_cover": ((idx * 11) % 101).astype("int64"),
        "wind_speed_10m": 0.5 + (idx % 7) * 0.8,
        "wind_direction_10m": ((idx * 23) % 360 + 1).astype("int64"),
        "wind_gusts_10m": 2.0 + (idx % 9) * 0.9,
        "pm2_5": 18.0 + (idx % 25) * 1.2,
        "pm10": 30.0 + (idx % 35) * 1.5,
        "us_aqi": (60 + (idx % 80)).astype("int64"),
        "uv_index": np.maximum(0.0, 5.0 * np.sin(2.0 * np.pi * idx / 24.0)),
        "uv_index_clear_sky": np.maximum(0.0, 6.0 * np.sin(2.0 * np.pi * idx / 24.0)),
        "rain_flag": rain_flag,
    })


class TestPhase4Baselines(unittest.TestCase):
    """Tests for Phase 4 data loading, metrics, baselines, and leakage safety."""

    def test_01_and_02_alignment_and_warmup_removal(self) -> None:
        base = make_synthetic_base(periods=260)
        full_feat = build_full_feature_timeline(base, expected_records=260)
        full_tgt = build_full_horizon_targets(base, expected_records=260)

        # Keep first 220 rows (so h01..h24 are non-NaN and first 168 rows are warm-up)
        feat_slice = full_feat.iloc[:220].copy()
        tgt_slice = full_tgt.iloc[:220].copy()
        for h in HORIZONS:
            tgt_slice[f"rain_flag_h{h:02d}"] = tgt_slice[f"rain_flag_h{h:02d}"].astype("int64")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            f_path = tmp / "feat.csv"
            t_path = tmp / "tgt.csv"
            feat_slice.to_csv(f_path, index=False)
            tgt_slice.to_csv(t_path, index=False)

            x_tr, y_tr = load_and_align_split(
                features_path=f_path,
                targets_path=t_path,
                split_name="synthetic_train",
                expected_raw_rows=220,
                expected_start=feat_slice["origin_time"].iloc[0],
                expected_end=feat_slice["origin_time"].iloc[-1],
                drop_warmup_rows=TRAIN_WARMUP_ROWS,
                expected_usable_start=feat_slice["origin_time"].iloc[TRAIN_WARMUP_ROWS],
            )
            self.assertEqual(len(x_tr), 220 - TRAIN_WARMUP_ROWS)
            self.assertEqual(len(y_tr), 220 - TRAIN_WARMUP_ROWS)
            self.assertTrue(x_tr["origin_time"].equals(y_tr["origin_time"]))
            self.assertFalse(x_tr.isna().any().any())
            self.assertFalse(y_tr.isna().any().any())

    def test_03_h01_through_h24_column_mapping(self) -> None:
        self.assertEqual(len(TARGETS), 8)
        self.assertEqual(HORIZONS, list(range(1, 25)))
        for target in TARGETS:
            cols = TARGET_COLUMNS_BY_NAME[target]
            self.assertEqual(len(cols), 24)
            self.assertEqual(cols[0], f"{target}_h01")
            self.assertEqual(cols[-1], f"{target}_h24")
            for col in cols:
                self.assertIn(col, FINAL_TARGET_COLUMNS)

    def test_04_persistence_baseline(self) -> None:
        base = make_synthetic_base(periods=220)
        feat = build_full_feature_timeline(base, expected_records=220).iloc[168:175].reset_index(drop=True)

        # Continuous target
        temp_pred = predict_persistence(feat, "temperature_2m")
        self.assertEqual(temp_pred.shape, (7, 24))
        for h_idx in range(24):
            np.testing.assert_allclose(temp_pred[:, h_idx], feat["temperature_2m"].to_numpy())

        # Rain flag probability
        rain_pred = predict_persistence(feat, "rain_flag")
        self.assertEqual(rain_pred.shape, (7, 24))
        for h_idx in range(24):
            np.testing.assert_allclose(rain_pred[:, h_idx], feat["rain_flag"].to_numpy(dtype=float))

        # Circular wind direction reconstructed from sin/cos
        wdir_pred = predict_persistence(feat, "wind_direction_10m")
        expected_wdir = reconstruct_wind_direction_deg(feat["wind_dir_sin"], feat["wind_dir_cos"])
        for h_idx in range(24):
            np.testing.assert_allclose(wdir_pred[:, h_idx], expected_wdir)

    def test_05_seasonal_naive_timestamp_mapping(self) -> None:
        base = make_synthetic_base(periods=100)
        origins = base["time"].iloc[48:53].reset_index(drop=True)

        pred_temp = predict_seasonal_naive(origins, base, "temperature_2m")
        self.assertEqual(pred_temp.shape, (5, 24))

        base_idx = base.set_index("time")
        for row_i, t0 in enumerate(origins):
            # h=1 -> t0 - 23h; h=24 -> t0
            self.assertAlmostEqual(
                pred_temp[row_i, 0],
                base_idx.loc[t0 - pd.Timedelta(hours=23), "temperature_2m"],
            )
            self.assertAlmostEqual(
                pred_temp[row_i, 23],
                base_idx.loc[t0, "temperature_2m"],
            )

        pred_wdir = predict_seasonal_naive(origins, base, "wind_direction_10m")
        self.assertTrue(((pred_wdir >= 0.0) & (pred_wdir < 360.0)).all())

    def test_06_seasonal_naive_never_reads_after_t0(self) -> None:
        base_orig = make_synthetic_base(periods=100)
        base_pert = base_orig.copy()
        t0 = base_orig["time"].iloc[60]

        # Perturb all rows strictly after t0
        future_mask = base_pert["time"] > t0
        for col in ["temperature_2m", "us_aqi", "precipitation", "wind_direction_10m"]:
            base_pert.loc[future_mask, col] = 99.0 if col != "wind_direction_10m" else 180

        origins = base_orig["time"].iloc[30:61].reset_index(drop=True)
        for target in ["temperature_2m", "us_aqi", "precipitation", "wind_direction_10m"]:
            pred_orig = predict_seasonal_naive(origins, base_orig, target)
            pred_pert = predict_seasonal_naive(origins, base_pert, target)
            np.testing.assert_array_equal(pred_orig, pred_pert)

    def test_07_and_08_rain_climatology_training_only_and_pkt_conversion(self) -> None:
        # Build 48 training hours + 48 validation hours
        times = pd.date_range("2024-01-01 00:00:00", periods=96, freq="h", tz="UTC")
        df = pd.DataFrame({
            "time": times,
            "rain_flag": np.zeros(96, dtype="int64"),
        })
        # Set rain_flag=1 ONLY at 19:00 UTC == 00:00 PKT on the first 48 hours (train window)
        train_end = pd.Timestamp("2024-01-02 23:00:00", tz="UTC")
        pkt_hours = df["time"].dt.tz_convert("Asia/Karachi").dt.hour
        df.loc[(df["time"] <= train_end) & (pkt_hours == 0), "rain_flag"] = 1
        # Corrupt validation rows (> train_end) to all 1s — must NOT affect climatology fit
        df.loc[df["time"] > train_end, "rain_flag"] = 1

        clim = RainClimatologyBaseline().fit(
            df,
            obs_start_utc=pd.Timestamp("2024-01-01 00:00:00", tz="UTC"),
            obs_end_utc=train_end,
        )
        self.assertEqual(clim.n_unique_observations, 48)
        # 2 wet hours out of 48 unique hours
        self.assertAlmostEqual(clim.overall_prob, 2.0 / 48.0, places=12)
        self.assertAlmostEqual(clim.pkt_hour_probs[0], 1.0, places=12)
        self.assertAlmostEqual(clim.pkt_hour_probs[1], 0.0, places=12)

        # Origin 2024-01-03 18:00 UTC: h=1 is 19:00 UTC == 00:00 PKT (prob=1.0), h=2 is 01:00 PKT (prob=0.0)
        val_origin = pd.Series([pd.Timestamp("2024-01-03 18:00:00", tz="UTC")])
        pkt_preds = clim.predict_pkt_hourly(val_origin)
        self.assertEqual(pkt_preds.shape, (1, 24))
        self.assertAlmostEqual(pkt_preds[0, 0], 1.0, places=12)
        self.assertAlmostEqual(pkt_preds[0, 1], 0.0, places=12)

    def test_09_brier_log_loss_and_single_class_roc_auc(self) -> None:
        y_true = np.array([0, 1, 0, 1])
        y_prob = np.array([0.0, 1.0, 0.2, 0.8])
        metrics = compute_probability_metrics(y_true, y_prob)
        expected_brier = np.mean((y_prob - y_true) ** 2)
        self.assertAlmostEqual(metrics["brier_score"], expected_brier, places=12)
        self.assertTrue(np.isfinite(metrics["log_loss"]))
        self.assertAlmostEqual(metrics["roc_auc"], 1.0, places=12)
        self.assertAlmostEqual(metrics["pr_auc"], 1.0, places=12)

        # Single class subset must safely return NaN ROC-AUC instead of raising
        single_metrics = compute_probability_metrics(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))
        self.assertTrue(np.isnan(single_metrics["roc_auc"]))
        self.assertTrue(np.isnan(single_metrics["pr_auc"]))

    def test_10_and_11_circular_wind_metrics_and_reconstruction(self) -> None:
        # Normalization into [0, 360)
        norm = normalize_degrees(np.array([-10.0, 0.0, 360.0, 361.0]))
        np.testing.assert_allclose(norm, [350.0, 0.0, 0.0, 1.0])

        # Reconstruction from sin/cos via atan2
        angles = np.array([0.0, 90.0, 180.0, 270.0, 359.0])
        rad = np.deg2rad(angles)
        reconstructed = reconstruct_wind_direction_deg(np.sin(rad), np.cos(rad))
        np.testing.assert_allclose(reconstructed, angles, atol=1e-10)

        # 359 vs 1 -> 2 deg; 0 vs 360 -> 0 deg
        errs = circular_angular_error_deg(np.array([359.0, 0.0]), np.array([1.0, 360.0]))
        np.testing.assert_allclose(errs, [2.0, 0.0], atol=1e-12)

        cmetrics = compute_circular_metrics(
            np.array([359.0, 10.0]),
            np.array([1.0, 14.0]),
            wind_speed=np.array([0.5, 5.0]),
            calm_threshold=1.0,
        )
        self.assertAlmostEqual(cmetrics["circular_mae_deg"], 3.0, places=12)
        self.assertAlmostEqual(cmetrics["non_calm_circular_mae_deg"], 4.0, places=12)
        self.assertEqual(cmetrics["calm_count"], 1.0)

        reg = compute_regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
        self.assertEqual(reg["mae"], 0.0)
        self.assertEqual(reg["rmse"], 0.0)
        self.assertEqual(reg["r2"], 1.0)

    def test_12_invalid_or_missing_data_rejection(self) -> None:
        base = make_synthetic_base(periods=260)
        full_feat = build_full_feature_timeline(base, expected_records=260).iloc[:200].copy()
        full_tgt = build_full_horizon_targets(base, expected_records=260).iloc[:200].copy()
        for h in HORIZONS:
            full_tgt[f"rain_flag_h{h:02d}"] = full_tgt[f"rain_flag_h{h:02d}"].astype("int64")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            f_path = tmp / "feat.csv"
            t_path = tmp / "tgt.csv"

            # Case A: Post-warmup NaN rejected
            bad_feat = full_feat.copy()
            bad_feat.loc[180, "temperature_2m"] = np.nan
            bad_feat.to_csv(f_path, index=False)
            full_tgt.to_csv(t_path, index=False)
            with self.assertRaises(ValueError):
                load_and_align_split(
                    f_path, t_path, "bad_nan", 200,
                    full_feat["origin_time"].iloc[0], full_feat["origin_time"].iloc[-1],
                    drop_warmup_rows=TRAIN_WARMUP_ROWS,
                )

            # Case B: Mismatched origin_time rejected
            bad_tgt = full_tgt.copy()
            bad_tgt["origin_time"] = bad_tgt["origin_time"] + pd.Timedelta(hours=1)
            full_feat.to_csv(f_path, index=False)
            bad_tgt.to_csv(t_path, index=False)
            with self.assertRaises(ValueError):
                load_and_align_split(
                    f_path, t_path, "bad_align", 200,
                    full_feat["origin_time"].iloc[0], full_feat["origin_time"].iloc[-1],
                    drop_warmup_rows=TRAIN_WARMUP_ROWS,
                )

            # Case C: Infinite value rejected
            inf_feat = full_feat.copy()
            inf_feat.loc[180, "pm2_5"] = np.inf
            inf_feat.to_csv(f_path, index=False)
            full_tgt.to_csv(t_path, index=False)
            with self.assertRaises(ValueError):
                load_and_align_split(
                    f_path, t_path, "bad_inf", 200,
                    full_feat["origin_time"].iloc[0], full_feat["origin_time"].iloc[-1],
                    drop_warmup_rows=TRAIN_WARMUP_ROWS,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
