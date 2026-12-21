"""Unit tests for Phase 4 Step 2 horizon-conditioned linear forecasting models."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.features.build_features import build_full_feature_timeline
from agentweather.models.config import (
    HORIZON_FEATURE_COLUMNS,
    HORIZONS,
    PKT_TIMEZONE,
    RANDOM_STATE,
    TRAIN_WARMUP_ROWS,
)
from agentweather.models.horizon_dataset import (
    assert_disjoint_origins,
    build_long_horizon_features,
    build_long_horizon_targets,
    build_long_wind_targets_sincos,
    reshape_long_predictions_to_matrix,
)
from agentweather.models.metrics import circular_angular_error_deg
from agentweather.models.train_linear import (
    LinearModelSpec,
    build_estimator,
    predict_with_postprocessing,
    train_and_evaluate_linear_models,
)
from agentweather.preprocessing.prepare_forecasting_targets import build_full_horizon_targets
from tests.test_models import make_synthetic_base


def make_synthetic_splits(n_train_raw: int = 230, n_val: int = 48) -> dict[str, pd.DataFrame]:
    """Create small synthetic train/validation splits aligned with base schema."""
    total_periods = n_train_raw + 24 + n_val + 48
    base = make_synthetic_base(start="2024-01-01 00:00:00", periods=total_periods)

    full_feat = build_full_feature_timeline(base, expected_records=total_periods)
    full_tgt = build_full_horizon_targets(base, expected_records=total_periods)

    x_train = full_feat.iloc[TRAIN_WARMUP_ROWS:n_train_raw].reset_index(drop=True)
    y_train = full_tgt.iloc[TRAIN_WARMUP_ROWS:n_train_raw].reset_index(drop=True)

    val_start = n_train_raw + 24
    val_end = val_start + n_val
    x_val = full_feat.iloc[val_start:val_end].reset_index(drop=True)
    y_val = full_tgt.iloc[val_start:val_end].reset_index(drop=True)

    for h in HORIZONS:
        col = f"rain_flag_h{h:02d}"
        y_train[col] = y_train[col].astype("int64")
        y_val[col] = y_val[col].astype("int64")

    return {
        "X_train": x_train,
        "y_train": y_train,
        "X_val": x_val,
        "y_val": y_val,
        "base_df": base,
    }


class TestLinearModels(unittest.TestCase):
    """Verify Step 2 long-format expansion, leakage controls, transforms, and persistence."""

    def test_01_long_format_expansion_and_target_hour_pkt(self) -> None:
        splits = make_synthetic_splits()
        x_val = splits["X_val"].iloc[:3].copy()
        x_long, meta = build_long_horizon_features(x_val)

        self.assertEqual(x_long.shape, (3 * 24, 94))
        self.assertEqual(list(x_long.columns), HORIZON_FEATURE_COLUMNS)
        self.assertEqual(meta.shape, (72, 3))

        # Check row 0 (origin 0, h=1) and row 23 (origin 0, h=24)
        self.assertEqual(x_long.loc[0, "horizon"], 1.0)
        self.assertEqual(x_long.loc[23, "horizon"], 24.0)

        t_h01 = x_val.loc[0, "origin_time"] + pd.Timedelta(hours=1)
        pkt_h01 = t_h01.tz_convert(PKT_TIMEZONE).hour
        self.assertAlmostEqual(x_long.loc[0, "target_hour_sin_pkt"], np.sin(2.0 * np.pi * pkt_h01 / 24.0), places=12)
        self.assertAlmostEqual(x_long.loc[0, "target_hour_cos_pkt"], np.cos(2.0 * np.pi * pkt_h01 / 24.0), places=12)

    def test_02_disjoint_train_val_origins_enforced(self) -> None:
        t1 = pd.Series(pd.date_range("2024-01-01 00:00", periods=5, freq="h", tz="UTC"))
        t2 = pd.Series(pd.date_range("2024-01-01 04:00", periods=5, freq="h", tz="UTC"))
        with self.assertRaises(ValueError):
            assert_disjoint_origins(t1, t2)

        t3 = pd.Series(pd.date_range("2024-01-02 00:00", periods=5, freq="h", tz="UTC"))
        assert_disjoint_origins(t1, t3)

    def test_03_scaler_fits_on_training_only(self) -> None:
        splits = make_synthetic_splits()
        x_tr_long, _ = build_long_horizon_features(splits["X_train"])
        y_tr_long = build_long_horizon_targets(splits["y_train"], "temperature_2m")

        # Create validation features with extreme outliers — must NOT affect fitted scaler
        x_val_extreme = splits["X_val"].copy()
        x_val_extreme["temperature_2m"] = 9999.0
        x_val_long, _ = build_long_horizon_features(x_val_extreme)

        spec = LinearModelSpec(
            target="temperature_2m",
            model_name="ridge_raw",
            model_type="Ridge",
            target_transform="none",
            inverse_transform="none",
            post_processing="none",
        )
        est = build_estimator(spec)
        est.fit(x_tr_long, y_tr_long)
        scaler = est.named_steps["scaler"]

        np.testing.assert_allclose(scaler.mean_, x_tr_long.to_numpy(dtype=float).mean(axis=0), rtol=1e-10)
        # Predict on extreme val does not alter scaler mean
        _ = est.predict(x_val_long)
        np.testing.assert_allclose(scaler.mean_, x_tr_long.to_numpy(dtype=float).mean(axis=0), rtol=1e-10)

    def test_04_log1p_expm1_inversion_and_clipping(self) -> None:
        splits = make_synthetic_splits()
        x_tr_long, _ = build_long_horizon_features(splits["X_train"])
        x_val_long, _ = build_long_horizon_features(splits["X_val"])
        y_tr_precip = build_long_horizon_targets(splits["y_train"], "precipitation")

        spec_log = LinearModelSpec(
            target="precipitation",
            model_name="ridge_log1p",
            model_type="TransformedTargetRegressor(Ridge)",
            target_transform="log1p",
            inverse_transform="expm1",
            post_processing="clip >= 0.0",
            clip_min=0.0,
        )
        est = build_estimator(spec_log)
        est.fit(x_tr_long, y_tr_precip)

        # Verify inner regressor predicted in log1p space and outer apply expm1
        inner_pred = est.regressor_.predict(x_val_long)
        outer_pred = est.predict(x_val_long)
        np.testing.assert_allclose(outer_pred, np.expm1(inner_pred), rtol=1e-10, atol=1e-12)

        # Post-processing enforces non-negative predictions
        pred_mat = predict_with_postprocessing(est, x_val_long, spec_log, n_origins=len(splits["X_val"]))
        self.assertEqual(pred_mat.shape, (len(splits["X_val"]), 24))
        self.assertTrue((pred_mat >= 0.0).all())

    def test_05_humidity_clipping(self) -> None:
        class _DummyExtremeEstimator:
            def predict(self, x: pd.DataFrame) -> np.ndarray:
                vals = np.zeros(len(x), dtype=float)
                vals[0] = -15.0
                vals[1] = 125.0
                vals[2:] = 55.0
                return vals

        spec_rh = LinearModelSpec(
            target="relative_humidity_2m",
            model_name="ridge_raw",
            model_type="Ridge",
            target_transform="none",
            inverse_transform="none",
            post_processing="clip [0.0, 100.0]",
            clip_min=0.0,
            clip_max=100.0,
        )
        x_dummy = pd.DataFrame(np.zeros((24, len(HORIZON_FEATURE_COLUMNS))), columns=HORIZON_FEATURE_COLUMNS)
        mat = predict_with_postprocessing(_DummyExtremeEstimator(), x_dummy, spec_rh, n_origins=1)
        self.assertEqual(mat[0, 0], 0.0)
        self.assertEqual(mat[0, 1], 100.0)
        self.assertEqual(mat[0, 2], 55.0)

    def test_06_wind_direction_sincos_reconstruction(self) -> None:
        splits = make_synthetic_splits()
        x_tr_long, _ = build_long_horizon_features(splits["X_train"])
        x_val_long, _ = build_long_horizon_features(splits["X_val"])
        y_tr_sincos, _ = build_long_wind_targets_sincos(splits["y_train"])

        spec = LinearModelSpec(
            target="wind_direction_10m",
            model_name="ridge_sincos",
            model_type="Ridge(multioutput=[sin, cos])",
            target_transform="deg_to_sin_cos",
            inverse_transform="atan2_mod_360",
            post_processing="normalize [0, 360)",
        )
        est = build_estimator(spec)
        est.fit(x_tr_long, y_tr_sincos)

        pred_mat = predict_with_postprocessing(est, x_val_long, spec, n_origins=len(splits["X_val"]))
        self.assertEqual(pred_mat.shape, (len(splits["X_val"]), 24))
        self.assertTrue(((pred_mat >= 0.0) & (pred_mat < 360.0)).all())

        # Verify circular angular error is finite and in [0, 180]
        true_deg = build_long_horizon_targets(splits["y_val"], "wind_direction_10m")
        errs = circular_angular_error_deg(true_deg, pred_mat.ravel())
        self.assertTrue(((errs >= 0.0) & (errs <= 180.0)).all())

    def test_07_prediction_alignment_and_reshape(self) -> None:
        splits = make_synthetic_splits()
        y_val = splits["y_val"]
        long_vals = build_long_horizon_targets(y_val, "us_aqi")
        mat = reshape_long_predictions_to_matrix(long_vals, n_origins=len(y_val))
        expected_mat = y_val[[f"us_aqi_h{h:02d}" for h in HORIZONS]].to_numpy(dtype=float)
        np.testing.assert_array_equal(mat, expected_mat)

    def test_08_end_to_end_save_load_and_val_label_isolation(self) -> None:
        splits = make_synthetic_splits()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_models = Path(tmpdir) / "models"
            overall_1, by_h_1, artifacts = train_and_evaluate_linear_models(splits, models_dir=tmp_models)

            self.assertEqual(len(overall_1), 12)
            self.assertEqual(len(by_h_1), 12 * 24)
            self.assertEqual(len(artifacts), 12)

            # Corrupt validation labels — saved model artifacts and predictions on X_val must be identical!
            splits_corrupt = {k: v.copy() for k, v in splits.items()}
            for col in splits_corrupt["y_val"].columns:
                if col != "origin_time":
                    splits_corrupt["y_val"][col] = 0 if "rain_flag" in col else 1234.0

            tmp_models_2 = Path(tmpdir) / "models_2"
            _, _, artifacts_2 = train_and_evaluate_linear_models(splits_corrupt, models_dir=tmp_models_2)

            x_val_long, _ = build_long_horizon_features(splits["X_val"])
            for (art1, meta1), (art2, meta2) in zip(artifacts, artifacts_2):
                m1 = joblib.load(art1)
                m2 = joblib.load(art2)
                if hasattr(m1, "predict_proba"):
                    np.testing.assert_allclose(m1.predict_proba(x_val_long), m2.predict_proba(x_val_long))
                else:
                    np.testing.assert_allclose(m1.predict(x_val_long), m2.predict(x_val_long))

                meta_dict = json.loads(meta1.read_text(encoding="utf-8"))
                self.assertEqual(meta_dict["random_state"], RANDOM_STATE)
                self.assertEqual(meta_dict["feature_columns"], HORIZON_FEATURE_COLUMNS)
                self.assertEqual(meta_dict["n_train_origins"], len(splits["X_train"]))
                self.assertEqual(meta_dict["n_val_origins"], len(splits["X_val"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
