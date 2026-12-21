"""Unit tests for Phase 4 Step 3 tree-based forecasting models."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.models.config import (
    CIRCULAR_TARGET,
    HORIZON_FEATURE_COLUMNS,
    HORIZONS,
    PROBABILITY_TARGET,
    RANDOM_STATE,
)
from agentweather.models.horizon_dataset import (
    assert_disjoint_origins,
    build_long_horizon_features,
    build_long_horizon_targets,
    build_long_wind_targets_sincos,
)
from agentweather.models.metrics import circular_angular_error_deg
from agentweather.models.train_tree import (
    TREE_HYPERPARAMETERS,
    TreeModelSpec,
    build_tree_baseline_comparison,
    build_tree_estimator,
    extract_positive_class_probabilities,
    get_tree_model_specs,
    predict_tree_with_postprocessing,
    train_and_evaluate_tree_models,
)
from tests.test_linear_models import make_synthetic_splits

FAST_TEST_PARAMS = {
    "learning_rate": 0.1,
    "max_iter": 10,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 20,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": RANDOM_STATE,
}


class TestTreeModels(unittest.TestCase):
    """Verify Step 3 tree model configuration, leakage prevention, transforms, and persistence."""

    def test_01_model_construction_and_configuration(self) -> None:
        expected_params = {
            "learning_rate": 0.05,
            "max_iter": 150,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 50,
            "l2_regularization": 1.0,
            "early_stopping": False,
            "random_state": 42,
        }
        self.assertEqual(TREE_HYPERPARAMETERS, expected_params)

        specs = get_tree_model_specs()
        self.assertEqual(len(specs), 9)

        for spec in specs:
            est = build_tree_estimator(spec)
            if spec.target == PROBABILITY_TARGET:
                self.assertIsInstance(est, HistGradientBoostingClassifier)
                self.assertIsNone(est.class_weight)
                params = est.get_params()
            elif spec.target == CIRCULAR_TARGET:
                self.assertIsInstance(est, tuple)
                self.assertEqual(len(est), 2)
                self.assertIsInstance(est[0], HistGradientBoostingRegressor)
                self.assertIsInstance(est[1], HistGradientBoostingRegressor)
                params = est[0].get_params()
            elif spec.target_transform == "log1p":
                self.assertIsInstance(est, TransformedTargetRegressor)
                self.assertIsInstance(est.regressor, HistGradientBoostingRegressor)
                params = est.regressor.get_params()
            else:
                self.assertIsInstance(est, HistGradientBoostingRegressor)
                params = est.get_params()

            for key, val in expected_params.items():
                self.assertEqual(params[key], val)

    def test_02_disjoint_train_val_origins_enforced(self) -> None:
        t1 = pd.Series(pd.date_range("2024-01-01 00:00", periods=5, freq="h", tz="UTC"))
        t_overlap = pd.Series(pd.date_range("2024-01-01 04:00", periods=5, freq="h", tz="UTC"))
        with self.assertRaises(ValueError):
            assert_disjoint_origins(t1, t_overlap)

        splits = make_synthetic_splits()
        splits_overlap = {k: v.copy() for k, v in splits.items()}
        splits_overlap["X_val"]["origin_time"] = (
            splits_overlap["X_train"]["origin_time"].iloc[: len(splits_overlap["X_val"])].reset_index(drop=True)
        )
        splits_overlap["y_val"]["origin_time"] = splits_overlap["X_val"]["origin_time"]

        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError):
                train_and_evaluate_tree_models(
                    splits_overlap,
                    models_dir=Path(tmpdir),
                    hyperparameters=FAST_TEST_PARAMS,
                )

    def test_03_prediction_dimensions_and_horizon_alignment(self) -> None:
        splits = make_synthetic_splits()
        x_tr_long, _ = build_long_horizon_features(splits["X_train"])
        x_val_long, val_meta = build_long_horizon_features(splits["X_val"])
        y_tr = build_long_horizon_targets(splits["y_train"], "temperature_2m")

        spec = TreeModelSpec(
            target="temperature_2m",
            model_name="hist_gbr_raw",
            model_type="HistGradientBoostingRegressor",
            target_transform="none",
            inverse_transform="none",
            post_processing="none",
        )
        est = build_tree_estimator(spec, hyperparameters=FAST_TEST_PARAMS)
        est.fit(x_tr_long, y_tr)

        n_val = len(splits["X_val"])
        pred_mat = predict_tree_with_postprocessing(est, x_val_long, spec, n_origins=n_val)
        self.assertEqual(pred_mat.shape, (n_val, len(HORIZONS)))
        self.assertTrue(np.isfinite(pred_mat).all())
        self.assertEqual(val_meta["horizon"].iloc[:24].tolist(), HORIZONS)
        self.assertTrue(np.allclose(pred_mat[0, :], est.predict(x_val_long.iloc[:24])))

    def test_04_rain_probability_and_positive_class_selection(self) -> None:
        class _ReversedClassEstimator:
            classes_ = np.array([1, 0])

            def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
                probs = np.zeros((len(x), 2), dtype=float)
                probs[:, 0] = 0.85  # class 1
                probs[:, 1] = 0.15  # class 0
                return probs

        x_dummy = pd.DataFrame(np.zeros((24, len(HORIZON_FEATURE_COLUMNS))), columns=HORIZON_FEATURE_COLUMNS)
        probs = extract_positive_class_probabilities(_ReversedClassEstimator(), x_dummy)
        np.testing.assert_allclose(probs, 0.85)

        splits = make_synthetic_splits()
        x_tr_long, _ = build_long_horizon_features(splits["X_train"])
        x_val_long, _ = build_long_horizon_features(splits["X_val"])
        y_tr_rain = build_long_horizon_targets(splits["y_train"], "rain_flag")

        spec = TreeModelSpec(
            target="rain_flag",
            model_name="hist_gbc",
            model_type="HistGradientBoostingClassifier",
            target_transform="none",
            inverse_transform="none",
            post_processing="predict_proba[:, pos_class_idx]",
        )
        clf = build_tree_estimator(spec, hyperparameters=FAST_TEST_PARAMS)
        clf.fit(x_tr_long, y_tr_rain)
        pred_mat = predict_tree_with_postprocessing(clf, x_val_long, spec, n_origins=len(splits["X_val"]))
        self.assertEqual(pred_mat.shape, (len(splits["X_val"]), 24))
        self.assertTrue(((pred_mat >= 0.0) & (pred_mat <= 1.0)).all())

    def test_05_precipitation_log1p_expm1_and_nonnegativity(self) -> None:
        splits = make_synthetic_splits()
        x_tr_long, _ = build_long_horizon_features(splits["X_train"])
        x_val_long, _ = build_long_horizon_features(splits["X_val"])
        y_tr_precip = build_long_horizon_targets(splits["y_train"], "precipitation")

        spec_log = TreeModelSpec(
            target="precipitation",
            model_name="hist_gbr_log1p",
            model_type="TransformedTargetRegressor(HistGradientBoostingRegressor)",
            target_transform="log1p",
            inverse_transform="expm1",
            post_processing="clip >= 0.0",
            clip_min=0.0,
        )
        est = build_tree_estimator(spec_log, hyperparameters=FAST_TEST_PARAMS)
        est.fit(x_tr_long, y_tr_precip)

        inner_pred = est.regressor_.predict(x_val_long)
        outer_pred = est.predict(x_val_long)
        np.testing.assert_allclose(outer_pred, np.expm1(inner_pred), rtol=1e-10, atol=1e-12)

        pred_mat = predict_tree_with_postprocessing(est, x_val_long, spec_log, n_origins=len(splits["X_val"]))
        self.assertTrue((pred_mat >= 0.0).all())

    def test_06_nonnegative_constraints_and_humidity_clipping(self) -> None:
        class _DummyExtremeRegressor:
            def predict(self, x: pd.DataFrame) -> np.ndarray:
                vals = np.full(len(x), 42.0, dtype=float)
                vals[0] = -8.5
                vals[1] = 123.4
                return vals

        x_dummy = pd.DataFrame(np.zeros((24, len(HORIZON_FEATURE_COLUMNS))), columns=HORIZON_FEATURE_COLUMNS)

        for target in ("precipitation", "uv_index", "wind_speed_10m"):
            spec_nn = TreeModelSpec(
                target=target,
                model_name="hist_gbr_raw",
                model_type="HistGradientBoostingRegressor",
                target_transform="none",
                inverse_transform="none",
                post_processing="clip >= 0.0",
                clip_min=0.0,
            )
            mat = predict_tree_with_postprocessing(_DummyExtremeRegressor(), x_dummy, spec_nn, n_origins=1)
            self.assertEqual(mat[0, 0], 0.0)
            self.assertEqual(mat[0, 1], 123.4)

        spec_rh = TreeModelSpec(
            target="relative_humidity_2m",
            model_name="hist_gbr_raw",
            model_type="HistGradientBoostingRegressor",
            target_transform="none",
            inverse_transform="none",
            post_processing="clip [0.0, 100.0]",
            clip_min=0.0,
            clip_max=100.0,
        )
        mat_rh = predict_tree_with_postprocessing(_DummyExtremeRegressor(), x_dummy, spec_rh, n_origins=1)
        self.assertEqual(mat_rh[0, 0], 0.0)
        self.assertEqual(mat_rh[0, 1], 100.0)
        self.assertEqual(mat_rh[0, 2], 42.0)

    def test_07_wind_sincos_conversion_and_circular_reconstruction(self) -> None:
        splits = make_synthetic_splits()
        sincos, raw_deg = build_long_wind_targets_sincos(splits["y_train"])
        self.assertEqual(sincos.shape, (len(splits["y_train"]) * 24, 2))
        np.testing.assert_allclose(sincos[:, 0] ** 2 + sincos[:, 1] ** 2, 1.0, rtol=1e-12)

        x_tr_long, _ = build_long_horizon_features(splits["X_train"])
        x_val_long, _ = build_long_horizon_features(splits["X_val"])

        spec = TreeModelSpec(
            target="wind_direction_10m",
            model_name="hist_gbr_sincos",
            model_type="2x HistGradientBoostingRegressor (sin, cos)",
            target_transform="deg_to_sin_cos",
            inverse_transform="atan2_mod_360",
            post_processing="normalize [0, 360)",
        )
        sin_est, cos_est = build_tree_estimator(spec, hyperparameters=FAST_TEST_PARAMS)
        sin_est.fit(x_tr_long, sincos[:, 0])
        cos_est.fit(x_tr_long, sincos[:, 1])

        pred_mat = predict_tree_with_postprocessing(
            (sin_est, cos_est), x_val_long, spec, n_origins=len(splits["X_val"])
        )
        self.assertEqual(pred_mat.shape, (len(splits["X_val"]), 24))
        self.assertTrue(((pred_mat >= 0.0) & (pred_mat < 360.0)).all())

        val_deg = build_long_horizon_targets(splits["y_val"], "wind_direction_10m")
        errs = circular_angular_error_deg(val_deg, pred_mat.ravel())
        self.assertTrue(((errs >= 0.0) & (errs <= 180.0)).all())
        self.assertEqual(len(raw_deg), len(splits["y_train"]) * 24)

    def test_08_training_only_fitting_save_load_and_comparison(self) -> None:
        splits = make_synthetic_splits()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_models_1 = Path(tmpdir) / "models_1"
            overall_1, by_h_1, artifacts_1 = train_and_evaluate_tree_models(
                splits,
                models_dir=tmp_models_1,
                hyperparameters=FAST_TEST_PARAMS,
            )

            self.assertEqual(len(overall_1), 9)
            self.assertEqual(len(by_h_1), 9 * 24)
            # 8 single-estimator specs + 2 separate sin/cos wind models = 10 artifact pairs
            self.assertEqual(len(artifacts_1), 10)

            # Corrupt validation labels — training-only fitting must produce identical artifacts & predictions
            splits_corrupt = {k: v.copy() for k, v in splits.items()}
            for col in splits_corrupt["y_val"].columns:
                if col != "origin_time":
                    splits_corrupt["y_val"][col] = 0 if "rain_flag" in col else 999.0

            tmp_models_2 = Path(tmpdir) / "models_2"
            _, _, artifacts_2 = train_and_evaluate_tree_models(
                splits_corrupt,
                models_dir=tmp_models_2,
                hyperparameters=FAST_TEST_PARAMS,
            )

            x_val_long, _ = build_long_horizon_features(splits["X_val"])
            for (art1, meta1), (art2, meta2) in zip(artifacts_1, artifacts_2):
                m1 = joblib.load(art1)
                m2 = joblib.load(art2)
                if hasattr(m1, "predict_proba"):
                    np.testing.assert_allclose(m1.predict_proba(x_val_long), m2.predict_proba(x_val_long))
                else:
                    np.testing.assert_allclose(m1.predict(x_val_long), m2.predict(x_val_long))

                meta = json.loads(meta1.read_text(encoding="utf-8"))
                for required_key in (
                    "target",
                    "target_component",
                    "model_name",
                    "model_class",
                    "model_parameters",
                    "feature_columns",
                    "n_features",
                    "horizon_conditioned_architecture",
                    "target_transform",
                    "inverse_transform",
                    "post_processing",
                    "output_constraints",
                    "random_state",
                    "n_train_origins",
                    "n_train_long_rows",
                    "n_val_origins",
                    "n_val_long_rows",
                    "train_origin_range_utc",
                    "validation_origin_range_utc",
                    "package_versions",
                    "artifact_file",
                ):
                    self.assertIn(required_key, meta)
                self.assertEqual(meta["feature_columns"], HORIZON_FEATURE_COLUMNS)
                self.assertEqual(meta["n_features"], 94)
                self.assertEqual(meta["random_state"], RANDOM_STATE)

            comp_df = build_tree_baseline_comparison(
                tree_overall_df=overall_1,
                linear_overall_df=overall_1.head(2).copy(),
                baseline_overall_df=overall_1.head(2).copy(),
            )
            self.assertEqual(set(comp_df["family"]), {"baseline", "linear", "tree"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
