"""Synthetic offline tests for resolver-backed runtime forecast inference."""

import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.features.forecast_adapter import ForecastFeatureBatch  # noqa: E402
from agentweather.models.config import HORIZON_FEATURE_COLUMNS, PROJECT_ROOT, TARGETS  # noqa: E402
from agentweather.models.train_linear import build_estimator, get_linear_model_specs  # noqa: E402
from agentweather.models.train_tree import build_tree_estimator, get_tree_model_specs  # noqa: E402
from agentweather.models.runtime_forecaster import (  # noqa: E402
    RuntimeForecastError,
    RuntimeForecaster,
)
from agentweather.registry import (  # noqa: E402
    AmbiguousApprovedModelError,
    ArtifactIntegrityError,
    FeatureSchemaSpec,
    LocalFilesystemRegistryBackend,
    ModelFamily,
    ModelVersionRecord,
    NoApprovedModelError,
    RegistryStatus,
    RuntimeModelResolver,
    build_artifact_record,
)

ORIGIN = pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
TREE_ARCHITECTURE = (
    "Shared horizon-conditioned long format: 91 origin features + numeric horizon (1..24) "
    "+ deterministic Asia/Karachi target_hour_sin_pkt + target_hour_cos_pkt (94 features)"
)


class _FixedEstimator:
    def __init__(self, value: float, shape: tuple[int, ...] | None = None) -> None:
        self.value = value
        self.shape = shape

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        shape = self.shape or (len(features),)
        return np.full(shape, self.value, dtype=float)


class _FixedSincosEstimator:
    def __init__(self, angle_degrees: float) -> None:
        radians = np.deg2rad(angle_degrees)
        self.sin = float(np.sin(radians))
        self.cos = float(np.cos(radians))

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.tile([self.sin, self.cos], (len(features), 1))


def _make_schema(
    feature_count: int = 94,
    architecture: str = "horizon (1..24) + target_hour_sin_pkt + target_hour_cos_pkt (Asia/Karachi)",
) -> FeatureSchemaSpec:
    return FeatureSchemaSpec(
        n_features=feature_count,
        feature_columns=tuple(HORIZON_FEATURE_COLUMNS[:feature_count]),
        origin_time_timezone="UTC",
        target_time_timezone="Asia/Karachi",
        horizon_min=1,
        horizon_max=24,
        architecture=architecture,
    )


def _feature_batch() -> ForecastFeatureBatch:
    features = pd.DataFrame(
        np.ones((24, 94), dtype=float),
        columns=HORIZON_FEATURE_COLUMNS,
    )
    horizon_metadata = pd.DataFrame(
        {
            "origin_time": pd.DatetimeIndex([ORIGIN] * 24),
            "horizon": list(range(1, 25)),
            "target_time": pd.date_range(
                start=ORIGIN + pd.Timedelta(hours=1),
                periods=24,
                freq="h",
                tz="UTC",
            ),
        }
    )
    return ForecastFeatureBatch(
        features=features,
        horizon_metadata=horizon_metadata,
        origin_time_utc=ORIGIN,
        input_provenance={"source": "offline synthetic fixture"},
    )


def _make_model_bundle(
    root: Path,
    backend: LocalFilesystemRegistryBackend,
    target: str,
    *,
    value: float = 1.0,
    schema: FeatureSchemaSpec | None = None,
    estimator: Any = None,
    transform: str = "none",
    inverse: str = "none",
    clip_min: float | None = None,
    clip_max: float | None = None,
    additional_name: str | None = None,
    wind_composite: bool = True,
    wind_component_shape: tuple[int, ...] | None = None,
    estimator_inverse_func: Any = np.expm1,
) -> str:
    name = additional_name or f"{target}__synthetic__runtime"
    training_config: dict[str, Any] = {
        "target_transform": transform,
        "inverse_transform": inverse,
        "post_processing": "synthetic fixture",
        "clip_min": clip_min,
        "clip_max": clip_max,
    }
    family = ModelFamily.TREE
    components: dict[str, Any]
    if target == "rain_flag":
        estimator = estimator or DummyClassifier(strategy="constant", constant=1).fit(
            np.zeros((2, 94)), np.array([0, 1])
        )
        components = {"primary": estimator}
        training_config.update({"target_transform": "none", "inverse_transform": "none"})
    elif target == "wind_direction_10m":
        sincos_estimator = _FixedSincosEstimator(value)
        if wind_composite:
            components = {
                "sin": _FixedEstimator(sincos_estimator.sin, shape=wind_component_shape),
                "cos": _FixedEstimator(sincos_estimator.cos, shape=wind_component_shape),
            }
        else:
            family = ModelFamily.LINEAR
            components = {"primary": estimator or sincos_estimator}
        training_config.update(
            {"target_transform": "deg_to_sin_cos", "inverse_transform": "atan2_mod_360"}
        )
    else:
        estimator = estimator or _FixedEstimator(value)
        components = {"primary": estimator}
        if transform == "log1p":
            estimator = TransformedTargetRegressor(
                regressor=DummyRegressor(strategy="constant", constant=np.log1p(value)),
                func=np.log1p,
                inverse_func=estimator_inverse_func,
                check_inverse=False,
            ).fit(np.zeros((2, 94)), np.array([0.0, 1.0]))
            components = {"primary": estimator}

    artifacts = []
    for component, component_estimator in components.items():
        artifact_path = root / "artifacts" / f"{name}_{component}.joblib"
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(component_estimator, artifact_path)
        artifacts.append(
            build_artifact_record(
                artifact_path,
                component=component,
                project_root=root,
            )
        )
    record = ModelVersionRecord(
        model_name=name,
        version="1.0.0",
        target=target,
        model_family=family,
        estimator_type="SyntheticEstimator",
        artifacts=tuple(artifacts),
        training_config=training_config,
        feature_schema=(
            schema
            if schema is not None
            else _make_schema(
                architecture=(
                    TREE_ARCHITECTURE
                    if family == ModelFamily.TREE
                    else "horizon (1..24) + target_hour_sin_pkt + target_hour_cos_pkt (Asia/Karachi)"
                )
            )
        ),
    )
    backend.register_version(record)
    backend.promote_version(name, "1.0.0", reason="Synthetic test fixture only")
    return name


def _make_backend(
    root: Path,
    *,
    omit_target: str | None = None,
    bad_target: str | None = None,
    bad_estimator: Any = None,
    bad_schema: FeatureSchemaSpec | None = None,
    duplicate_target: str | None = None,
    wind_composite: bool = True,
    wind_component_shape: tuple[int, ...] | None = None,
    bad_inverse_func: Any = np.expm1,
    prediction_overrides: dict[str, float] | None = None,
) -> LocalFilesystemRegistryBackend:
    backend = LocalFilesystemRegistryBackend(
        registry_dir=root / "registry",
        project_root=root,
    )
    defaults = {
        "us_aqi": (25.0, "none", "none", None, None),
        "temperature_2m": (15.0, "none", "none", None, None),
        "precipitation": (2.0, "log1p", "expm1", 0.0, None),
        "rain_flag": (0.0, "none", "none", None, None),
        "relative_humidity_2m": (65.0, "none", "none", 0.0, 100.0),
        "uv_index": (4.0, "none", "none", 0.0, None),
        "wind_speed_10m": (3.0, "none", "none", 0.0, None),
        "wind_direction_10m": (180.0, "none", "none", None, None),
    }
    for target in TARGETS:
        if target == omit_target:
            continue
        value, transform, inverse, clip_min, clip_max = defaults[target]
        if prediction_overrides is not None and target in prediction_overrides:
            value = prediction_overrides[target]
        _make_model_bundle(
            root,
            backend,
            target,
            value=value,
            schema=bad_schema if target == bad_target and bad_schema is not None else None,
            estimator=bad_estimator if target == bad_target else None,
            transform=transform,
            inverse=inverse,
            clip_min=clip_min,
            clip_max=clip_max,
            wind_composite=wind_composite,
            wind_component_shape=wind_component_shape,
            estimator_inverse_func=bad_inverse_func if target == bad_target else np.expm1,
        )
    if duplicate_target is not None:
        _make_model_bundle(
            root,
            backend,
            duplicate_target,
            value=2.0,
            additional_name=f"{duplicate_target}__synthetic__second",
        )
    return backend


class TestRuntimeForecaster(unittest.TestCase):
    """Verify approved-only model execution, schema checks, and output rules."""

    def test_log1p_model_builders_use_log1p_and_expm1(self) -> None:
        linear_specs = [
            spec for spec in get_linear_model_specs() if spec.target_transform == "log1p"
        ]
        tree_specs = [spec for spec in get_tree_model_specs() if spec.target_transform == "log1p"]
        for spec in linear_specs:
            estimator = build_estimator(spec)
            self.assertIsInstance(estimator, TransformedTargetRegressor)
            self.assertIs(estimator.func, np.log1p)
            self.assertIs(estimator.inverse_func, np.expm1)
        for spec in tree_specs:
            estimator = build_tree_estimator(spec)
            self.assertIsInstance(estimator, TransformedTargetRegressor)
            self.assertIs(estimator.func, np.log1p)
            self.assertIs(estimator.inverse_func, np.expm1)

    def test_01_actual_candidate_only_registry_is_rejected_without_promotion(self) -> None:
        backend = LocalFilesystemRegistryBackend(
            registry_dir=PROJECT_ROOT / "models" / "registry",
            project_root=PROJECT_ROOT,
        )
        initial_records = backend.list_versions()
        self.assertEqual(len(initial_records), 22)
        self.assertTrue(all(record.status == RegistryStatus.CANDIDATE for record in initial_records))

        with self.assertRaises(NoApprovedModelError):
            RuntimeForecaster(RuntimeModelResolver(backend)).forecast(_feature_batch())

        final_records = backend.list_versions()
        self.assertEqual(len(final_records), 22)
        self.assertTrue(all(record.status == RegistryStatus.CANDIDATE for record in final_records))

    def test_02_missing_approved_model_fails_explicitly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = _make_backend(root, omit_target="uv_index")
            with self.assertRaises(NoApprovedModelError):
                RuntimeForecaster(RuntimeModelResolver(backend)).forecast(_feature_batch())

    def test_03_multiple_approved_models_fail_as_ambiguous(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = _make_backend(root, duplicate_target="us_aqi")
            with self.assertRaises(AmbiguousApprovedModelError):
                RuntimeForecaster(RuntimeModelResolver(backend)).forecast(_feature_batch())

    def test_04_approved_algorithmic_baseline_is_rejected_for_missing_input_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = _make_backend(root, omit_target="uv_index")
            baseline = ModelVersionRecord(
                model_name="uv_index__baseline__seasonal_naive_24h",
                version="1.0.0",
                target="uv_index",
                model_family=ModelFamily.BASELINE,
                estimator_type="SeasonalNaive24h",
                artifacts=(),
                training_config={
                    "implementation": "agentweather.models.baselines.predict_seasonal_naive",
                    "uses_94_ml_feature_schema": False,
                },
                feature_schema=None,
            )
            backend.register_version(baseline)
            backend.promote_version(
                baseline.model_name,
                baseline.version,
                reason="Synthetic baseline fixture only",
            )

            with self.assertRaises(RuntimeForecastError) as context:
                RuntimeForecaster(RuntimeModelResolver(backend)).forecast(_feature_batch())
            self.assertIn("algorithmic baselines", str(context.exception))

    def test_05_checksum_failure_is_not_bypassed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = _make_backend(root)
            record = backend.get_active_for_target("us_aqi")[0]
            artifact_path = root / record.artifacts[0].artifact_path
            artifact_path.write_bytes(b"\x00" * artifact_path.stat().st_size)

            with self.assertRaises(ArtifactIntegrityError) as context:
                RuntimeForecaster(RuntimeModelResolver(backend)).forecast(_feature_batch())
            self.assertIn("sha-256 mismatch", str(context.exception).lower())

    def test_06_missing_artifact_is_not_bypassed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = _make_backend(root)
            record = backend.get_active_for_target("us_aqi")[0]
            (root / record.artifacts[0].artifact_path).unlink()

            with self.assertRaises(FileNotFoundError):
                RuntimeForecaster(RuntimeModelResolver(backend)).forecast(_feature_batch())

    def test_07_incorrect_feature_schema_fails_before_inference(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = _make_backend(
                root,
                bad_target="us_aqi",
                bad_schema=_make_schema(feature_count=93),
            )
            with self.assertRaises(RuntimeForecastError) as context:
                RuntimeForecaster(RuntimeModelResolver(backend)).forecast(_feature_batch())
            self.assertIn("94-feature", str(context.exception))

    def test_08_wrong_prediction_shape_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = _make_backend(
                root,
                bad_target="us_aqi",
                bad_estimator=_FixedEstimator(3.0, shape=(23,)),
            )
            with self.assertRaises(RuntimeForecastError) as context:
                RuntimeForecaster(RuntimeModelResolver(backend)).forecast(_feature_batch())
            self.assertIn("exactly 24", str(context.exception))

    def test_09_non_finite_predictions_are_rejected_before_clipping(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = _make_backend(
                root,
                bad_target="relative_humidity_2m",
                bad_estimator=_FixedEstimator(float("inf")),
            )
            with self.assertRaises(RuntimeForecastError) as context:
                RuntimeForecaster(RuntimeModelResolver(backend)).forecast(_feature_batch())
            self.assertIn("non-finite", str(context.exception))

    def test_10_invalid_physical_predictions_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = _make_backend(
                root,
                bad_target="temperature_2m",
                bad_estimator=_FixedEstimator(61.0),
            )
            with self.assertRaises(RuntimeForecastError) as context:
                RuntimeForecaster(RuntimeModelResolver(backend)).forecast(_feature_batch())
            self.assertIn("[-90, 60]", str(context.exception))

    def test_registry_clipping_is_applied_to_raw_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = _make_backend(
                root,
                prediction_overrides={
                    "relative_humidity_2m": 120.0,
                    "uv_index": -0.5,
                },
            )
            result = RuntimeForecaster(RuntimeModelResolver(backend)).forecast(_feature_batch())

        self.assertEqual(result.forecasts["relative_humidity_2m"], (100.0,) * 24)
        self.assertEqual(result.forecasts["uv_index"], (0.0,) * 24)

    def test_11_all_targets_horizons_order_timestamps_and_postprocessing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = _make_backend(root)
            result = RuntimeForecaster(RuntimeModelResolver(backend)).forecast(_feature_batch())

        self.assertEqual(list(result.forecasts), TARGETS)
        self.assertTrue(all(len(values) == 24 for values in result.forecasts.values()))
        self.assertEqual(result.origin_time_utc, ORIGIN)
        self.assertEqual(
            result.target_timestamps_utc,
            tuple(pd.date_range(ORIGIN + pd.Timedelta(hours=1), periods=24, freq="h", tz="UTC")),
        )
        np.testing.assert_allclose(result.forecasts["precipitation"], np.full(24, 2.0))
        self.assertEqual(result.forecasts["rain_flag"], (1.0,) * 24)
        np.testing.assert_allclose(result.forecasts["wind_direction_10m"], np.full(24, 180.0))
        self.assertTrue(all(item["status"] == "approved" for item in result.model_metadata.values()))
        self.assertEqual(result.input_provenance, {"source": "offline synthetic fixture"})

    def test_12_invalid_forecast_timestamps_are_rejected(self) -> None:
        bad_batch = _feature_batch()
        metadata = bad_batch.horizon_metadata.copy()
        metadata.loc[23, "target_time"] += pd.Timedelta(hours=1)
        bad_batch = ForecastFeatureBatch(
            features=bad_batch.features,
            horizon_metadata=metadata,
            origin_time_utc=bad_batch.origin_time_utc,
            input_provenance=bad_batch.input_provenance,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = _make_backend(root)
            with self.assertRaises(RuntimeForecastError):
                RuntimeForecaster(RuntimeModelResolver(backend)).forecast(bad_batch)

    def test_13_linear_multioutput_wind_direction_model_is_supported(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = _make_backend(root, wind_composite=False)
            result = RuntimeForecaster(RuntimeModelResolver(backend)).forecast(_feature_batch())

        np.testing.assert_allclose(result.forecasts["wind_direction_10m"], np.full(24, 180.0))

    def test_malformed_wind_prediction_shapes_are_rejected_for_both_layouts(self) -> None:
        for layout in ("composite", "multioutput"):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                if layout == "composite":
                    backend = _make_backend(
                        root,
                        wind_composite=True,
                        wind_component_shape=(24, 1),
                    )
                else:
                    backend = _make_backend(
                        root,
                        bad_target="wind_direction_10m",
                        bad_estimator=_FixedEstimator(0.0, shape=(24, 1)),
                        wind_composite=False,
                    )
                with self.assertRaises(RuntimeForecastError):
                    RuntimeForecaster(RuntimeModelResolver(backend)).forecast(_feature_batch())

    def test_log1p_runtime_rejects_an_estimator_with_wrong_inverse_func(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = _make_backend(
                root,
                bad_target="precipitation",
                bad_inverse_func=np.square,
            )
            with self.assertRaises(RuntimeForecastError) as context:
                RuntimeForecaster(RuntimeModelResolver(backend)).forecast(_feature_batch())

        self.assertIn("np.log1p and np.expm1", str(context.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
