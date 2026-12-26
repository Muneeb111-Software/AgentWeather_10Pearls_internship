"""Resolver-backed inference for one validated 24-horizon feature batch."""

from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor

from agentweather.features.forecast_adapter import ForecastFeatureBatch
from agentweather.models.config import (
    CIRCULAR_TARGET,
    HORIZON_FEATURE_COLUMNS,
    PROBABILITY_TARGET,
    TARGETS,
)
from agentweather.models.horizon_dataset import reshape_long_predictions_to_matrix
from agentweather.models.metrics import reconstruct_wind_direction_deg
from agentweather.models.train_tree import extract_positive_class_probabilities
from agentweather.registry import (
    FeatureSchemaSpec,
    RegistryStatus,
    ResolvedModel,
    RuntimeModelResolver,
)

EXPECTED_HORIZONS = tuple(range(1, 25))
SUPPORTED_FEATURE_ARCHITECTURES = {
    "horizon (1..24) + target_hour_sin_pkt + target_hour_cos_pkt (Asia/Karachi)",
    (
        "Shared horizon-conditioned long format: 91 origin features + numeric horizon (1..24) "
        "+ deterministic Asia/Karachi target_hour_sin_pkt + target_hour_cos_pkt (94 features)"
    ),
}


class RuntimeForecastError(ValueError):
    """Raised when feature inputs, a resolved model, or its predictions are invalid."""


@dataclass(frozen=True)
class RuntimeForecastBatch:
    """Eight ordered target forecasts with UTC horizon times and model provenance."""

    forecasts: dict[str, tuple[float, ...]]
    origin_time_utc: pd.Timestamp
    target_timestamps_utc: tuple[pd.Timestamp, ...]
    model_metadata: dict[str, dict[str, Any]]
    input_provenance: dict[str, Any]


class RuntimeForecaster:
    """Run predictions only with uniquely approved models resolved from the registry."""

    def __init__(self, resolver: RuntimeModelResolver) -> None:
        if not isinstance(resolver, RuntimeModelResolver):
            raise TypeError("resolver must be a RuntimeModelResolver.")
        self._resolver = resolver

    def forecast(self, feature_batch: ForecastFeatureBatch) -> RuntimeForecastBatch:
        """Resolve all eight targets and return a complete, validated 24-hour forecast."""
        origin_time, target_times = self._validate_feature_batch(feature_batch)

        records = {target: self._resolver.resolve_record(target) for target in TARGETS}
        for target, record in records.items():
            self._validate_model_schema(target, record.feature_schema)

        resolved_models: dict[str, ResolvedModel] = {}
        for target in TARGETS:
            resolved = self._resolver.resolve(target, verify_checksums=True)
            if resolved.record.status != RegistryStatus.APPROVED:
                raise RuntimeForecastError(
                    f"Resolved model for '{target}' is not explicitly approved."
                )
            self._validate_model_schema(target, resolved.feature_schema)
            if resolved.is_algorithmic_baseline:
                raise RuntimeForecastError(
                    f"Approved algorithmic baseline '{resolved.model_name}' for '{target}' "
                    "cannot consume the 94-feature ForecastFeatureBatch."
                )
            resolved_models[target] = resolved

        forecasts: dict[str, tuple[float, ...]] = {}
        metadata: dict[str, dict[str, Any]] = {}
        for target in TARGETS:
            resolved = resolved_models[target]
            prediction = self._predict_target(
                target,
                resolved,
                feature_batch.features.loc[:, HORIZON_FEATURE_COLUMNS],
            )
            self._validate_prediction(target, prediction)
            forecasts[target] = tuple(float(value) for value in prediction)
            metadata[target] = self._model_metadata(resolved)

        return RuntimeForecastBatch(
            forecasts=forecasts,
            origin_time_utc=origin_time,
            target_timestamps_utc=target_times,
            model_metadata=metadata,
            input_provenance=deepcopy(feature_batch.input_provenance),
        )

    @staticmethod
    def _validate_feature_batch(
        feature_batch: ForecastFeatureBatch,
    ) -> tuple[pd.Timestamp, tuple[pd.Timestamp, ...]]:
        if not isinstance(feature_batch, ForecastFeatureBatch):
            raise TypeError("feature_batch must be a ForecastFeatureBatch.")
        if not isinstance(feature_batch.features, pd.DataFrame):
            raise RuntimeForecastError("Forecast features must be a DataFrame.")
        if feature_batch.features.shape != (24, len(HORIZON_FEATURE_COLUMNS)):
            raise RuntimeForecastError("Forecast features must have shape (24, 94).")
        if list(feature_batch.features.columns) != HORIZON_FEATURE_COLUMNS:
            raise RuntimeForecastError("Forecast feature columns/order do not match the 94-feature schema.")
        if any(
            not pd.api.types.is_numeric_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
            for dtype in feature_batch.features.dtypes
        ):
            raise RuntimeForecastError("Forecast feature values must be numeric and non-boolean.")
        if not np.isfinite(feature_batch.features.to_numpy(dtype=float)).all():
            raise RuntimeForecastError("Forecast feature matrix contains non-finite values.")
        if not isinstance(feature_batch.horizon_metadata, pd.DataFrame):
            raise RuntimeForecastError("Forecast horizon metadata must be a DataFrame.")
        required_metadata = {"origin_time", "horizon", "target_time"}
        if not required_metadata.issubset(feature_batch.horizon_metadata.columns):
            raise RuntimeForecastError("Forecast horizon metadata is missing required columns.")
        if len(feature_batch.horizon_metadata) != 24:
            raise RuntimeForecastError("Forecast horizon metadata must contain exactly 24 rows.")

        origin = pd.Timestamp(feature_batch.origin_time_utc)
        if pd.isna(origin) or origin.tzinfo is None or origin.utcoffset() != timedelta(0):
            raise RuntimeForecastError("Forecast origin must be timezone-aware UTC.")
        origin = origin.tz_convert("UTC")
        if origin != origin.floor("h"):
            raise RuntimeForecastError("Forecast origin must be on an exact UTC hour.")

        horizon_metadata = feature_batch.horizon_metadata
        for column in ("origin_time", "target_time"):
            dtype = horizon_metadata[column].dtype
            if not isinstance(dtype, pd.DatetimeTZDtype) or str(dtype.tz) != "UTC":
                raise RuntimeForecastError(
                    f"Horizon metadata '{column}' timestamps must be UTC-aware."
                )
        if horizon_metadata["horizon"].tolist() != list(EXPECTED_HORIZONS):
            raise RuntimeForecastError("Forecast horizons must be ordered h01 through h24.")
        origins = pd.DatetimeIndex(horizon_metadata["origin_time"])
        if not origins.equals(pd.DatetimeIndex([origin] * 24)):
            raise RuntimeForecastError("Horizon metadata origins do not match forecast t0.")
        expected_targets = pd.date_range(
            start=origin + pd.Timedelta(hours=1),
            periods=24,
            freq="h",
            tz="UTC",
        )
        target_times = pd.DatetimeIndex(horizon_metadata["target_time"])
        if not target_times.equals(expected_targets):
            raise RuntimeForecastError(
                "Forecast timestamps must be continuous UTC hours from t0+1h through t0+24h."
            )
        if not isinstance(feature_batch.input_provenance, dict):
            raise RuntimeForecastError("Input provenance must be a dictionary.")
        return origin, tuple(target_times)

    @staticmethod
    def _validate_model_schema(
        target: str,
        schema: FeatureSchemaSpec | None,
    ) -> None:
        if schema is None:
            raise RuntimeForecastError(
                f"Approved model for '{target}' has no 94-feature schema; "
                "algorithmic baselines are not supported by this input contract."
            )
        if (
            schema.n_features != len(HORIZON_FEATURE_COLUMNS)
            or list(schema.feature_columns) != HORIZON_FEATURE_COLUMNS
            or schema.origin_time_timezone != "UTC"
            or schema.target_time_timezone != "Asia/Karachi"
            or schema.horizon_min != 1
            or schema.horizon_max != 24
            or schema.architecture not in SUPPORTED_FEATURE_ARCHITECTURES
        ):
            raise RuntimeForecastError(
                f"Approved model for '{target}' does not match the exact Phase 4 "
                "94-feature, h01-h24 schema."
            )

    @classmethod
    def _predict_target(
        cls,
        target: str,
        resolved: ResolvedModel,
        features: pd.DataFrame,
    ) -> np.ndarray:
        config = resolved.training_config
        target_transform = config.get("target_transform", "none")
        inverse_transform = config.get("inverse_transform", "none")

        if target == PROBABILITY_TARGET:
            estimator = resolved.get_estimator()
            try:
                raw = extract_positive_class_probabilities(estimator, features)
            except (AttributeError, IndexError, ValueError) as exc:
                raise RuntimeForecastError(
                    f"Could not extract positive-class probabilities for '{target}': {exc}"
                ) from exc
            raw = cls._require_vector(raw, target)
        elif target == CIRCULAR_TARGET:
            if target_transform != "deg_to_sin_cos" or inverse_transform != "atan2_mod_360":
                raise RuntimeForecastError(
                    "Wind direction model metadata must specify deg_to_sin_cos/"
                    "atan2_mod_360 postprocessing."
                )
            if resolved.is_composite_wind:
                sin_values = cls._require_vector(
                    resolved.get_estimator("sin").predict(features),
                    f"{target} sin component",
                )
                cos_values = cls._require_vector(
                    resolved.get_estimator("cos").predict(features),
                    f"{target} cos component",
                )
            else:
                sincos = np.asarray(resolved.get_estimator().predict(features), dtype=float)
                if sincos.shape != (24, 2):
                    raise RuntimeForecastError(
                        f"Wind direction estimator must return shape (24, 2), got {sincos.shape}."
                    )
                if not np.isfinite(sincos).all():
                    raise RuntimeForecastError("Wind direction estimator returned non-finite values.")
                sin_values, cos_values = sincos[:, 0], sincos[:, 1]
            raw = reconstruct_wind_direction_deg(sin_values, cos_values)
        else:
            estimator = resolved.get_estimator()
            if target_transform == "log1p":
                if (
                    inverse_transform != "expm1"
                    or not isinstance(estimator, TransformedTargetRegressor)
                    or estimator.func is not np.log1p
                    or estimator.inverse_func is not np.expm1
                ):
                    raise RuntimeForecastError(
                        f"'{target}' log1p metadata requires a TransformedTargetRegressor "
                        "configured with np.log1p and np.expm1."
                    )
            elif target_transform != "none" or inverse_transform != "none":
                raise RuntimeForecastError(
                    f"Unsupported transform metadata for '{target}': "
                    f"{target_transform}/{inverse_transform}."
                )
            raw = cls._require_vector(estimator.predict(features), target)

        if target != CIRCULAR_TARGET and target_transform not in ("none", "log1p"):
            raise RuntimeForecastError(f"Unsupported target transform for '{target}'.")
        if target == PROBABILITY_TARGET and (
            target_transform != "none" or inverse_transform != "none"
        ):
            raise RuntimeForecastError("Rain probability models must not declare target transforms.")
        if not np.isfinite(raw).all():
            raise RuntimeForecastError(f"'{target}' predictions contain non-finite values.")

        clip_min = config.get("clip_min")
        clip_max = config.get("clip_max")
        cls._validate_clip_bounds(target, clip_min, clip_max)
        if clip_min is not None or clip_max is not None:
            raw = np.clip(raw, a_min=clip_min, a_max=clip_max)

        matrix = reshape_long_predictions_to_matrix(raw, n_origins=1)
        return matrix[0]

    @staticmethod
    def _require_vector(values: Any, label: str) -> np.ndarray:
        try:
            array = np.asarray(values, dtype=float)
        except (TypeError, ValueError) as exc:
            raise RuntimeForecastError(f"'{label}' predictions must be numeric.") from exc
        if array.shape != (24,):
            raise RuntimeForecastError(
                f"'{label}' estimator must return exactly 24 predictions, got shape {array.shape}."
            )
        return array

    @staticmethod
    def _validate_clip_bounds(
        target: str,
        clip_min: Any,
        clip_max: Any,
    ) -> None:
        for name, value in (("clip_min", clip_min), ("clip_max", clip_max)):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
            ):
                raise RuntimeForecastError(f"'{target}' {name} must be a finite number or None.")
        if clip_min is not None and clip_max is not None and clip_min > clip_max:
            raise RuntimeForecastError(f"'{target}' clip_min cannot exceed clip_max.")

    @staticmethod
    def _validate_prediction(target: str, values: np.ndarray) -> None:
        if values.shape != (24,) or not np.isfinite(values).all():
            raise RuntimeForecastError(f"'{target}' must produce 24 finite predictions.")
        if target == "temperature_2m" and np.any((values < -90.0) | (values > 60.0)):
            raise RuntimeForecastError("'temperature_2m' predictions must be within [-90, 60].")
        if target == "relative_humidity_2m" and np.any((values < 0.0) | (values > 100.0)):
            raise RuntimeForecastError("'relative_humidity_2m' predictions must be within [0, 100].")
        if target == PROBABILITY_TARGET and np.any((values < 0.0) | (values > 1.0)):
            raise RuntimeForecastError("'rain_flag' probabilities must be within [0, 1].")
        if target in ("precipitation", "us_aqi", "uv_index", "wind_speed_10m") and np.any(
            values < 0.0
        ):
            raise RuntimeForecastError(f"'{target}' predictions must be non-negative.")
        if target == CIRCULAR_TARGET and np.any((values < 0.0) | (values >= 360.0)):
            raise RuntimeForecastError("'wind_direction_10m' predictions must be within [0, 360).")

    @staticmethod
    def _model_metadata(resolved: ResolvedModel) -> dict[str, Any]:
        record = resolved.record
        return {
            **resolved.to_summary(),
            "target_transform": resolved.training_config.get("target_transform", "none"),
            "inverse_transform": resolved.training_config.get("inverse_transform", "none"),
            "post_processing": resolved.training_config.get("post_processing", "none"),
            "artifact_checksums": {
                artifact.component: artifact.sha256 for artifact in record.artifacts
            },
        }
