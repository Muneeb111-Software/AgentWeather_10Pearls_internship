"""Shared runtime forecast providers for LangGraph's parallel forecast branches."""

from collections.abc import Callable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass, field
from datetime import timedelta
import json
import math
from threading import RLock
from typing import Any

import pandas as pd

from agentweather.agent.state import (
    AIR_QUALITY_TARGETS,
    ALL_FORECAST_TARGETS,
    WEATHER_TARGETS,
    AgentWeatherState,
)
from agentweather.features.forecast_adapter import (
    ForecastFeatureBatch,
    build_forecast_feature_batch,
)
from agentweather.ingestion.forecast_input import ForecastInputBatch
from agentweather.models.runtime_forecaster import (
    RuntimeForecastBatch,
    RuntimeForecaster,
)

InputBatchProvider = Callable[[AgentWeatherState], ForecastInputBatch]
_BRANCH_NAMES = frozenset({"weather", "air_quality"})


class RuntimeForecastProviderError(RuntimeError):
    """Raised when provider input, shared inference, or runtime output is invalid."""

    def __init__(
        self,
        message: str,
        *,
        input_provenance: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.input_provenance = input_provenance


@dataclass(frozen=True)
class _ForecastResult:
    forecasts: dict[str, tuple[float, ...]]
    model_metadata: dict[str, dict[str, Any]]
    input_provenance: dict[str, Any]


@dataclass
class _RunFlight:
    state_signature: tuple[Any, ...]
    future: Future[_ForecastResult] = field(default_factory=Future)
    completed_branches: set[str] = field(default_factory=set)


class RuntimeForecastProviderPair:
    """Expose weather/AQ providers sharing one inference per ``run_id``."""

    def __init__(
        self,
        input_batch_provider: InputBatchProvider,
        runtime_forecaster: RuntimeForecaster,
    ) -> None:
        if not callable(input_batch_provider):
            raise TypeError("input_batch_provider must be callable.")
        if not isinstance(runtime_forecaster, RuntimeForecaster):
            raise TypeError("runtime_forecaster must be a RuntimeForecaster.")
        self._input_batch_provider = input_batch_provider
        self._runtime_forecaster = runtime_forecaster
        self._lock = RLock()
        self._runs: dict[str, _RunFlight] = {}

    def weather_provider(self, state: AgentWeatherState) -> dict[str, Any]:
        """Return exactly the six weather forecasts and matching metadata."""
        return self._branch_payload(state, "weather")

    def air_quality_provider(self, state: AgentWeatherState) -> dict[str, Any]:
        """Return exactly the AQI and UV forecasts and matching metadata."""
        return self._branch_payload(state, "air_quality")

    def _branch_payload(self, state: AgentWeatherState, branch: str) -> dict[str, Any]:
        result = self._get_shared_result(state, branch)
        targets = WEATHER_TARGETS if branch == "weather" else AIR_QUALITY_TARGETS
        return {
            "forecasts": {
                target: list(result.forecasts[target])
                for target in targets
            },
            "model_metadata": {
                target: dict(result.model_metadata[target])
                for target in targets
            },
            "input_provenance": json.loads(json.dumps(result.input_provenance)),
        }

    def _get_shared_result(
        self,
        state: AgentWeatherState,
        branch: str,
    ) -> _ForecastResult:
        if branch not in _BRANCH_NAMES:
            raise ValueError(f"Unsupported forecast branch '{branch}'.")
        run_id, state_signature, origin, target_times = self._state_context(state)

        owner = False
        with self._lock:
            flight = self._runs.get(run_id)
            if flight is None:
                flight = _RunFlight(state_signature=state_signature)
                self._runs[run_id] = flight
                owner = True
            elif flight.state_signature != state_signature:
                raise RuntimeForecastProviderError(
                    f"run_id '{run_id}' was reused with a different origin, horizon, or location."
                )
            elif branch in flight.completed_branches:
                raise RuntimeForecastProviderError(
                    f"Forecast provider branch '{branch}' was invoked more than once for run_id '{run_id}'."
                )

        if owner:
            try:
                flight.future.set_result(self._compute(state, origin, target_times))
            except Exception as exc:
                if isinstance(exc, RuntimeForecastProviderError):
                    error = exc
                else:
                    error = RuntimeForecastProviderError(
                        f"{type(exc).__name__}: {exc}"
                    )
                flight.future.set_exception(error)

        try:
            return flight.future.result()
        finally:
            with self._lock:
                flight.completed_branches.add(branch)
                if flight.completed_branches == _BRANCH_NAMES:
                    self._runs.pop(run_id, None)

    def _compute(
        self,
        state: AgentWeatherState,
        state_origin: pd.Timestamp,
        state_targets: tuple[pd.Timestamp, ...],
    ) -> _ForecastResult:
        input_provenance: dict[str, Any] | None = None
        try:
            input_batch = self._input_batch_provider(state)
            if not isinstance(input_batch, ForecastInputBatch):
                raise TypeError("input_batch_provider must return a ForecastInputBatch.")
            input_provenance = _json_mapping(input_batch.provenance, "input provenance")
            validation = input_provenance.get("validation_result")
            if not isinstance(validation, Mapping) or validation.get("passed") is not True:
                raise RuntimeForecastProviderError(
                    "Input batch provenance does not record successful validation."
                )

            batch_origin = _require_utc_hour(
                input_batch.origin_time_utc,
                "validated input origin",
            )
            if batch_origin != state_origin:
                raise RuntimeForecastProviderError(
                    "Validated input origin does not match the LangGraph state origin."
                )
            provenance_origin = input_provenance.get("forecast_origin_t0_utc")
            if provenance_origin != _utc_iso(batch_origin):
                raise RuntimeForecastProviderError(
                    "Input provenance origin does not match the validated input origin."
                )

            feature_batch: ForecastFeatureBatch = build_forecast_feature_batch(input_batch)
            if feature_batch.origin_time_utc != state_origin:
                raise RuntimeForecastProviderError(
                    "Feature-batch origin does not match the LangGraph state origin."
                )
            runtime_result = self._runtime_forecaster.forecast(feature_batch)
            return _validate_runtime_result(
                runtime_result,
                state_origin,
                state_targets,
                feature_batch.input_provenance,
                input_provenance,
            )
        except RuntimeForecastProviderError as exc:
            if exc.input_provenance is None and input_provenance is not None:
                raise RuntimeForecastProviderError(
                    str(exc),
                    input_provenance=input_provenance,
                ) from exc
            raise
        except Exception as exc:
            raise RuntimeForecastProviderError(
                f"{type(exc).__name__}: {exc}",
                input_provenance=input_provenance,
            ) from exc

    @staticmethod
    def _state_context(
        state: AgentWeatherState,
    ) -> tuple[str, tuple[Any, ...], pd.Timestamp, tuple[pd.Timestamp, ...]]:
        if not isinstance(state, Mapping):
            raise RuntimeForecastProviderError("Provider state must be a mapping.")
        run_id = state.get("run_id")
        if not isinstance(run_id, str) or not run_id.strip():
            raise RuntimeForecastProviderError("Graph state must have a non-empty run_id.")

        origin = _parse_state_timestamp(state.get("origin_time_utc"), "origin_time_utc")
        if origin != origin.floor("h"):
            raise RuntimeForecastProviderError("Graph state origin must be on an exact UTC hour.")
        raw_targets = state.get("target_timestamps_utc")
        if not isinstance(raw_targets, list) or len(raw_targets) != 24:
            raise RuntimeForecastProviderError(
                "Graph state must contain exactly 24 target timestamps."
            )
        targets = tuple(
            _parse_state_timestamp(value, f"target_timestamps_utc[{index}]")
            for index, value in enumerate(raw_targets)
        )
        expected = tuple(
            pd.date_range(
                start=origin + pd.Timedelta(hours=1),
                periods=24,
                freq="h",
                tz="UTC",
            )
        )
        if targets != expected:
            raise RuntimeForecastProviderError(
                "Graph state target timestamps must be t0+1h through t0+24h in UTC."
            )

        try:
            location_signature = json.dumps(
                state.get("location"),
                sort_keys=True,
                ensure_ascii=True,
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise RuntimeForecastProviderError(
                "Graph state location must be JSON-compatible."
            ) from exc
        signature = (
            origin.isoformat(),
            tuple(value.isoformat() for value in targets),
            location_signature,
        )
        return run_id, signature, origin, targets


def _parse_state_timestamp(value: Any, field_name: str) -> pd.Timestamp:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise RuntimeForecastProviderError(
            f"'{field_name}' must be a UTC ISO timestamp ending in Z."
        )
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tzinfo is None or timestamp.utcoffset() != timedelta(0):
        raise RuntimeForecastProviderError(f"'{field_name}' must be timezone-aware UTC.")
    return timestamp.tz_convert("UTC")


def _require_utc_hour(value: Any, field_name: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tzinfo is None or timestamp.utcoffset() != timedelta(0):
        raise RuntimeForecastProviderError(f"'{field_name}' must be timezone-aware UTC.")
    timestamp = timestamp.tz_convert("UTC")
    if timestamp != timestamp.floor("h"):
        raise RuntimeForecastProviderError(f"'{field_name}' must be on an exact UTC hour.")
    return timestamp


def _utc_iso(timestamp: pd.Timestamp) -> str:
    return timestamp.tz_convert("UTC").isoformat().replace("+00:00", "Z")


def _json_mapping(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise RuntimeForecastProviderError(f"'{field_name}' must be a mapping.")
    try:
        serialized = json.dumps(dict(value), ensure_ascii=True, allow_nan=False)
        result = json.loads(serialized)
    except (TypeError, ValueError) as exc:
        raise RuntimeForecastProviderError(f"'{field_name}' must be JSON-compatible.") from exc
    if not isinstance(result, dict):
        raise RuntimeForecastProviderError(f"'{field_name}' must serialize as a JSON object.")
    return result


def _validate_runtime_result(
    runtime_result: RuntimeForecastBatch,
    state_origin: pd.Timestamp,
    state_targets: tuple[pd.Timestamp, ...],
    feature_provenance: dict[str, Any],
    input_provenance: dict[str, Any],
) -> _ForecastResult:
    if not isinstance(runtime_result, RuntimeForecastBatch):
        raise TypeError("RuntimeForecaster.forecast() must return RuntimeForecastBatch.")

    runtime_origin = _require_utc_hour(runtime_result.origin_time_utc, "runtime origin")
    if runtime_origin != state_origin:
        raise RuntimeForecastProviderError(
            "Runtime forecast origin does not match the LangGraph state origin."
        )
    runtime_targets = tuple(
        _require_utc_hour(timestamp, f"runtime target timestamp {index}")
        for index, timestamp in enumerate(runtime_result.target_timestamps_utc)
    )
    if runtime_targets != state_targets:
        raise RuntimeForecastProviderError(
            "Runtime forecast horizons do not match the LangGraph state timestamps."
        )

    runtime_provenance = _json_mapping(
        runtime_result.input_provenance,
        "runtime input provenance",
    )
    if runtime_provenance != feature_provenance or runtime_provenance != input_provenance:
        raise RuntimeForecastProviderError(
            "Conflicting input provenance between validated input and runtime forecast."
        )

    if set(runtime_result.forecasts) != set(ALL_FORECAST_TARGETS):
        raise RuntimeForecastProviderError(
            "Runtime result must contain exactly the eight forecast targets."
        )
    if set(runtime_result.model_metadata) != set(ALL_FORECAST_TARGETS):
        raise RuntimeForecastProviderError(
            "Runtime result must contain metadata for exactly the eight forecast targets."
        )

    forecasts: dict[str, tuple[float, ...]] = {}
    model_metadata: dict[str, dict[str, Any]] = {}
    for target in ALL_FORECAST_TARGETS:
        values = runtime_result.forecasts[target]
        if (
            isinstance(values, (str, bytes))
            or not hasattr(values, "__len__")
            or len(values) != 24
        ):
            raise RuntimeForecastProviderError(
                f"Runtime target '{target}' must contain exactly 24 values."
            )
        converted: list[float] = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise RuntimeForecastProviderError(
                    f"Runtime target '{target}' contains a non-numeric value."
                )
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise RuntimeForecastProviderError(
                    f"Runtime target '{target}' contains a non-finite value."
                )
            converted.append(numeric_value)
        forecasts[target] = tuple(converted)

        metadata = _json_mapping(
            runtime_result.model_metadata[target],
            f"model metadata for '{target}'",
        )
        if metadata.get("status") != "approved":
            raise RuntimeForecastProviderError(
                f"Runtime model metadata for '{target}' is not approved."
            )
        model_metadata[target] = metadata

    return _ForecastResult(
        forecasts=forecasts,
        model_metadata=model_metadata,
        input_provenance=input_provenance,
    )
