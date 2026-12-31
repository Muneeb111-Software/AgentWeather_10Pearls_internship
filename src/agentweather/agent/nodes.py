"""Deterministic workflow nodes and provider interfaces for AgentWeather Phase 6 Step 1.

Each node accepts ``AgentWeatherState`` and returns a partial state update dictionary.
Forecast computation is decoupled via explicit provider callables so Phase 6 Step 1
runs completely offline with mock providers, while future steps can inject
``RuntimeModelResolver``-backed inference without changing orchestration or validation.
"""

from datetime import datetime, timedelta, timezone
import math
import re
import json
from typing import Any, Callable, Mapping, Protocol

from agentweather.agent.state import (
    AIR_QUALITY_TARGETS,
    ALL_FORECAST_TARGETS,
    CAMS_PROVENANCE_CAVEAT,
    EXPECTED_HORIZON_STEPS,
    WEATHER_TARGETS,
    AgentWeatherState,
)
from agentweather.features.forecast_adapter import ForecastFeatureAdapterError
from agentweather.agent.groq_client import ExplanationProvider, GroqExplanationError
from agentweather.ingestion.forecast_input import ForecastInputValidationError
from agentweather.monitoring_metrics import ForecastMetricsRecorder
from agentweather.registry.resolver import (
    AmbiguousApprovedModelError,
    NoApprovedModelError,
    RuntimeModelResolver,
)


class ForecastProvider(Protocol):
    """Callable interface injected into weather or air-quality forecast nodes."""

    def __call__(self, state: AgentWeatherState) -> Mapping[str, Any]:
        """Return ``forecasts`` and optional ``model_metadata``/``provenance_caveats``."""


def _utc_now_iso() -> str:
    """Runtime execution timestamp; this is trace metadata, not a forecast numerical value."""
    return datetime.now(timezone.utc).isoformat()


def _make_trace(node: str, status: str, detail: str = "") -> dict[str, Any]:
    event: dict[str, Any] = {
        "node": node,
        "status": status,
        "timestamp_utc": _utc_now_iso(),
    }
    if detail:
        event["detail"] = detail
    return event


def _note_metrics_failure(
    metrics_recorder: ForecastMetricsRecorder | None,
    run_id: Any,
    exc: Exception,
) -> None:
    if metrics_recorder is None:
        return

    pending: list[BaseException] = [exc]
    visited: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))
        if isinstance(current, (ForecastInputValidationError, ForecastFeatureAdapterError)):
            try:
                metrics_recorder.note_failure(run_id, "input_validation")
            except Exception:
                pass
            return
        if isinstance(current, (NoApprovedModelError, AmbiguousApprovedModelError)):
            try:
                metrics_recorder.note_failure(run_id, "model_resolution")
            except Exception:
                pass
            return
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)


def _parse_strict_utc_iso(value: Any, field_name: str) -> datetime:
    """Parse canonical UTC ISO-8601 timestamps and require a ``T`` separator plus ``Z`` suffix."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{field_name}' must be a non-empty ISO-8601 UTC string.")

    normalized = value.strip()
    if "T" not in normalized:
        raise ValueError(
            f"'{field_name}' must use canonical UTC ISO-8601 format "
            f"with a 'T' separator and 'Z' suffix, got {value!r}."
        )
    if not normalized.endswith("Z"):
        raise ValueError(
            f"'{field_name}' must use canonical UTC ISO-8601 format "
            f"with a 'T' separator and 'Z' suffix (UTC-aware), got {value!r}."
        )
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z", normalized):
        raise ValueError(
            f"'{field_name}' must use canonical UTC ISO-8601 format "
            f"with a 'T' separator and 'Z' suffix, got {value!r}."
        )

    normalized = normalized[:-1] + "+00:00"

    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"'{field_name}' is not a valid ISO-8601 timestamp: {value!r}") from exc

    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError(
            f"'{field_name}' must be UTC-aware with zero offset (+00:00 or Z), got {value!r}."
        )
    return parsed


def _validate_timestamps_pair(
    origin_raw: Any,
    targets_raw: Any,
) -> tuple[datetime, list[datetime], list[str]]:
    """Validate origin and 24 strictly increasing hourly future UTC timestamps."""
    errors: list[str] = []
    origin_dt: datetime | None = None
    target_dts: list[datetime] = []

    try:
        origin_dt = _parse_strict_utc_iso(origin_raw, "origin_time_utc")
    except ValueError as exc:
        errors.append(str(exc))

    if not isinstance(targets_raw, list):
        errors.append("'target_timestamps_utc' must be a list of 24 UTC ISO-8601 strings.")
        return origin_dt or datetime.now(timezone.utc), target_dts, errors

    if len(targets_raw) != EXPECTED_HORIZON_STEPS:
        errors.append(
            f"'target_timestamps_utc' must contain exactly {EXPECTED_HORIZON_STEPS} timestamps, "
            f"got {len(targets_raw)}."
        )

    for idx, raw_ts in enumerate(targets_raw):
        try:
            target_dts.append(_parse_strict_utc_iso(raw_ts, f"target_timestamps_utc[{idx}]"))
        except ValueError as exc:
            errors.append(str(exc))

    if len(target_dts) == len(targets_raw) and target_dts:
        for idx in range(1, len(target_dts)):
            if target_dts[idx] <= target_dts[idx - 1]:
                errors.append(
                    "'target_timestamps_utc' must be strictly increasing "
                    f"(index {idx - 1}: {target_dts[idx - 1].isoformat()} >= index {idx}: {target_dts[idx].isoformat()})."
                )
                break

        if origin_dt is not None:
            if target_dts[0] <= origin_dt:
                errors.append(
                    "'target_timestamps_utc[0]' must be strictly after 'origin_time_utc' "
                    f"({target_dts[0].isoformat()} <= {origin_dt.isoformat()})."
                )
            elif not errors:
                for step_idx, ts in enumerate(target_dts, start=1):
                    expected_ts = origin_dt + timedelta(hours=step_idx)
                    if ts != expected_ts:
                        errors.append(
                            f"'target_timestamps_utc[{step_idx - 1}]' expected {expected_ts.isoformat()} "
                            f"(origin + {step_idx}h), got {ts.isoformat()}."
                        )
                        break

    return origin_dt or datetime.now(timezone.utc), target_dts, errors


def _coerce_float_series(values: Any, target: str) -> list[float]:
    """Convert iterable forecast output into plain Python floats without repairing NaN/inf."""
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise ValueError(f"Forecast payload for '{target}' must be a 1D sequence of numbers.")
    result: list[float] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(
                f"Forecast value for '{target}' must be numeric (excluding bool), got {type(item).__name__}."
            )
        result.append(float(item))
    return result


def make_unapproved_registry_provider(
    resolver: RuntimeModelResolver,
    targets: tuple[str, ...],
) -> Callable[[AgentWeatherState], Mapping[str, Any]]:
    """Create a governance-enforcing provider stub backed by ``RuntimeModelResolver``.

    In Phase 6 Step 1, all 22 Phase 4 registry models remain ``candidate``. Invoking this
    provider checks production approval via ``resolver.resolve(target)`` and raises
    ``NoApprovedModelError`` rather than loading unapproved candidate artifacts.
    """

    def _provider(state: AgentWeatherState) -> Mapping[str, Any]:
        del state
        for target in targets:
            resolver.resolve(target)
        raise AssertionError("Unreachable while zero models are approved.")

    return _provider


def initialize_context_node(
    state: AgentWeatherState,
    *,
    metrics_recorder: ForecastMetricsRecorder | None = None,
) -> dict[str, Any]:
    """Validate run context, location metadata, and 24 strictly increasing future UTC timestamps."""
    if metrics_recorder is not None:
        try:
            metrics_recorder.start_run(state.get("run_id"))
        except Exception:
            pass

    errors: list[str] = []

    run_id = state.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        errors.append("'run_id' must be a non-empty string.")

    location = state.get("location")
    if not isinstance(location, Mapping) or not location.get("name"):
        errors.append("'location' must be a mapping containing a non-empty 'name'.")
    else:
        for coord in ("latitude", "longitude"):
            val = location.get(coord)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                errors.append(f"'location.{coord}' must be a finite numeric coordinate.")
            elif coord == "latitude" and not (-90.0 <= float(val) <= 90.0):
                errors.append("'location.latitude' must be within [-90, 90].")
            elif coord == "longitude" and not (-180.0 <= float(val) <= 180.0):
                errors.append("'location.longitude' must be within [-180, 180].")

    _, _, ts_errors = _validate_timestamps_pair(
        state.get("origin_time_utc"),
        state.get("target_timestamps_utc"),
    )
    errors.extend(ts_errors)

    if errors:
        if metrics_recorder is not None:
            try:
                metrics_recorder.note_failure(state.get("run_id"), "input_validation")
            except Exception:
                pass
        message = "; ".join(errors)
        return {
            "validation_passed": False,
            "validation_errors": errors,
            "fatal_error": message,
            "explanation_source": "skipped",
            "trace_events": [_make_trace("initialize_context", "error", message)],
        }

    return {
        "validation_passed": False,
        "trace_events": [
            _make_trace(
                "initialize_context",
                "ok",
                f"Validated origin={state['origin_time_utc']} and 24 hourly UTC horizons.",
            )
        ],
    }


def _execute_forecast_branch(
    state: AgentWeatherState,
    *,
    node_name: str,
    state_key: str,
    expected_targets: tuple[str, ...],
    provider: ForecastProvider | None,
    require_cams_caveat: bool = False,
    metrics_recorder: ForecastMetricsRecorder | None = None,
) -> dict[str, Any]:
    """Run an injected forecast provider cleanly without modifying numbers or masking errors."""
    if state.get("fatal_error"):
        return {
            "trace_events": [_make_trace(node_name, "skipped", "Skipped due to prior fatal_error.")]
        }

    if provider is None:
        msg = f"No forecast provider injected for '{node_name}'."
        return {
            "fatal_error": msg,
            "validation_errors": [msg],
            "trace_events": [_make_trace(node_name, "error", msg)],
        }

    try:
        payload = provider(state)
    except Exception as exc:
        _note_metrics_failure(metrics_recorder, state.get("run_id"), exc)
        msg = f"{node_name} failed: {type(exc).__name__}: {exc}"
        update = {
            "fatal_error": msg,
            "validation_errors": [msg],
            "trace_events": [_make_trace(node_name, "error", msg)],
        }
        input_provenance = getattr(exc, "input_provenance", None)
        if input_provenance is not None:
            try:
                if not isinstance(input_provenance, Mapping):
                    raise TypeError("Input provenance must be a mapping.")
                update["input_provenance"] = json.loads(
                    json.dumps(dict(input_provenance), allow_nan=False)
                )
            except (TypeError, ValueError) as provenance_exc:
                provenance_msg = (
                    f"{node_name} failure provenance is invalid: "
                    f"{type(provenance_exc).__name__}: {provenance_exc}"
                )
                update["validation_errors"].append(provenance_msg)
        return update

    if not isinstance(payload, Mapping) or not isinstance(payload.get("forecasts"), Mapping):
        msg = f"{node_name} provider must return a mapping containing a 'forecasts' dict."
        return {
            "fatal_error": msg,
            "validation_errors": [msg],
            "trace_events": [_make_trace(node_name, "error", msg)],
        }

    raw_forecasts = payload["forecasts"]
    converted: dict[str, list[float]] = {}
    for target, values in raw_forecasts.items():
        if target not in expected_targets:
            msg = f"{node_name} returned unexpected target '{target}'."
            return {
                "fatal_error": msg,
                "validation_errors": [msg],
                "trace_events": [_make_trace(node_name, "error", msg)],
            }
        try:
            converted[target] = _coerce_float_series(values, target)
        except ValueError as exc:
            msg = f"{node_name} invalid payload: {exc}"
            return {
                "fatal_error": msg,
                "validation_errors": [msg],
                "trace_events": [_make_trace(node_name, "error", msg)],
            }

    metadata = payload.get("model_metadata") or {}
    if not isinstance(metadata, Mapping):
        msg = f"{node_name} provider 'model_metadata' must be a mapping when supplied."
        return {
            "fatal_error": msg,
            "validation_errors": [msg],
            "trace_events": [_make_trace(node_name, "error", msg)],
        }

    input_provenance = payload.get("input_provenance")
    serialized_input_provenance: dict[str, Any] | None = None
    if input_provenance is not None:
        try:
            if not isinstance(input_provenance, Mapping):
                raise TypeError("Input provenance must be a mapping.")
            serialized_input_provenance = json.loads(
                json.dumps(dict(input_provenance), allow_nan=False)
            )
        except (TypeError, ValueError) as exc:
            msg = f"{node_name} provider input provenance is invalid: {exc}"
            return {
                "fatal_error": msg,
                "validation_errors": [msg],
                "trace_events": [_make_trace(node_name, "error", msg)],
            }

    caveats = list(payload.get("provenance_caveats") or [])
    if require_cams_caveat and CAMS_PROVENANCE_CAVEAT not in caveats:
        caveats.append(CAMS_PROVENANCE_CAVEAT)

    warnings = list(payload.get("validation_warnings") or [])
    update: dict[str, Any] = {
        state_key: converted,
        "model_metadata": dict(metadata),
        "trace_events": [
            _make_trace(node_name, "ok", f"Collected {len(converted)} target forecast(s).")
        ],
    }
    if caveats:
        update["provenance_caveats"] = caveats
    if serialized_input_provenance is not None:
        update["input_provenance"] = serialized_input_provenance
    if warnings:
        update["validation_warnings"] = warnings
    return update


def weather_forecast_node(
    state: AgentWeatherState,
    *,
    provider: ForecastProvider | None = None,
    metrics_recorder: ForecastMetricsRecorder | None = None,
) -> dict[str, Any]:
    """Execute the injected weather forecast provider for the 6 weather targets."""
    return _execute_forecast_branch(
        state,
        node_name="weather_forecast",
        state_key="weather_forecasts",
        expected_targets=WEATHER_TARGETS,
        provider=provider,
        require_cams_caveat=False,
        metrics_recorder=metrics_recorder,
    )


def air_quality_forecast_node(
    state: AgentWeatherState,
    *,
    provider: ForecastProvider | None = None,
    metrics_recorder: ForecastMetricsRecorder | None = None,
) -> dict[str, Any]:
    """Execute the injected air-quality/UV provider and preserve the CAMS Global caveat."""
    return _execute_forecast_branch(
        state,
        node_name="air_quality_forecast",
        state_key="air_quality_forecasts",
        expected_targets=AIR_QUALITY_TARGETS,
        provider=provider,
        require_cams_caveat=True,
        metrics_recorder=metrics_recorder,
    )


def _check_value_rules(target: str, idx: int, val: float) -> str | None:
    """Apply physical domain bounds without mutating predictions."""
    if target == "temperature_2m" and not (-90.0 <= val <= 60.0):
        return f"{target}[{idx}] out of physical bounds [-90, 60]: {val}"
    if target == "relative_humidity_2m" and not (0.0 <= val <= 100.0):
        return f"{target}[{idx}] out of range [0, 100]: {val}"
    if target == "rain_flag" and not (0.0 <= val <= 1.0):
        return f"{target}[{idx}] rain probability out of range [0, 1]: {val}"
    if target in ("precipitation", "wind_speed_10m", "us_aqi", "uv_index") and val < 0.0:
        return f"{target}[{idx}] must be non-negative: {val}"
    if target == "wind_direction_10m" and not (0.0 <= val < 360.0):
        return f"{target}[{idx}] must be in [0, 360): {val}"
    return None


def validation_node(state: AgentWeatherState) -> dict[str, Any]:
    """Deterministically validate completeness, timestamps, finiteness, and physical bounds."""
    if state.get("fatal_error"):
        return {
            "validation_passed": False,
            "validation_errors": [],
            "validation_warnings": [],
            "trace_events": [_make_trace("validation", "error", "Aborted due to prior fatal_error.")],
        }

    errors: list[str] = []
    warnings: list[str] = []

    _, _, ts_errors = _validate_timestamps_pair(
        state.get("origin_time_utc"),
        state.get("target_timestamps_utc"),
    )
    errors.extend(ts_errors)

    weather = state.get("weather_forecasts") or {}
    air_quality = state.get("air_quality_forecasts") or {}
    combined: dict[str, Any] = {**weather, **air_quality}

    unexpected_targets = sorted(
        set(weather).union(set(air_quality)).difference(ALL_FORECAST_TARGETS)
    )
    if unexpected_targets:
        errors.append(
            "Unexpected forecast target(s): " + ", ".join(unexpected_targets) + ". "
            "Only the 8 expected targets are allowed."
        )

    missing_targets = [t for t in ALL_FORECAST_TARGETS if t not in combined]
    if missing_targets:
        errors.append(f"Missing required forecast target(s): {', '.join(missing_targets)}.")

    for target in ALL_FORECAST_TARGETS:
        if target not in combined:
            continue
        raw_series = combined[target]
        if isinstance(raw_series, (str, bytes)) or not hasattr(raw_series, "__len__"):
            errors.append(f"Target '{target}' must be a 24-element numeric sequence.")
            continue

        values = list(raw_series)
        if len(values) != EXPECTED_HORIZON_STEPS:
            errors.append(
                f"Target '{target}' must have exactly {EXPECTED_HORIZON_STEPS} values, got {len(values)}."
            )
            continue

        for idx, raw_val in enumerate(values):
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                errors.append(
                    f"{target}[{idx}] must be numeric (excluding bool), got {type(raw_val).__name__}."
                )
                break
            val = float(raw_val)
            if not math.isfinite(val):
                errors.append(f"{target}[{idx}] contains non-finite value ({val}).")
                break
            bound_err = _check_value_rules(target, idx, val)
            if bound_err is not None:
                errors.append(bound_err)
                break

    caveats = state.get("provenance_caveats") or []
    if CAMS_PROVENANCE_CAVEAT not in caveats:
        warnings.append(
            "Missing explicit CAMS Global model-estimate provenance caveat in state; added to final caveats."
        )

    if errors:
        update: dict[str, Any] = {
            "validation_passed": False,
            "validation_errors": errors,
            "validation_warnings": warnings,
            "explanation_source": "skipped",
            "trace_events": [_make_trace("validation", "failed", f"{len(errors)} validation error(s).")],
        }
        if warnings:
            update["provenance_caveats"] = [CAMS_PROVENANCE_CAVEAT]
        return update

    update = {
        "validation_passed": True,
        "validation_errors": [],
        "validation_warnings": warnings,
        "trace_events": [
            _make_trace("validation", "ok", "All 8 targets x 24 horizons passed validation.")
        ],
    }
    if warnings:
        update["provenance_caveats"] = [CAMS_PROVENANCE_CAVEAT]
    return update


def deterministic_explanation_node(state: AgentWeatherState) -> dict[str, Any]:
    """Generate a strictly factual summary from validated forecasts without calling an LLM."""
    if not state.get("validation_passed") or state.get("fatal_error"):
        return {
            "explanation_source": "skipped",
            "explanation_text": "",
            "trace_events": [
                _make_trace("deterministic_explanation", "skipped", "Forecasts not validated.")
            ],
        }

    weather = state["weather_forecasts"]
    aq = state["air_quality_forecasts"]

    temp = weather["temperature_2m"]
    rh = weather["relative_humidity_2m"]
    precip = weather["precipitation"]
    rain_prob = weather["rain_flag"]
    wind_spd = weather["wind_speed_10m"]
    aqi = aq["us_aqi"]
    uv = aq["uv_index"]

    total_precip = sum(precip)
    text = (
        f"24-hour forecast summary from origin {state['origin_time_utc']} "
        f"for {state['location'].get('name', 'Abbottabad, Pakistan')}: "
        f"temperature ranges from {min(temp):.1f} to {max(temp):.1f} C; "
        f"relative humidity spans {min(rh):.0f}% to {max(rh):.0f}%; "
        f"peak rain probability is {max(rain_prob) * 100:.0f}% with cumulative precipitation "
        f"of {total_precip:.2f} mm; "
        f"wind speed reaches {max(wind_spd):.1f} km/h; "
        f"US AQI spans {min(aqi):.0f} to {max(aqi):.0f}; "
        f"UV index peaks at {max(uv):.1f}. "
        f"Note: {CAMS_PROVENANCE_CAVEAT}"
    )

    return {
        "explanation_source": "deterministic_fallback",
        "explanation_text": text,
        "trace_events": [
            _make_trace("deterministic_explanation", "ok", "Generated factual fallback summary.")
        ],
    }


def _build_forecast_explanation_prompt(state: AgentWeatherState) -> str:
    """Create a structured prompt containing copies of all 192 validated forecast values."""
    units = {
        "us_aqi": "US AQI",
        "temperature_2m": "degrees Celsius",
        "precipitation": "millimeters",
        "rain_flag": "probability from 0 to 1",
        "relative_humidity_2m": "percent",
        "uv_index": "UV index",
        "wind_speed_10m": "kilometers per hour",
        "wind_direction_10m": "degrees in [0, 360)",
    }
    weather = state["weather_forecasts"]
    air_quality = state["air_quality_forecasts"]
    forecasts = {
        target: {
            "unit": units[target],
            "hourly_values": list({**weather, **air_quality}[target]),
        }
        for target in ALL_FORECAST_TARGETS
    }
    payload = {
        "location": dict(state["location"]),
        "forecast_origin_utc": state["origin_time_utc"],
        "horizon_timestamps_utc": list(state["target_timestamps_utc"]),
        "forecasts": forecasts,
        "provenance_caveat": CAMS_PROVENANCE_CAVEAT,
    }
    return (
        "Explain the following validated 24-hour forecast. "
        "Each forecast target has exactly 24 values aligned by index with horizon_timestamps_utc.\n"
        + json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    )


def explanation_node(
    state: AgentWeatherState,
    *,
    provider: ExplanationProvider | None = None,
) -> dict[str, Any]:
    """Use an injected explanation provider, with deterministic fallback for every failure."""
    if not state.get("validation_passed") or state.get("fatal_error"):
        return {
            "explanation_source": "skipped",
            "explanation_text": "",
            "trace_events": [
                _make_trace("deterministic_explanation", "skipped", "Forecasts not validated.")
            ],
        }

    if provider is None:
        return deterministic_explanation_node(state)

    prompt = _build_forecast_explanation_prompt(state)
    try:
        text = provider.generate(prompt)
    except GroqExplanationError as exc:
        fallback = deterministic_explanation_node(state)
        fallback["explanation_source"] = "deterministic_fallback"
        fallback["trace_events"] = [
            _make_trace(
                "deterministic_explanation",
                "fallback",
                f"Groq fallback: {exc.category}",
            )
        ]
        return fallback
    except Exception:
        fallback = deterministic_explanation_node(state)
        fallback["trace_events"] = [
            _make_trace(
                "deterministic_explanation",
                "fallback",
                "Groq fallback: unexpected_provider_error",
            )
        ]
        return fallback

    if not isinstance(text, str) or not text.strip():
        fallback = deterministic_explanation_node(state)
        fallback["trace_events"] = [
            _make_trace(
                "deterministic_explanation",
                "fallback",
                "Groq fallback: empty_response",
            )
        ]
        return fallback

    return {
        "explanation_source": "groq",
        "explanation_text": text.strip(),
        "trace_events": [
            _make_trace("deterministic_explanation", "ok", "Generated Groq explanation.")
        ],
    }


def final_response_node(
    state: AgentWeatherState,
    *,
    metrics_recorder: ForecastMetricsRecorder | None = None,
) -> dict[str, Any]:
    """Assemble the final structured payload preserving exact validated forecast arrays."""
    passed = bool(state.get("validation_passed")) and not state.get("fatal_error")
    weather = state.get("weather_forecasts") or {}
    aq = state.get("air_quality_forecasts") or {}
    combined_forecasts = {
        target: list(vals)
        for target, vals in {**weather, **aq}.items()
    }

    caveats = list(state.get("provenance_caveats") or [])
    if CAMS_PROVENANCE_CAVEAT not in caveats:
        caveats.append(CAMS_PROVENANCE_CAVEAT)

    response: dict[str, Any] = {
        "status": "ok" if passed else "error",
        "run_id": state.get("run_id"),
        "location": dict(state.get("location") or {}),
        "origin_time_utc": state.get("origin_time_utc"),
        "target_timestamps_utc": list(state.get("target_timestamps_utc") or []),
        "forecasts": combined_forecasts,
        "validation": {
            "passed": passed,
            "errors": list(state.get("validation_errors") or []),
            "warnings": list(state.get("validation_warnings") or []),
        },
        "model_metadata": {k: dict(v) for k, v in (state.get("model_metadata") or {}).items()},
        "input_provenance": dict(state.get("input_provenance") or {}),
        "explanation": {
            "source": state.get("explanation_source", "skipped"),
            "text": state.get("explanation_text", ""),
        },
        "provenance_caveats": caveats,
        "fatal_error": state.get("fatal_error"),
        "trace_events": list(state.get("trace_events") or []),
    }

    if metrics_recorder is not None:
        try:
            metrics_recorder.finish_run(state.get("run_id"), success=passed)
        except Exception:
            pass

    return {
        "final_response": response,
        "trace_events": [_make_trace("final_response", "ok" if passed else "error")],
    }
