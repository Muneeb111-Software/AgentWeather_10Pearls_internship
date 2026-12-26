"""Shared state schema, reducers, and constants for the AgentWeather LangGraph workflow.

All state fields are JSON-serializable Python primitives so LangGraph execution,
checkpointing, and structured tracing remain deterministic and free of secrets,
HTTP clients, or live estimator objects.
"""

from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, TypedDict
from uuid import uuid4

ABBOTTABAD_LOCATION: dict[str, Any] = {
    "name": "Abbottabad, Pakistan",
    "latitude": 34.1688,
    "longitude": 73.2215,
}

WEATHER_TARGETS: tuple[str, ...] = (
    "temperature_2m",
    "precipitation",
    "rain_flag",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
)

AIR_QUALITY_TARGETS: tuple[str, ...] = (
    "us_aqi",
    "uv_index",
)

ALL_FORECAST_TARGETS: tuple[str, ...] = (
    "us_aqi",
    "temperature_2m",
    "precipitation",
    "rain_flag",
    "relative_humidity_2m",
    "uv_index",
    "wind_speed_10m",
    "wind_direction_10m",
)

EXPECTED_HORIZON_STEPS = 24

CAMS_PROVENANCE_CAVEAT = (
    "Air-quality (us_aqi) and UV (uv_index) forecasts are derived from CAMS Global "
    "atmospheric model estimates via Open-Meteo, not ground-station observations."
)


def _append_list_reducer(
    left: list[Any] | None,
    right: list[Any] | None,
) -> list[Any]:
    """Append list updates safely across parallel LangGraph branches without mutation."""
    merged = list(left) if left else []
    if right:
        merged.extend(right)
    return merged


def _unique_append_reducer(
    left: list[str] | None,
    right: list[str] | None,
) -> list[str]:
    """Append string entries while preserving order and removing duplicates."""
    merged = list(left) if left else []
    seen = set(merged)
    for item in right or ():
        if item not in seen:
            merged.append(item)
            seen.add(item)
    return merged


def _merge_dict_reducer(
    left: dict[str, Any] | None,
    right: dict[str, Any] | None,
) -> dict[str, Any]:
    """Merge dictionary updates cleanly across parallel branches without overwriting siblings."""
    merged = dict(left) if left else {}
    if right:
        merged.update(right)
    return merged


def _merge_input_provenance(
    left: dict[str, Any] | None,
    right: dict[str, Any] | None,
) -> dict[str, Any]:
    """Accept identical provenance from parallel branches and reject conflicts."""
    if not left:
        return dict(right) if right else {}
    if not right:
        return dict(left)
    if left != right:
        raise ValueError("Weather and air-quality branches returned conflicting input provenance.")
    return dict(left)


def _merge_fatal_error(left: str | None, right: str | None) -> str | None:
    """Preserve non-empty fatal error strings across concurrent graph nodes."""
    if not left:
        return right
    if not right or right == left:
        return left
    return f"{left}; {right}"


class AgentWeatherState(TypedDict):
    """Typed shared state for the AgentWeather LangGraph orchestration pipeline.

    Fields:
        run_id: Unique string identifier for this graph execution.
        location: Target site metadata dictionary (``name``, ``latitude``, ``longitude``).
        origin_time_utc: Latest completed forecast origin ``t0`` as a UTC ISO-8601 string.
        target_timestamps_utc: Exactly 24 hourly future UTC ISO-8601 strings (``t0+1h .. t0+24h``).
        weather_forecasts: Mapping from each of the 6 weather targets to 24 float forecasts.
            ``rain_flag`` stores rain occurrence probabilities in ``[0.0, 1.0]``.
        air_quality_forecasts: Mapping from ``us_aqi`` and ``uv_index`` to 24 float forecasts.
        model_metadata: Per-target model provenance dictionaries (model name, version,
            registry status, selection role); never holds live estimators or secrets.
        input_provenance: JSON-serializable provenance for the shared input batch.
        provenance_caveats: Explicit provenance statements (including CAMS Global caveats).
        validation_passed: Boolean outcome of ``validation_node``.
        validation_errors: Fatal validation failures collected during execution.
        validation_warnings: Non-fatal diagnostic warnings collected during execution.
        explanation_source: Explanation provenance (``"deterministic_fallback"`` or ``"skipped"``).
        explanation_text: Factual narrative summary grounded strictly in validated numbers.
        final_response: Final structured output dictionary assembled by ``final_response_node``.
        fatal_error: Terminal context or provider error message, if execution could not proceed.
        trace_events: Append-only execution trace entries recorded by each graph node.
    """

    run_id: str
    location: dict[str, Any]
    origin_time_utc: str
    target_timestamps_utc: list[str]

    weather_forecasts: Annotated[dict[str, list[float]], _merge_dict_reducer]
    air_quality_forecasts: Annotated[dict[str, list[float]], _merge_dict_reducer]
    model_metadata: Annotated[dict[str, dict[str, Any]], _merge_dict_reducer]
    input_provenance: Annotated[dict[str, Any], _merge_input_provenance]
    provenance_caveats: Annotated[list[str], _unique_append_reducer]

    validation_passed: bool
    validation_errors: Annotated[list[str], _unique_append_reducer]
    validation_warnings: Annotated[list[str], _unique_append_reducer]

    explanation_source: str
    explanation_text: str

    final_response: dict[str, Any] | None
    fatal_error: Annotated[str | None, _merge_fatal_error]
    trace_events: Annotated[list[dict[str, Any]], _append_list_reducer]


def generate_target_timestamps_utc(origin_time_utc: datetime | str) -> list[str]:
    """Generate 24 strictly hourly future UTC ISO-8601 timestamps from ``origin_time_utc``."""
    if isinstance(origin_time_utc, str):
        if "T" not in origin_time_utc or not origin_time_utc.endswith("Z"):
            raise ValueError(
                "origin_time_utc must use canonical UTC ISO-8601 format "
                "with a 'T' separator and 'Z' suffix."
            )
        parsed = datetime.fromisoformat(origin_time_utc.replace("Z", "+00:00"))
    else:
        parsed = origin_time_utc

    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError("origin_time_utc must be UTC-aware.")

    return [
        (parsed + timedelta(hours=step)).isoformat().replace("+00:00", "Z")
        for step in range(1, EXPECTED_HORIZON_STEPS + 1)
    ]


def build_initial_state(
    origin_time_utc: datetime | str,
    target_timestamps_utc: list[str] | None = None,
    *,
    run_id: str | None = None,
    location: dict[str, Any] | None = None,
) -> AgentWeatherState:
    """Construct a clean initial ``AgentWeatherState`` with UTC timestamps and empty payloads."""
    if isinstance(origin_time_utc, datetime):
        if origin_time_utc.tzinfo is None or origin_time_utc.utcoffset() != timedelta(0):
            raise ValueError("origin_time_utc datetime must have UTC tzinfo.")
        origin_iso = origin_time_utc.isoformat().replace("+00:00", "Z")
    else:
        origin_iso = str(origin_time_utc)

    resolved_targets = (
        list(target_timestamps_utc)
        if target_timestamps_utc is not None
        else generate_target_timestamps_utc(origin_iso)
    )

    return {
        "run_id": run_id if run_id is not None else f"aw-{uuid4().hex[:12]}",
        "location": dict(location) if location is not None else dict(ABBOTTABAD_LOCATION),
        "origin_time_utc": origin_iso,
        "target_timestamps_utc": resolved_targets,
        "weather_forecasts": {},
        "air_quality_forecasts": {},
        "model_metadata": {},
        "input_provenance": {},
        "provenance_caveats": [],
        "validation_passed": False,
        "validation_errors": [],
        "validation_warnings": [],
        "explanation_source": "skipped",
        "explanation_text": "",
        "final_response": None,
        "fatal_error": None,
        "trace_events": [],
    }
