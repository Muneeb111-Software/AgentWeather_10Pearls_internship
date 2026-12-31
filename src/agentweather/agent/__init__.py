"""AgentWeather Phase 6 Step 1: LangGraph orchestration foundation.

Architecture overview:
- Why LangGraph: Provides an explicit typed ``AgentWeatherState``, safe reducer-backed
  parallel fan-out/fan-in execution for weather and air-quality forecast nodes, and
  conditional routing that blocks invalid contexts or failed forecasts before response
  explanation.
- Node roles:
  1. ``initialize_context_node`` validates UTC ``origin_time_utc`` and 24 strictly
     increasing hourly future UTC timestamps.
  2. ``weather_forecast_node`` executes an injected provider for the 6 weather targets
     (with ``rain_flag`` represented as rain probability in ``[0, 1]``).
  3. ``air_quality_forecast_node`` executes an injected provider for ``us_aqi`` and
     ``uv_index`` while preserving the CAMS Global model-estimate provenance caveat.
  4. ``validation_node`` deterministically validates completeness, finiteness, and
     physical domain bounds without ever allowing an LLM to modify predictions.
  5. ``deterministic_explanation_node`` produces a factual fallback narrative strictly
     from validated forecast arrays.
  6. ``final_response_node`` assembles the final structured response dictionary.
- Future integration & current boundaries:
  - Future steps will connect providers that compute the Phase 3 91 origin features and
    Phase 4 94 horizon-conditioned features from a live ``>=168h`` Open-Meteo window and
    load estimators via Phase 5 ``RuntimeModelResolver``.
  - Groq narrative generation is intentionally not wired in Step 1 so workflow behavior
    and fallback paths remain deterministic and offline-testable.
  - All 22 Phase 4 registry entries currently retain ``candidate`` status (no models are
    approved), so ``RuntimeModelResolver`` continues to enforce governance by raising
    ``NoApprovedModelError`` until explicit promotion is completed.
"""

from agentweather.agent.graph import build_agent_graph
from agentweather.agent.nodes import (
    ForecastProvider,
    air_quality_forecast_node,
    deterministic_explanation_node,
    explanation_node,
    final_response_node,
    initialize_context_node,
    make_unapproved_registry_provider,
    validation_node,
    weather_forecast_node,
)
from agentweather.agent.groq_client import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_GROQ_TIMEOUT_SECONDS,
    ExplanationProvider,
    GroqExplanationClient,
    GroqExplanationError,
)
from agentweather.agent.state import (
    ABBOTTABAD_LOCATION,
    AIR_QUALITY_TARGETS,
    ALL_FORECAST_TARGETS,
    CAMS_PROVENANCE_CAVEAT,
    EXPECTED_HORIZON_STEPS,
    WEATHER_TARGETS,
    AgentWeatherState,
    build_initial_state,
    generate_target_timestamps_utc,
)
from agentweather.monitoring_metrics import ForecastMetricsRecorder

__all__ = [
    "ABBOTTABAD_LOCATION",
    "AIR_QUALITY_TARGETS",
    "ALL_FORECAST_TARGETS",
    "AgentWeatherState",
    "CAMS_PROVENANCE_CAVEAT",
    "EXPECTED_HORIZON_STEPS",
    "ForecastProvider",
    "ForecastMetricsRecorder",
    "ExplanationProvider",
    "GroqExplanationClient",
    "GroqExplanationError",
    "DEFAULT_GROQ_MODEL",
    "DEFAULT_GROQ_TIMEOUT_SECONDS",
    "WEATHER_TARGETS",
    "air_quality_forecast_node",
    "build_agent_graph",
    "build_initial_state",
    "deterministic_explanation_node",
    "final_response_node",
    "generate_target_timestamps_utc",
    "explanation_node",
    "initialize_context_node",
    "make_unapproved_registry_provider",
    "validation_node",
    "weather_forecast_node",
]
