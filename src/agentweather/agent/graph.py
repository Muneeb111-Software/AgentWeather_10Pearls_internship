"""Compiled LangGraph StateGraph orchestration for AgentWeather Phase 6 Step 1.

Workflow topology:
    START -> initialize_context
      |--(valid context)----> [weather_forecast, air_quality_forecast] (parallel fan-out)
      |--(invalid context)--> final_response -> END
    [weather_forecast, air_quality_forecast] -> validation
      |--(validation_passed & no fatal_error)--> deterministic_explanation -> final_response -> END
      |--(validation failed or fatal_error)-----> final_response -> END
"""

from functools import partial
from typing import Literal

from langgraph.graph import END, START, StateGraph

from agentweather.agent.nodes import (
    ForecastProvider,
    air_quality_forecast_node,
    explanation_node,
    final_response_node,
    initialize_context_node,
    validation_node,
    weather_forecast_node,
)
from agentweather.agent.groq_client import ExplanationProvider
from agentweather.agent.state import AgentWeatherState
from agentweather.monitoring_metrics import ForecastMetricsRecorder


def _route_after_init(
    state: AgentWeatherState,
) -> list[str] | str:
    """Fan out to weather + air-quality nodes when context is valid, else abort cleanly."""
    if state.get("fatal_error"):
        return "final_response"
    return ["weather_forecast", "air_quality_forecast"]


def _route_after_validation(
    state: AgentWeatherState,
) -> Literal["deterministic_explanation", "final_response"]:
    """Allow explanation generation only when all 8 x 24 forecasts pass validation."""
    if state.get("validation_passed") and not state.get("fatal_error"):
        return "deterministic_explanation"
    return "final_response"


def build_agent_graph(
    *,
    weather_provider: ForecastProvider,
    air_quality_provider: ForecastProvider,
    explanation_provider: ExplanationProvider | None = None,
    metrics_recorder: ForecastMetricsRecorder | None = None,
):
    """Compile the graph with injected providers and optional local run metrics."""
    if weather_provider is None or air_quality_provider is None:
        raise ValueError("Both 'weather_provider' and 'air_quality_provider' must be supplied.")

    builder = StateGraph(AgentWeatherState)

    builder.add_node(
        "initialize_context",
        partial(initialize_context_node, metrics_recorder=metrics_recorder),
    )
    builder.add_node(
        "weather_forecast",
        partial(
            weather_forecast_node,
            provider=weather_provider,
            metrics_recorder=metrics_recorder,
        ),
    )
    builder.add_node(
        "air_quality_forecast",
        partial(
            air_quality_forecast_node,
            provider=air_quality_provider,
            metrics_recorder=metrics_recorder,
        ),
    )
    builder.add_node("validation", validation_node)
    builder.add_node(
        "deterministic_explanation",
        partial(explanation_node, provider=explanation_provider),
    )
    builder.add_node(
        "final_response",
        partial(final_response_node, metrics_recorder=metrics_recorder),
    )

    builder.add_edge(START, "initialize_context")
    builder.add_conditional_edges(
        "initialize_context",
        _route_after_init,
        ["weather_forecast", "air_quality_forecast", "final_response"],
    )
    builder.add_edge("weather_forecast", "validation")
    builder.add_edge("air_quality_forecast", "validation")
    builder.add_conditional_edges(
        "validation",
        _route_after_validation,
        {
            "deterministic_explanation": "deterministic_explanation",
            "final_response": "final_response",
        },
    )
    builder.add_edge("deterministic_explanation", "final_response")
    builder.add_edge("final_response", END)

    return builder.compile()
