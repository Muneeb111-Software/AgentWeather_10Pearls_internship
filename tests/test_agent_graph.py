"""End-to-end offline LangGraph tests for Phase 6 Step 1 workflow topology."""

import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.agent import (  # noqa: E402
    CAMS_PROVENANCE_CAVEAT,
    WEATHER_TARGETS,
    build_agent_graph,
    build_initial_state,
    make_unapproved_registry_provider,
)
from agentweather.models.config import PROJECT_ROOT  # noqa: E402
from agentweather.registry import (  # noqa: E402
    LocalFilesystemRegistryBackend,
    RegistryStatus,
    RuntimeModelResolver,
)
from tests.test_agent_nodes import _valid_air_quality_payload, _valid_weather_payload  # noqa: E402


class TestAgentGraph(unittest.TestCase):
    """Verify parallel fan-out, conditional routing, offline isolation, and governance checks."""

    def test_01_parallel_execution_and_full_graph_success_offline(self) -> None:
        barrier = threading.Barrier(2, timeout=2.0)

        def parallel_weather(_state: dict) -> dict:
            barrier.wait()
            return _valid_weather_payload()

        def parallel_aq(_state: dict) -> dict:
            barrier.wait()
            return _valid_air_quality_payload()

        # Block any accidental external HTTP or Groq client usage.
        with mock.patch("requests.get", side_effect=AssertionError("External HTTP forbidden")), mock.patch(
            "groq.Groq", side_effect=AssertionError("Groq SDK forbidden in Step 1")
        ):
            graph = build_agent_graph(
                weather_provider=parallel_weather,
                air_quality_provider=parallel_aq,
                explanation_provider=None,
            )
            initial = build_initial_state("2025-12-30T23:00:00Z", run_id="graph-ok")
            result = graph.invoke(initial)

        resp = result["final_response"]
        self.assertEqual(resp["status"], "ok")
        self.assertTrue(resp["validation"]["passed"])
        self.assertEqual(resp["explanation"]["source"], "deterministic_fallback")
        self.assertIn(CAMS_PROVENANCE_CAVEAT, resp["provenance_caveats"])
        self.assertEqual(len(resp["forecasts"]), 8)

        executed_nodes = [ev["node"] for ev in result["trace_events"]]
        self.assertIn("initialize_context", executed_nodes)
        self.assertIn("weather_forecast", executed_nodes)
        self.assertIn("air_quality_forecast", executed_nodes)
        self.assertIn("validation", executed_nodes)
        self.assertIn("deterministic_explanation", executed_nodes)
        self.assertIn("final_response", executed_nodes)

        state_final_events = [
            ev for ev in result["trace_events"] if ev["node"] == "final_response"
        ]
        response_final_events = [
            ev for ev in resp["trace_events"] if ev["node"] == "final_response"
        ]
        self.assertEqual(len(state_final_events), 1)
        self.assertEqual(response_final_events, [])

    def test_02_invalid_context_skips_forecasts_validation_and_explanation(self) -> None:
        weather_called = False

        def unexpected_weather(_state: dict) -> dict:
            nonlocal weather_called
            weather_called = True
            return _valid_weather_payload()

        graph = build_agent_graph(
            weather_provider=unexpected_weather,
            air_quality_provider=lambda _s: _valid_air_quality_payload(),
        )
        bad_initial = build_initial_state(
            "2025-12-30T23:00:00",
            target_timestamps_utc=["2025-12-31T00:00:00+00:00"] * 24,
            run_id="bad-ctx",
        )
        result = graph.invoke(bad_initial)

        self.assertFalse(weather_called)
        resp = result["final_response"]
        self.assertEqual(resp["status"], "error")
        self.assertFalse(resp["validation"]["passed"])
        self.assertEqual(resp["explanation"]["source"], "skipped")
        self.assertNotIn("validation", [e["node"] for e in result["trace_events"]])

    def test_03_invalid_forecast_routes_past_explanation_to_error_response(self) -> None:
        def bad_aq(_state: dict) -> dict:
            payload = _valid_air_quality_payload()
            payload["forecasts"]["us_aqi"][10] = -25.0
            return payload

        graph = build_agent_graph(
            weather_provider=lambda _s: _valid_weather_payload(),
            air_quality_provider=bad_aq,
        )
        initial = build_initial_state("2025-12-30T23:00:00Z", run_id="bad-forecast")
        result = graph.invoke(initial)

        resp = result["final_response"]
        self.assertEqual(resp["status"], "error")
        self.assertFalse(resp["validation"]["passed"])
        self.assertEqual(resp["explanation"]["source"], "skipped")
        self.assertEqual(resp["explanation"]["text"], "")
        self.assertNotIn("deterministic_explanation", [e["node"] for e in result["trace_events"]])
        self.assertTrue(any("us_aqi[10]" in err for err in resp["validation"]["errors"]))

    def test_04_real_registry_resolver_enforces_candidate_governance_without_mutation(self) -> None:
        backend = LocalFilesystemRegistryBackend(
            PROJECT_ROOT / "models" / "registry",
            project_root=PROJECT_ROOT,
        )
        before_records = backend.list_versions()
        self.assertEqual(len(before_records), 22)
        self.assertTrue(all(rec.status == RegistryStatus.CANDIDATE for rec in before_records))

        resolver = RuntimeModelResolver(backend)
        gov_weather = make_unapproved_registry_provider(resolver, WEATHER_TARGETS)
        graph = build_agent_graph(
            weather_provider=gov_weather,
            air_quality_provider=lambda _s: _valid_air_quality_payload(),
        )
        initial = build_initial_state("2025-12-30T23:00:00Z", run_id="gov-check")
        result = graph.invoke(initial)

        resp = result["final_response"]
        self.assertEqual(resp["status"], "error")
        self.assertIn("NoApprovedModelError", resp["fatal_error"])
        self.assertEqual(resp["explanation"]["source"], "skipped")

        after_records = backend.list_versions()
        self.assertEqual(len(after_records), 22)
        self.assertTrue(all(rec.status == RegistryStatus.CANDIDATE for rec in after_records))

    def test_05_injected_groq_provider_and_invalid_forecast_routing(self) -> None:
        class MockExplanationProvider:
            def __init__(self) -> None:
                self.calls = 0

            def generate(self, prompt: str) -> str:
                self.calls += 1
                return "Injected explanation from mocked Groq."

        provider = MockExplanationProvider()
        graph = build_agent_graph(
            weather_provider=lambda _s: _valid_weather_payload(),
            air_quality_provider=lambda _s: _valid_air_quality_payload(),
            explanation_provider=provider,
        )
        initial = build_initial_state("2025-12-30T23:00:00Z", run_id="groq-provider-ok")
        result = graph.invoke(initial)
        self.assertEqual(result["final_response"]["explanation"]["source"], "groq")
        self.assertEqual(result["final_response"]["explanation"]["text"], "Injected explanation from mocked Groq.")
        self.assertEqual(provider.calls, 1)

        provider.calls = 0

        def bad_aq(_state: dict) -> dict:
            payload = _valid_air_quality_payload()
            payload["forecasts"]["us_aqi"][0] = -1.0
            return payload

        bad_graph = build_agent_graph(
            weather_provider=lambda _s: _valid_weather_payload(),
            air_quality_provider=bad_aq,
            explanation_provider=provider,
        )
        bad_result = bad_graph.invoke(
            build_initial_state("2025-12-30T23:00:00Z", run_id="groq-provider-invalid")
        )
        self.assertEqual(bad_result["final_response"]["explanation"]["source"], "skipped")
        self.assertEqual(provider.calls, 0)


if __name__ == "__main__":
    unittest.main()
