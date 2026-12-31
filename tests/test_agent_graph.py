"""End-to-end offline LangGraph tests for Phase 6 Step 1 workflow topology."""

import sys
import json
import tempfile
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
from agentweather.agent.runtime_forecast_provider import (  # noqa: E402
    RuntimeForecastProviderPair,
)
from agentweather.models.config import PROJECT_ROOT  # noqa: E402
from agentweather.models.runtime_forecaster import RuntimeForecaster  # noqa: E402
from agentweather.monitoring_metrics import ForecastMetricsRecorder  # noqa: E402
from agentweather.registry import (  # noqa: E402
    LocalFilesystemRegistryBackend,
    NoApprovedModelError,
    RegistryStatus,
    RuntimeModelResolver,
)
from tests.test_forecast_input import _build  # noqa: E402
from tests.test_agent_nodes import _valid_air_quality_payload, _valid_weather_payload  # noqa: E402
from tests.test_runtime_forecaster import _make_backend  # noqa: E402


class TestAgentGraph(unittest.TestCase):
    """Verify parallel fan-out, conditional routing, offline isolation, and governance checks."""

    def test_metrics_record_synthetic_success_without_changing_response(self) -> None:
        metrics = ForecastMetricsRecorder(execution_kind="synthetic")
        graph = build_agent_graph(
            weather_provider=lambda _state: _valid_weather_payload(),
            air_quality_provider=lambda _state: _valid_air_quality_payload(),
            metrics_recorder=metrics,
        )
        initial = build_initial_state("2025-12-30T23:00:00Z", run_id="metrics-success")

        result = graph.invoke(initial)
        snapshot = metrics.snapshot()

        self.assertEqual(snapshot["total_forecast_runs"], 1)
        self.assertEqual(snapshot["successful_forecast_runs"], 1)
        self.assertEqual(snapshot["records"][0]["execution_kind"], "synthetic")
        self.assertEqual(snapshot["records"][0]["outcome"], "success")
        self.assertGreaterEqual(snapshot["records"][0]["duration_ms"], 0.0)
        self.assertNotIn("metrics", result["final_response"])
        self.assertEqual(
            result["final_response"]["forecasts"]["temperature_2m"],
            _valid_weather_payload()["forecasts"]["temperature_2m"],
        )

    def test_metrics_record_input_validation_failure(self) -> None:
        metrics = ForecastMetricsRecorder(execution_kind="synthetic")
        graph = build_agent_graph(
            weather_provider=lambda _state: self.fail("Forecast provider must be skipped."),
            air_quality_provider=lambda _state: self.fail("Forecast provider must be skipped."),
            metrics_recorder=metrics,
        )
        initial = build_initial_state(
            "2025-12-30T23:00:00Z",
            run_id="metrics-invalid-input",
        )
        initial["origin_time_utc"] = "invalid-origin"

        result = graph.invoke(initial)
        record = metrics.records[0]

        self.assertEqual(result["final_response"]["status"], "error")
        self.assertEqual(record["outcome"], "failure")
        self.assertTrue(record["input_validation_failure"])
        self.assertFalse(record["model_resolution_failure"])

    def test_metrics_classify_model_resolution_failure_without_exception_text(self) -> None:
        metrics = ForecastMetricsRecorder(execution_kind="synthetic")

        def fail_resolution(_state: dict) -> dict:
            raise NoApprovedModelError("no approved model")

        graph = build_agent_graph(
            weather_provider=fail_resolution,
            air_quality_provider=lambda _state: _valid_air_quality_payload(),
            metrics_recorder=metrics,
        )

        graph.invoke(
            build_initial_state("2025-12-30T23:00:00Z", run_id="metrics-model-failure")
        )
        record = metrics.records[0]

        self.assertEqual(record["outcome"], "failure")
        self.assertTrue(record["model_resolution_failure"])
        self.assertNotIn("no approved model", metrics.to_json())

    def test_metrics_persistence_failure_does_not_fail_forecast(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            blocker = Path(tmpdir) / "not-a-directory"
            blocker.write_text("block", encoding="utf-8")
            metrics = ForecastMetricsRecorder(
                execution_kind="synthetic",
                storage_path=blocker / "metrics.jsonl",
            )
            graph = build_agent_graph(
                weather_provider=lambda _state: _valid_weather_payload(),
                air_quality_provider=lambda _state: _valid_air_quality_payload(),
                metrics_recorder=metrics,
            )

            result = graph.invoke(
                build_initial_state("2025-12-30T23:00:00Z", run_id="metrics-write-error")
            )

        self.assertEqual(result["final_response"]["status"], "ok")
        self.assertEqual(
            result["final_response"]["forecasts"]["temperature_2m"],
            _valid_weather_payload()["forecasts"]["temperature_2m"],
        )
        self.assertEqual(metrics.snapshot()["total_forecast_runs"], 0)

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

    def test_runtime_provider_integrates_approved_synthetic_models_end_to_end(self) -> None:
        batch = _build()

        with tempfile.TemporaryDirectory() as tmpdir:
            backend = _make_backend(Path(tmpdir))
            forecaster = RuntimeForecaster(RuntimeModelResolver(backend))
            providers = RuntimeForecastProviderPair(
                input_batch_provider=lambda _state: batch,
                runtime_forecaster=forecaster,
            )
            graph = build_agent_graph(
                weather_provider=providers.weather_provider,
                air_quality_provider=providers.air_quality_provider,
                explanation_provider=None,
            )
            initial = build_initial_state(
                batch.origin_time_utc.to_pydatetime(),
                run_id="runtime-provider-success",
            )
            result = graph.invoke(initial)

        response = result["final_response"]
        self.assertEqual(response["status"], "ok")
        self.assertEqual(set(response["forecasts"]), set(WEATHER_TARGETS) | {"us_aqi", "uv_index"})
        self.assertEqual(response["input_provenance"], batch.provenance)
        self.assertEqual(set(response["model_metadata"]), set(response["forecasts"]))
        self.assertTrue(
            all(
                response["model_metadata"][target]["status"] == RegistryStatus.APPROVED.value
                for target in response["forecasts"]
            )
        )
        self.assertTrue(response["origin_time_utc"].endswith("Z"))
        self.assertTrue(all(value.endswith("Z") for value in response["target_timestamps_utc"]))
        json.dumps(response)

    def test_runtime_provider_candidate_only_registry_fails_closed_without_loading(self) -> None:
        batch = _build()
        backend = LocalFilesystemRegistryBackend(
            PROJECT_ROOT / "models" / "registry",
            project_root=PROJECT_ROOT,
        )
        records_before = backend.list_versions()
        self.assertEqual(len(records_before), 22)
        self.assertTrue(all(record.status == RegistryStatus.CANDIDATE for record in records_before))

        class MockExplanationProvider:
            def __init__(self) -> None:
                self.calls = 0

            def generate(self, _prompt: str) -> str:
                self.calls += 1
                return "This must not be called."

        explanation = MockExplanationProvider()
        providers = RuntimeForecastProviderPair(
            input_batch_provider=lambda _state: batch,
            runtime_forecaster=RuntimeForecaster(RuntimeModelResolver(backend)),
        )
        graph = build_agent_graph(
            weather_provider=providers.weather_provider,
            air_quality_provider=providers.air_quality_provider,
            explanation_provider=explanation,
        )
        initial = build_initial_state(
            batch.origin_time_utc.to_pydatetime(),
            run_id="runtime-candidate-only",
        )
        with mock.patch.object(
            backend,
            "load_model_bundle",
            side_effect=AssertionError("Candidate artifact loading is forbidden."),
        ) as load_spy:
            result = graph.invoke(initial)

        response = result["final_response"]
        self.assertEqual(response["status"], "error")
        self.assertIn("NoApprovedModelError", response["fatal_error"])
        self.assertEqual(response["explanation"]["source"], "skipped")
        self.assertEqual(explanation.calls, 0)
        self.assertEqual(response["input_provenance"], batch.provenance)
        load_spy.assert_not_called()
        records_after = backend.list_versions()
        self.assertEqual(len(records_after), 22)
        self.assertTrue(all(record.status == RegistryStatus.CANDIDATE for record in records_after))

    def test_parallel_providers_reject_conflicting_input_provenance(self) -> None:
        provenance_a = {"source": "weather"}
        provenance_b = {"source": "air-quality"}
        graph = build_agent_graph(
            weather_provider=lambda _state: {
                **_valid_weather_payload(),
                "input_provenance": provenance_a,
            },
            air_quality_provider=lambda _state: {
                **_valid_air_quality_payload(),
                "input_provenance": provenance_b,
            },
        )
        initial = build_initial_state("2025-12-30T23:00:00Z", run_id="conflicting-provenance")
        with self.assertRaisesRegex(ValueError, "conflicting input provenance"):
            graph.invoke(initial)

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
