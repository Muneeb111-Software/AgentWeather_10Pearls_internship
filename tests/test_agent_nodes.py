"""Unit tests for Phase 6 Step 1 deterministic LangGraph nodes."""

import math
import sys
import unittest
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import groq

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.agent.nodes import (  # noqa: E402
    air_quality_forecast_node,
    deterministic_explanation_node,
    explanation_node,
    final_response_node,
    initialize_context_node,
    validation_node,
    weather_forecast_node,
)
from agentweather.agent.groq_client import (  # noqa: E402
    DEFAULT_GROQ_MODEL,
    GroqExplanationClient,
    GroqExplanationError,
)
from agentweather.agent.state import (  # noqa: E402
    CAMS_PROVENANCE_CAVEAT,
    _merge_input_provenance,
    build_initial_state,
)


def _valid_weather_payload() -> dict:
    return {
        "forecasts": {
            "temperature_2m": [12.0 + 0.25 * i for i in range(24)],
            "precipitation": [0.0 if i < 20 else 0.4 for i in range(24)],
            "rain_flag": [0.05 if i < 20 else 0.72 for i in range(24)],
            "relative_humidity_2m": [55.0 + 0.5 * i for i in range(24)],
            "wind_speed_10m": [4.5 + 0.1 * i for i in range(24)],
            "wind_direction_10m": [(i * 15.0) % 360.0 for i in range(24)],
        },
        "model_metadata": {
            "temperature_2m": {"provider": "mock", "status": "mock_only"},
        },
    }


def _valid_air_quality_payload() -> dict:
    return {
        "forecasts": {
            "us_aqi": [68.0 + float(i) for i in range(24)],
            "uv_index": [max(0.0, 5.0 - abs(i - 12) * 0.5) for i in range(24)],
        },
        "model_metadata": {
            "us_aqi": {"provider": "mock", "source_type": "cams_global_estimate"},
        },
    }


class TestAgentNodes(unittest.TestCase):
    """Offline tests for context, provider nodes, validation, fallback text, and final response."""

    def _populated_valid_state(self) -> dict:
        state = build_initial_state("2025-12-30T23:00:00Z", run_id="node-test")
        state["weather_forecasts"] = _valid_weather_payload()["forecasts"]
        state["air_quality_forecasts"] = _valid_air_quality_payload()["forecasts"]
        state["model_metadata"] = {
            **_valid_weather_payload()["model_metadata"],
            **_valid_air_quality_payload()["model_metadata"],
        }
        state["provenance_caveats"] = [CAMS_PROVENANCE_CAVEAT]
        return state

    def test_01_initialize_context_accepts_valid_and_rejects_bad_timestamps(self) -> None:
        valid = build_initial_state("2025-12-30T23:00:00Z", run_id="init-ok")
        out_ok = initialize_context_node(valid)
        self.assertIsNone(out_ok.get("fatal_error"))
        self.assertEqual(out_ok["trace_events"][0]["status"], "ok")

        for noncanonical in (
            "2025-12-30T23:00:00+00:00",
            "2025-12-30 23:00:00Z",
            "2025-12-30T23:00:00",
        ):
            bad_origin = build_initial_state(
                noncanonical,
                target_timestamps_utc=valid["target_timestamps_utc"],
                run_id="bad-canonical",
            )
            out_bad = initialize_context_node(bad_origin)
            self.assertIn("canonical UTC ISO-8601", out_bad["fatal_error"])

        for bad_target in (
            "2025-12-31T00:00:00+00:00",
            "2025-12-31 00:00:00Z",
            "2025-12-31T00:00:00",
        ):
            bad_targets = list(valid["target_timestamps_utc"])
            bad_targets[0] = bad_target
            bad_horizon = build_initial_state(
                "2025-12-30T23:00:00Z",
                target_timestamps_utc=bad_targets,
                run_id="bad-target-canonical",
            )
            out_bad = initialize_context_node(bad_horizon)
            self.assertIn("canonical UTC ISO-8601", out_bad["fatal_error"])

        # Naive origin timestamp
        naive_origin = build_initial_state(
            "2025-12-30T23:00:00",
            target_timestamps_utc=valid["target_timestamps_utc"],
            run_id="bad-naive",
        )
        out_naive = initialize_context_node(naive_origin)
        self.assertIn("UTC-aware", out_naive["fatal_error"])

        # Non-UTC offset
        pkt_origin = build_initial_state(
            "2025-12-30T23:00:00+05:00",
            target_timestamps_utc=valid["target_timestamps_utc"],
            run_id="bad-pkt",
        )
        out_pkt = initialize_context_node(pkt_origin)
        self.assertIn("UTC-aware", out_pkt["fatal_error"])

        # Wrong count (23 instead of 24)
        short_targets = build_initial_state(
            "2025-12-30T23:00:00Z",
            target_timestamps_utc=valid["target_timestamps_utc"][:23],
            run_id="bad-len",
        )
        out_len = initialize_context_node(short_targets)
        self.assertIn("exactly 24", out_len["fatal_error"])

        # Non-increasing target timestamps
        swapped = list(valid["target_timestamps_utc"])
        swapped[5], swapped[4] = swapped[4], swapped[5]
        non_inc = build_initial_state(
            "2025-12-30T23:00:00Z",
            target_timestamps_utc=swapped,
            run_id="bad-order",
        )
        out_order = initialize_context_node(non_inc)
        self.assertIn("strictly increasing", out_order["fatal_error"])

    def test_01b_initialize_context_validates_geographic_coordinates(self) -> None:
        valid = build_initial_state("2025-12-30T23:00:00Z", run_id="geo-ok")

        for lat, lon in ((-90.0, -180.0), (90.0, 180.0), (34.1688, 73.2215)):
            boundary = build_initial_state(
                "2025-12-30T23:00:00Z",
                target_timestamps_utc=valid["target_timestamps_utc"],
                run_id="geo-boundary",
                location={"name": "Test", "latitude": lat, "longitude": lon},
            )
            self.assertIsNone(initialize_context_node(boundary).get("fatal_error"))

        invalid_locations = (
            {"name": "Test", "latitude": -90.1, "longitude": 73.0},
            {"name": "Test", "latitude": 90.1, "longitude": 73.0},
            {"name": "Test", "latitude": 34.0, "longitude": -180.1},
            {"name": "Test", "latitude": 34.0, "longitude": 180.1},
            {"name": "Test", "latitude": math.inf, "longitude": 73.0},
            {"name": "Test", "latitude": 34.0, "longitude": math.nan},
        )
        for location in invalid_locations:
            invalid = build_initial_state(
                "2025-12-30T23:00:00Z",
                target_timestamps_utc=valid["target_timestamps_utc"],
                run_id="geo-bad",
                location=location,
            )
            self.assertIsNotNone(initialize_context_node(invalid).get("fatal_error"))

    def test_02_forecast_nodes_inject_providers_and_preserve_cams_caveat(self) -> None:
        state = build_initial_state("2025-12-30T23:00:00Z", run_id="providers-ok")
        w_out = weather_forecast_node(state, provider=lambda _s: _valid_weather_payload())
        aq_out = air_quality_forecast_node(state, provider=lambda _s: _valid_air_quality_payload())

        self.assertEqual(len(w_out["weather_forecasts"]), 6)
        self.assertEqual(len(aq_out["air_quality_forecasts"]), 2)
        self.assertIn(CAMS_PROVENANCE_CAVEAT, aq_out["provenance_caveats"])

        def _failing_provider(_s: dict) -> dict:
            raise RuntimeError("mock provider failure")

        err_out = weather_forecast_node(state, provider=_failing_provider)
        self.assertIn("mock provider failure", err_out["fatal_error"])

    def test_provider_nodes_preserve_json_input_provenance_and_reject_conflicts(self) -> None:
        state = build_initial_state("2025-12-30T23:00:00Z", run_id="provenance-node")
        provenance = {"validation_result": {"passed": True}, "source": "synthetic"}
        payload = _valid_weather_payload()
        payload["input_provenance"] = provenance

        update = weather_forecast_node(state, provider=lambda _state: payload)
        self.assertEqual(update["input_provenance"], provenance)

        invalid_payload = _valid_weather_payload()
        invalid_payload["input_provenance"] = ["not", "a", "mapping"]
        invalid_update = weather_forecast_node(
            state,
            provider=lambda _state: invalid_payload,
        )
        self.assertIn("input provenance is invalid", invalid_update["fatal_error"])

        with self.assertRaisesRegex(ValueError, "conflicting input provenance"):
            _merge_input_provenance(provenance, {**provenance, "source": "other"})

    def test_03_validation_node_accepts_valid_and_rejects_missing_nonfinite_and_bounds(self) -> None:
        valid_state = self._populated_valid_state()
        res_ok = validation_node(valid_state)
        self.assertTrue(res_ok["validation_passed"])
        self.assertEqual(res_ok.get("validation_errors", []), [])

        # Missing target
        missing = self._populated_valid_state()
        del missing["weather_forecasts"]["wind_speed_10m"]
        self.assertFalse(validation_node(missing)["validation_passed"])

        # Wrong horizon count (23)
        wrong_len = self._populated_valid_state()
        wrong_len["weather_forecasts"]["temperature_2m"] = wrong_len["weather_forecasts"]["temperature_2m"][:23]
        self.assertFalse(validation_node(wrong_len)["validation_passed"])

        # NaN and Infinity rejection
        for bad_num in (math.nan, math.inf, -math.inf):
            bad_state = self._populated_valid_state()
            bad_state["air_quality_forecasts"]["us_aqi"][3] = bad_num
            out = validation_node(bad_state)
            self.assertFalse(out["validation_passed"])
            self.assertIn("non-finite", out["validation_errors"][0])

        # Physical bounds + wind direction 360 exclusive + rain_flag probability bounds
        invalid_cases = [
            ("weather_forecasts", "relative_humidity_2m", 100.5),
            ("weather_forecasts", "relative_humidity_2m", -0.1),
            ("weather_forecasts", "rain_flag", 1.2),
            ("weather_forecasts", "rain_flag", -0.01),
            ("weather_forecasts", "precipitation", -0.2),
            ("weather_forecasts", "wind_speed_10m", -1.0),
            ("air_quality_forecasts", "us_aqi", -5.0),
            ("air_quality_forecasts", "uv_index", -0.1),
            ("weather_forecasts", "wind_direction_10m", 360.0),
            ("weather_forecasts", "wind_direction_10m", -1.0),
        ]
        for bucket, target, bad_val in invalid_cases:
            st = self._populated_valid_state()
            st[bucket][target][0] = bad_val
            out = validation_node(st)
            self.assertFalse(out["validation_passed"], f"Expected failure for {target}={bad_val}")

        # Exact boundary 0.0 is valid for wind direction, rain_flag=0.0/1.0 valid
        boundary = self._populated_valid_state()
        boundary["weather_forecasts"]["wind_direction_10m"][0] = 0.0
        boundary["weather_forecasts"]["wind_direction_10m"][1] = 359.99
        boundary["weather_forecasts"]["rain_flag"][0] = 0.0
        boundary["weather_forecasts"]["rain_flag"][1] = 1.0
        self.assertTrue(validation_node(boundary)["validation_passed"])

        extra_weather = self._populated_valid_state()
        extra_weather["weather_forecasts"]["unexpected_weather"] = [0.0] * 24
        extra_weather_out = validation_node(extra_weather)
        self.assertFalse(extra_weather_out["validation_passed"])
        self.assertTrue(
            any("unexpected_weather" in err for err in extra_weather_out["validation_errors"])
        )

        extra_aq = self._populated_valid_state()
        extra_aq["air_quality_forecasts"]["unexpected_aqi"] = [0.0] * 24
        extra_aq_out = validation_node(extra_aq)
        self.assertFalse(extra_aq_out["validation_passed"])
        self.assertTrue(
            any("unexpected_aqi" in err for err in extra_aq_out["validation_errors"])
        )

    def test_03b_repeated_validation_resets_stale_errors_and_warnings(self) -> None:
        invalid = self._populated_valid_state()
        invalid["air_quality_forecasts"]["us_aqi"][10] = -25.0
        invalid["validation_errors"] = ["old error"]
        invalid["validation_warnings"] = ["old warning"]

        first = validation_node(invalid)
        invalid.update(first)
        self.assertFalse(invalid["validation_passed"])
        self.assertTrue(invalid["validation_errors"])

        invalid["air_quality_forecasts"]["us_aqi"][10] = 68.0
        second = validation_node(invalid)
        invalid.update(second)
        self.assertTrue(invalid["validation_passed"])
        self.assertEqual(invalid["validation_errors"], [])
        self.assertEqual(invalid["validation_warnings"], [])

    def test_04_deterministic_explanation_and_final_response_preserve_exact_numbers(self) -> None:
        state = self._populated_valid_state()
        state["input_provenance"] = {
            "validation_result": {"passed": True},
            "source": "synthetic",
        }
        original_aqi = list(state["air_quality_forecasts"]["us_aqi"])
        state.update(validation_node(state))

        exp = deterministic_explanation_node(state)
        self.assertEqual(exp["explanation_source"], "deterministic_fallback")
        self.assertIn("not ground-station observations", exp["explanation_text"])
        state.update(exp)

        final_update = final_response_node(state)
        resp = final_update["final_response"]
        self.assertEqual(resp["status"], "ok")
        self.assertTrue(resp["validation"]["passed"])
        self.assertEqual(len(resp["forecasts"]), 8)
        self.assertEqual(resp["forecasts"]["us_aqi"], original_aqi)
        self.assertEqual(resp["input_provenance"], state["input_provenance"])
        self.assertEqual(resp["explanation"]["source"], "deterministic_fallback")
        self.assertIn(CAMS_PROVENANCE_CAVEAT, resp["provenance_caveats"])

    def test_05_groq_explanation_success_prompt_and_numeric_preservation(self) -> None:
        state = self._populated_valid_state()
        state.update(validation_node(state))
        original = json.loads(json.dumps(state["weather_forecasts"]))
        original.update(json.loads(json.dumps(state["air_quality_forecasts"])))

        seen_prompts = []

        class MockProvider:
            def generate(self, prompt: str) -> str:
                seen_prompts.append(prompt)
                return "Mocked Groq weather and air-quality explanation."

        out = explanation_node(state, provider=MockProvider())
        self.assertEqual(out["explanation_source"], "groq")
        self.assertEqual(out["explanation_text"], "Mocked Groq weather and air-quality explanation.")

        prompt = seen_prompts[0]
        payload = json.loads(prompt.split("\n", 1)[1])
        self.assertEqual(payload["location"]["name"], "Abbottabad, Pakistan")
        self.assertEqual(payload["forecast_origin_utc"], "2025-12-30T23:00:00Z")
        self.assertEqual(len(payload["horizon_timestamps_utc"]), 24)
        self.assertEqual(len(payload["forecasts"]), 8)
        for target, target_payload in payload["forecasts"].items():
            self.assertEqual(len(target_payload["hourly_values"]), 24)
        self.assertIn(CAMS_PROVENANCE_CAVEAT, payload["provenance_caveat"])
        self.assertEqual(payload["horizon_timestamps_utc"], state["target_timestamps_utc"])

        for target, values in state["weather_forecasts"].items():
            self.assertEqual(values, original[target])
        for target, values in state["air_quality_forecasts"].items():
            self.assertEqual(values, original[target])

    def test_06_groq_fallback_modes_and_stale_explanation_reset(self) -> None:
        state = self._populated_valid_state()
        state.update(validation_node(state))

        class MissingKeyProvider:
            def generate(self, prompt: str) -> str:
                raise GroqExplanationError("missing_api_key")

        missing = explanation_node(state, provider=MissingKeyProvider())
        self.assertEqual(missing["explanation_source"], "deterministic_fallback")
        self.assertIn("24-hour forecast summary", missing["explanation_text"])
        self.assertIn("missing_api_key", missing["trace_events"][0]["detail"])

        class EmptyProvider:
            def generate(self, prompt: str) -> str:
                return "   "

        empty = explanation_node(state, provider=EmptyProvider())
        self.assertEqual(empty["explanation_source"], "deterministic_fallback")
        self.assertIn("empty_response", empty["trace_events"][0]["detail"])

        class UnexpectedProvider:
            def generate(self, prompt: str) -> str:
                raise RuntimeError("secret-like raw exception")

        unexpected = explanation_node(state, provider=UnexpectedProvider())
        self.assertEqual(unexpected["explanation_source"], "deterministic_fallback")
        serialized = json.dumps(unexpected)
        self.assertNotIn("secret-like raw exception", serialized)

        invalid = dict(state)
        invalid["validation_passed"] = False
        invalid["explanation_text"] = "stale text"
        invalid["explanation_source"] = "groq"
        called = False

        class MustNotRun:
            def generate(self, prompt: str) -> str:
                nonlocal called
                called = True
                return "should not run"

        skipped = explanation_node(invalid, provider=MustNotRun())
        self.assertFalse(called)
        self.assertEqual(skipped["explanation_source"], "skipped")
        self.assertEqual(skipped["explanation_text"], "")


class TestGroqExplanationClient(unittest.TestCase):
    """Offline tests for the lazy Groq SDK wrapper."""

    def test_missing_key_does_not_construct_client(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            factory_called = False

            def factory(**kwargs):
                nonlocal factory_called
                factory_called = True
                return object()

            client = GroqExplanationClient(sdk_factory=factory)
            with self.assertRaises(GroqExplanationError) as raised:
                client.generate("prompt")

        self.assertFalse(factory_called)
        self.assertEqual(raised.exception.category, "missing_api_key")

    def test_empty_key_does_not_construct_client(self) -> None:
        factory = mock.Mock()
        client = GroqExplanationClient(api_key="   ", sdk_factory=factory)
        with self.assertRaises(GroqExplanationError) as raised:
            client.generate("prompt")
        factory.assert_not_called()
        self.assertEqual(raised.exception.category, "missing_api_key")

    def test_successful_mock_response(self) -> None:
        sdk = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=mock.Mock(
                        return_value=SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(content="A concise explanation.")
                                )
                            ]
                        )
                    )
                )
            )
        )
        client = GroqExplanationClient(api_key="test-key", sdk_factory=lambda **kwargs: sdk)
        self.assertEqual(client.generate("controlled prompt"), "A concise explanation.")
        call = sdk.chat.completions.create.call_args
        self.assertEqual(call.kwargs["temperature"], 0.2)
        self.assertEqual(call.kwargs["timeout"], 20.0)
        self.assertEqual(call.kwargs["model"], "openai/gpt-oss-120b")
        self.assertEqual(DEFAULT_GROQ_MODEL, "openai/gpt-oss-120b")
        self.assertFalse(call.kwargs.get("stream", False))

    def test_model_override_is_preserved(self) -> None:
        sdk = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=mock.Mock(
                        return_value=SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(content="Override response.")
                                )
                            ]
                        )
                    )
                )
            )
        )
        client = GroqExplanationClient(
            api_key="test-key",
            model="custom/model",
            sdk_factory=lambda **kwargs: sdk,
        )
        self.assertEqual(client.generate("controlled prompt"), "Override response.")
        call = sdk.chat.completions.create.call_args
        self.assertEqual(call.kwargs["model"], "custom/model")

    def test_client_initialization_failure(self) -> None:
        def failing_factory(**kwargs):
            raise RuntimeError("sdk initialization secret")

        client = GroqExplanationClient(api_key="test-key", sdk_factory=failing_factory)
        with self.assertRaises(GroqExplanationError) as raised:
            client.generate("prompt")
        self.assertEqual(raised.exception.category, "client_initialization_failure")

    def test_sdk_failure_categories(self) -> None:
        class FakeTimeout(Exception):
            pass

        class FakeConnection(Exception):
            pass

        class FakeAPIError(Exception):
            pass

        for exc_type, patch_name, category in (
            (FakeTimeout, "APITimeoutError", "timeout"),
            (FakeConnection, "APIConnectionError", "connection_failure"),
            (FakeAPIError, "APIError", "api_failure"),
        ):
            sdk = SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=mock.Mock(side_effect=exc_type("raw sdk secret"))
                    )
                )
            )
            client = GroqExplanationClient(
                api_key="test-key",
                sdk_factory=lambda **kwargs: sdk,
            )
            with mock.patch.object(groq, patch_name, exc_type):
                with self.assertRaises(GroqExplanationError) as raised:
                    client.generate("prompt")
            self.assertEqual(raised.exception.category, category)
            self.assertNotIn("raw sdk secret", str(raised.exception))

    def test_unexpected_and_empty_responses(self) -> None:
        unexpected_sdk = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=mock.Mock(side_effect=RuntimeError("raw unexpected secret"))
                )
            )
        )
        unexpected = GroqExplanationClient(
            api_key="test-key",
            sdk_factory=lambda **kwargs: unexpected_sdk,
        )
        with self.assertRaises(GroqExplanationError) as raised:
            unexpected.generate("prompt")
        self.assertEqual(raised.exception.category, "unexpected_provider_error")

        empty_sdk = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=mock.Mock(
                        return_value=SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(content="   ")
                                )
                            ]
                        )
                    )
                )
            )
        )
        empty = GroqExplanationClient(
            api_key="test-key",
            sdk_factory=lambda **kwargs: empty_sdk,
        )
        with self.assertRaises(GroqExplanationError) as raised:
            empty.generate("prompt")
        self.assertEqual(raised.exception.category, "empty_response")


if __name__ == "__main__":
    unittest.main()
