"""Unit tests for Phase 6 Step 1 deterministic LangGraph nodes."""

import math
import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.agent.nodes import (  # noqa: E402
    air_quality_forecast_node,
    deterministic_explanation_node,
    final_response_node,
    initialize_context_node,
    validation_node,
    weather_forecast_node,
)
from agentweather.agent.state import (  # noqa: E402
    CAMS_PROVENANCE_CAVEAT,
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
        self.assertEqual(resp["explanation"]["source"], "deterministic_fallback")
        self.assertIn(CAMS_PROVENANCE_CAVEAT, resp["provenance_caveats"])


if __name__ == "__main__":
    unittest.main()
