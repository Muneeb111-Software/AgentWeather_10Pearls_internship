"""Unit tests for Phase 6 Step 1 AgentWeatherState schema and parallel reducers."""

import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.agent.state import (  # noqa: E402
    ALL_FORECAST_TARGETS,
    AgentWeatherState,
    CAMS_PROVENANCE_CAVEAT,
    EXPECTED_HORIZON_STEPS,
    build_initial_state,
    generate_target_timestamps_utc,
    _append_list_reducer,
    _merge_dict_reducer,
    _merge_fatal_error,
    _unique_append_reducer,
)


class TestAgentState(unittest.TestCase):
    """Verify state fields, UTC timestamp generation, reducers, and JSON safety."""

    def test_01_state_schema_contains_all_required_fields_and_targets(self) -> None:
        expected_fields = {
            "run_id",
            "location",
            "origin_time_utc",
            "target_timestamps_utc",
            "weather_forecasts",
            "air_quality_forecasts",
            "model_metadata",
            "input_provenance",
            "provenance_caveats",
            "validation_passed",
            "validation_errors",
            "validation_warnings",
            "explanation_source",
            "explanation_text",
            "final_response",
            "fatal_error",
            "trace_events",
        }
        self.assertEqual(set(AgentWeatherState.__annotations__.keys()), expected_fields)
        self.assertEqual(len(ALL_FORECAST_TARGETS), 8)
        self.assertEqual(EXPECTED_HORIZON_STEPS, 24)
        self.assertIn("not ground-station observations", CAMS_PROVENANCE_CAVEAT)

    def test_02_initial_state_is_json_serializable_with_24_utc_horizons(self) -> None:
        origin = datetime(2025, 12, 30, 23, 0, tzinfo=timezone.utc)
        state = build_initial_state(origin, run_id="test-run-001")

        self.assertEqual(state["run_id"], "test-run-001")
        self.assertEqual(state["origin_time_utc"], "2025-12-30T23:00:00Z")
        self.assertEqual(len(state["target_timestamps_utc"]), 24)
        self.assertEqual(state["target_timestamps_utc"][0], "2025-12-31T00:00:00Z")
        self.assertEqual(state["target_timestamps_utc"][-1], "2025-12-31T23:00:00Z")
        self.assertIsNone(state["fatal_error"])
        self.assertFalse(state["validation_passed"])

        serialized = json.dumps(state)
        self.assertIn("Abbottabad", serialized)

    def test_03_naive_origin_rejected_by_timestamp_generator(self) -> None:
        naive = datetime(2025, 12, 30, 23, 0)
        with self.assertRaises(ValueError):
            generate_target_timestamps_utc(naive)
        with self.assertRaises(ValueError):
            build_initial_state(naive)

    def test_04_reducers_preserve_parallel_updates_without_mutation(self) -> None:
        left_trace = [{"node": "weather_forecast", "status": "ok"}]
        right_trace = [{"node": "air_quality_forecast", "status": "ok"}]
        merged_trace = _append_list_reducer(left_trace, right_trace)
        self.assertEqual(len(merged_trace), 2)
        self.assertEqual(len(left_trace), 1)

        left_meta = {"temperature_2m": {"model": "m1"}}
        right_meta = {"us_aqi": {"model": "m2"}}
        merged_meta = _merge_dict_reducer(left_meta, right_meta)
        self.assertEqual(set(merged_meta.keys()), {"temperature_2m", "us_aqi"})
        self.assertEqual(set(left_meta.keys()), {"temperature_2m"})

        caveats = _unique_append_reducer([CAMS_PROVENANCE_CAVEAT], [CAMS_PROVENANCE_CAVEAT, "extra"])
        self.assertEqual(caveats, [CAMS_PROVENANCE_CAVEAT, "extra"])

        self.assertEqual(_merge_fatal_error(None, "err1"), "err1")
        self.assertEqual(_merge_fatal_error("err1", "err1"), "err1")
        self.assertEqual(_merge_fatal_error("err1", "err2"), "err1; err2")


if __name__ == "__main__":
    unittest.main()
