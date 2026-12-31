"""Offline tests for local AgentWeather forecast metrics."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
import unittest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.monitoring_metrics import ForecastMetricsRecorder


class TestForecastMetricsRecorder(unittest.TestCase):
    def test_counters_outcomes_and_optional_fields(self) -> None:
        recorder = ForecastMetricsRecorder(execution_kind="synthetic")

        self.assertTrue(
            recorder.record_run(
                outcome="success",
                run_id="run-success",
                duration_ms=12.5,
            )
        )
        self.assertTrue(
            recorder.record_run(
                outcome="failure",
                input_validation_failure=True,
                model_resolution_failure=True,
            )
        )

        snapshot = recorder.snapshot()
        self.assertEqual(snapshot["total_forecast_runs"], 2)
        self.assertEqual(snapshot["successful_forecast_runs"], 1)
        self.assertEqual(snapshot["failed_forecast_runs"], 1)
        self.assertEqual(snapshot["input_validation_failures"], 1)
        self.assertEqual(snapshot["model_resolution_failures"], 1)
        self.assertEqual(snapshot["total_duration_ms"], 12.5)
        self.assertEqual(
            snapshot["by_execution_kind"]["synthetic"]["total_forecast_runs"],
            2,
        )
        self.assertEqual(
            snapshot["by_execution_kind"]["production"]["total_forecast_runs"],
            0,
        )
        self.assertNotIn("run_id", snapshot["records"][1])
        self.assertNotIn("duration_ms", snapshot["records"][1])
        self.assertEqual(snapshot["records"][0]["execution_kind"], "synthetic")

    def test_duration_json_serialization_and_utc_timestamp(self) -> None:
        recorder = ForecastMetricsRecorder(execution_kind="synthetic")
        self.assertTrue(recorder.start_run("timed-run"))
        self.assertTrue(recorder.finish_run("timed-run", success=True))

        serialized = recorder.to_json()
        payload = json.loads(serialized)
        record = payload["records"][0]
        self.assertTrue(record["timestamp_utc"].endswith("Z"))
        self.assertGreaterEqual(record["duration_ms"], 0.0)
        self.assertEqual(payload["total_forecast_runs"], 1)
        self.assertEqual(record["outcome"], "success")

    def test_local_jsonl_persistence_reload_and_duplicate_suppression(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "metrics" / "forecast.jsonl"
            recorder = ForecastMetricsRecorder(
                execution_kind="synthetic",
                storage_path=path,
            )
            self.assertTrue(
                recorder.record_run(
                    outcome="failure",
                    run_id="persistent-run",
                    input_validation_failure=True,
                )
            )
            self.assertFalse(
                recorder.record_run(outcome="success", run_id="persistent-run")
            )

            restored = ForecastMetricsRecorder(
                execution_kind="production",
                storage_path=path,
            )
            self.assertEqual(restored.snapshot()["total_forecast_runs"], 1)
            self.assertEqual(restored.snapshot()["failed_forecast_runs"], 1)
            self.assertEqual(
                restored.records[0]["execution_kind"],
                "synthetic",
            )
            self.assertFalse(
                restored.record_run(outcome="success", run_id="persistent-run")
            )
            self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 1)

    def test_invalid_or_sensitive_optional_fields_are_omitted_safely(self) -> None:
        recorder = ForecastMetricsRecorder(execution_kind="synthetic")
        self.assertTrue(
            recorder.record_run(
                outcome="success",
                run_id="api_key=never-store-this",
                duration_ms=None,
            )
        )
        self.assertTrue(
            recorder.record_run(
                outcome="failure",
                run_id="ghp_" + "a" * 30,
            )
        )
        for record in recorder.records:
            self.assertNotIn("run_id", record)
        self.assertNotIn("duration_ms", recorder.records[0])
        self.assertNotIn("never-store-this", recorder.to_json())
        self.assertNotIn("ghp_", recorder.to_json())

    def test_storage_failure_does_not_raise_or_increment_counters(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            blocker = Path(tmpdir) / "not-a-directory"
            blocker.write_text("block", encoding="utf-8")
            recorder = ForecastMetricsRecorder(
                execution_kind="synthetic",
                storage_path=blocker / "metrics.jsonl",
            )

            self.assertFalse(recorder.record_run(outcome="success", run_id="lost-run"))
            self.assertEqual(recorder.snapshot()["total_forecast_runs"], 0)

    def test_concurrent_updates_are_counted_and_deduplicated(self) -> None:
        recorder = ForecastMetricsRecorder(execution_kind="synthetic")

        def write_run(index: int) -> bool:
            return recorder.record_run(
                outcome="success" if index % 2 == 0 else "failure",
                run_id=f"parallel-{index}",
                duration_ms=index,
            )

        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(write_run, range(100)))

        self.assertTrue(all(results))
        self.assertEqual(recorder.snapshot()["total_forecast_runs"], 100)
        self.assertEqual(recorder.snapshot()["successful_forecast_runs"], 50)
        self.assertEqual(recorder.snapshot()["failed_forecast_runs"], 50)
        self.assertEqual(len(recorder.records), 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
