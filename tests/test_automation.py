"""Offline tests for the AgentWeather automation foundation."""

from contextlib import redirect_stderr
from datetime import datetime, timedelta, timezone
import io
import json
import logging
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.automation import (  # noqa: E402
    AutomationConfig,
    _RunLock,
    _utc_timestamp,
    execute_automation,
)


class TestAutomation(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self._temporary_directory.name)
        (self.root / "tests").mkdir()

    def tearDown(self) -> None:
        logger = logging.getLogger("agentweather.automation")
        for handler in tuple(logger.handlers):
            logger.removeHandler(handler)
            handler.close()
        self._temporary_directory.cleanup()

    def _config(
        self,
        *,
        dry_run: bool = False,
        log_file: Path | None = None,
    ) -> AutomationConfig:
        return AutomationConfig(
            project_root=self.root,
            python_executable=Path(sys.executable),
            lock_file=self.root / "automation.lock",
            log_file=log_file,
            dry_run=dry_run,
        )

    def test_configuration_rejects_missing_project_tests_and_invalid_python(self) -> None:
        with self.assertRaisesRegex(ValueError, "tests directory"):
            AutomationConfig(
                project_root=self.root / "missing",
                python_executable=Path(sys.executable),
            )
        with self.assertRaisesRegex(ValueError, "existing file"):
            AutomationConfig(
                project_root=self.root,
                python_executable=self.root / "missing-python",
            )
        with self.assertRaises(TypeError):
            AutomationConfig(
                project_root=self.root,
                python_executable=Path(sys.executable),
                dry_run=1,  # type: ignore[arg-type]
            )

    def test_dry_run_reports_commands_without_running_checks(self) -> None:
        config = self._config(dry_run=True)
        with mock.patch("agentweather.automation.subprocess.run") as run, redirect_stderr(
            io.StringIO()
        ):
            summary = execute_automation(config)

        run.assert_not_called()
        self.assertEqual(summary["status"], "dry_run")
        self.assertEqual(summary["exit_code"], 0)
        self.assertEqual(
            [step["name"] for step in summary["steps"]],
            ["dependency_check", "unit_tests"],
        )
        self.assertTrue(all(step["status"] == "planned" for step in summary["steps"]))
        self.assertTrue(summary["outcome_logged"])

    def test_successful_offline_run_logs_outcome_and_utc_summary(self) -> None:
        log_file = self.root / "automation.jsonl"
        config = self._config(log_file=log_file)
        completed = subprocess_results(0, 0)
        with mock.patch(
            "agentweather.automation.subprocess.run",
            side_effect=completed,
        ) as run, redirect_stderr(io.StringIO()):
            summary = execute_automation(config)

        self.assertEqual(run.call_count, 2)
        self.assertEqual(summary["status"], "success")
        self.assertTrue(summary["outcome_logged"])
        self.assertEqual([step["status"] for step in summary["steps"]], ["passed", "passed"])
        for field_name in ("started_at_utc", "finished_at_utc"):
            self.assertTrue(summary[field_name].endswith("Z"))
            self.assertIsNotNone(datetime.fromisoformat(summary[field_name].replace("Z", "+00:00")).tzinfo)

        log_records = [
            json.loads(line)
            for line in log_file.read_text(encoding="utf-8").splitlines()
        ]
        self.assertIn("automation.run_started", {record["event"] for record in log_records})
        self.assertIn("automation.run_completed", {record["event"] for record in log_records})
        self.assertTrue(all(record["timestamp_utc"].endswith("Z") for record in log_records))
        completed_event = next(
            record for record in log_records if record["event"] == "automation.run_completed"
        )
        self.assertEqual(completed_event["outcome"], "success")

    def test_nonzero_check_is_logged_as_failure(self) -> None:
        log_file = self.root / "automation.jsonl"
        config = self._config(log_file=log_file)
        with mock.patch(
            "agentweather.automation.subprocess.run",
            side_effect=subprocess_results(1, 0),
        ) as run, redirect_stderr(io.StringIO()):
            summary = execute_automation(config)

        self.assertEqual(run.call_count, 2)
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["exit_code"], 1)
        self.assertEqual(summary["steps"][0]["return_code"], 1)
        records = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
        completed_event = next(
            record for record in records if record["event"] == "automation.run_completed"
        )
        self.assertEqual(completed_event["outcome"], "failed")

    def test_execution_error_is_reported_without_hiding_failure(self) -> None:
        config = self._config()
        with mock.patch(
            "agentweather.automation.subprocess.run",
            side_effect=FileNotFoundError("test executable unavailable"),
        ), redirect_stderr(io.StringIO()):
            summary = execute_automation(config)

        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["exit_code"], 1)
        self.assertIn("FileNotFoundError", summary["steps"][0]["error"])
        self.assertTrue(all(step["status"] == "failed" for step in summary["steps"]))

    def test_duplicate_run_is_skipped_while_lock_is_held(self) -> None:
        config = self._config()
        with _RunLock(config.lock_file), mock.patch(
            "agentweather.automation.subprocess.run"
        ) as run, redirect_stderr(io.StringIO()):
            summary = execute_automation(config)

        run.assert_not_called()
        self.assertEqual(summary["status"], "already_running")
        self.assertEqual(summary["exit_code"], 2)

    def test_timestamp_conversion_normalizes_to_utc_and_rejects_naive_values(self) -> None:
        local_time = datetime(2025, 1, 1, 0, 0, tzinfo=timezone(timedelta(hours=5)))
        self.assertEqual(_utc_timestamp(local_time), "2024-12-31T19:00:00.000Z")
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            _utc_timestamp(datetime(2025, 1, 1))


def subprocess_results(*return_codes: int) -> list[subprocess.CompletedProcess[bytes]]:
    return [
        subprocess.CompletedProcess(args=[], returncode=return_code)
        for return_code in return_codes
    ]


if __name__ == "__main__":
    unittest.main(verbosity=2)
