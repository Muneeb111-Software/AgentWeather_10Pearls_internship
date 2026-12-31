"""Unit tests for safe structured JSON logging."""

from contextlib import redirect_stderr
from datetime import datetime, timezone
import io
import json
import logging
from pathlib import Path
import sys
import tempfile
import unittest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.structured_logging import (  # noqa: E402
    JsonEventFormatter,
    configure_structured_logger,
    log_event,
)


class TestStructuredLogging(unittest.TestCase):
    def test_json_serialization_and_utc_timestamp(self) -> None:
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="message content is intentionally omitted",
            args=(),
            exc_info=None,
        )
        record.created = datetime(2025, 1, 2, 3, 4, 5, tzinfo=timezone.utc).timestamp()
        record.event_name = "forecast.completed"
        record.component = "runtime_forecaster"
        record.run_id = "run-123"
        record.outcome = "success"
        record.duration_ms = 12.5

        serialized = JsonEventFormatter().format(record)
        payload = json.loads(serialized)

        self.assertEqual(payload["timestamp_utc"], "2025-01-02T03:04:05.000Z")
        self.assertEqual(payload["level"], "INFO")
        self.assertEqual(payload["event"], "forecast.completed")
        self.assertEqual(payload["component"], "runtime_forecaster")
        self.assertEqual(payload["run_id"], "run-123")
        self.assertEqual(payload["outcome"], "success")
        self.assertEqual(payload["duration_ms"], 12.5)
        self.assertNotIn("message content", serialized)

    def test_optional_fields_are_omitted(self) -> None:
        record = logging.LogRecord(
            "test", logging.INFO, __file__, 1, "ignored", (), None
        )
        record.event_name = "input.validated"
        record.component = "input_contract"

        payload = json.loads(JsonEventFormatter().format(record))

        self.assertEqual(payload["event"], "input.validated")
        self.assertEqual(payload["component"], "input_contract")
        self.assertNotIn("run_id", payload)
        self.assertNotIn("outcome", payload)
        self.assertNotIn("duration_ms", payload)

    def test_missing_run_id_is_supported(self) -> None:
        output = io.StringIO()
        logger = configure_structured_logger(
            logger_name="agentweather.test.missing_run_id",
            console=False,
        )
        logger.handlers[0].close()
        logger.removeHandler(logger.handlers[0])
        handler = logging.StreamHandler(output)
        handler.setFormatter(JsonEventFormatter())
        logger.addHandler(handler)
        try:
            self.assertTrue(
                log_event(
                    logger,
                    event="input.validated",
                    component="input_contract",
                )
            )
            self.assertNotIn("run_id", json.loads(output.getvalue()))
        finally:
            logger.removeHandler(handler)
            handler.close()

    def test_multiple_records_are_independent_json_lines(self) -> None:
        output = io.StringIO()
        logger = logging.getLogger("agentweather.test.multiple_records")
        logger.handlers.clear()
        logger.setLevel(logging.INFO)
        logger.propagate = False
        handler = logging.StreamHandler(output)
        handler.setFormatter(JsonEventFormatter())
        logger.addHandler(handler)
        try:
            self.assertTrue(
                log_event(
                    logger,
                    event="forecast.started",
                    component="runtime_forecaster",
                    run_id="run-1",
                )
            )
            self.assertTrue(
                log_event(
                    logger,
                    event="forecast.completed",
                    component="runtime_forecaster",
                    run_id="run-1",
                    outcome="success",
                )
            )
            records = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual(len(records), 2)
            self.assertEqual(
                [record["event"] for record in records],
                ["forecast.started", "forecast.completed"],
            )
        finally:
            logger.removeHandler(handler)
            handler.close()

    def test_repeated_configuration_does_not_duplicate_handlers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "agentweather.log"
            logger_name = "agentweather.test.repeated_configuration"
            with redirect_stderr(io.StringIO()):
                logger = configure_structured_logger(
                    logger_name=logger_name,
                    log_file=log_path,
                )
                logger = configure_structured_logger(
                    logger_name=logger_name,
                    log_file=log_path,
                )
                try:
                    self.assertEqual(len(logger.handlers), 2)
                    self.assertTrue(
                        log_event(
                            logger,
                            event="configuration.checked",
                            component="structured_logging",
                        )
                    )
                    lines = log_path.read_text(encoding="utf-8").splitlines()
                    self.assertEqual(len(lines), 1)
                    self.assertEqual(
                        json.loads(lines[0])["event"],
                        "configuration.checked",
                    )
                finally:
                    configure_structured_logger(
                        logger_name=logger_name,
                        console=False,
                    )

    def test_file_configuration_failure_falls_back_without_raising(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            not_a_directory = Path(tmpdir) / "file"
            not_a_directory.write_text("occupied", encoding="utf-8")
            output = io.StringIO()

            with redirect_stderr(output):
                logger = configure_structured_logger(
                    logger_name="agentweather.test.file_failure",
                    log_file=not_a_directory / "agentweather.log",
                    console=True,
                )

            records = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual(len(logger.handlers), 1)
            self.assertEqual(records[0]["event"], "logging.file_handler_unavailable")
            self.assertEqual(records[0]["outcome"], "degraded")

    def test_emission_failure_does_not_propagate(self) -> None:
        class BrokenLogger:
            def log(self, *_args, **_kwargs) -> None:
                raise OSError("controlled logger failure")

        self.assertFalse(
            log_event(
                BrokenLogger(),  # type: ignore[arg-type]
                event="forecast.failed",
                component="runtime_forecaster",
                outcome="error",
            )
        )

    def test_sensitive_values_are_rejected(self) -> None:
        output = io.StringIO()
        logger = logging.getLogger("agentweather.test.sensitive")
        logger.handlers.clear()
        logger.setLevel(logging.INFO)
        logger.propagate = False
        handler = logging.StreamHandler(output)
        handler.setFormatter(JsonEventFormatter())
        logger.addHandler(handler)
        try:
            self.assertFalse(
                log_event(
                    logger,
                    event="forecast.failed",
                    component="runtime_forecaster",
                    outcome="password=example-secret",
                )
            )
            self.assertEqual(output.getvalue(), "")
        finally:
            logger.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
