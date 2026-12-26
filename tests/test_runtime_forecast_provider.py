"""Offline integration tests for the shared LangGraph runtime forecast providers."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.agent.runtime_forecast_provider import (  # noqa: E402
    RuntimeForecastProviderError,
    RuntimeForecastProviderPair,
)
from agentweather.agent.state import (  # noqa: E402
    AIR_QUALITY_TARGETS,
    WEATHER_TARGETS,
    build_initial_state,
)
from agentweather.features.forecast_adapter import build_forecast_feature_batch  # noqa: E402
from agentweather.models.runtime_forecaster import RuntimeForecaster  # noqa: E402
from agentweather.registry import RuntimeModelResolver  # noqa: E402
from tests.test_forecast_input import _build  # noqa: E402
from tests.test_runtime_forecaster import _make_backend  # noqa: E402


def _state(run_id: str = "provider-run", batch=None) -> dict:
    batch = batch or _build()
    return build_initial_state(
        batch.origin_time_utc.to_pydatetime(),
        run_id=run_id,
    )


def _build_pair(root: Path, input_batch_provider) -> tuple[RuntimeForecastProviderPair, RuntimeForecaster]:
    backend = _make_backend(root)
    forecaster = RuntimeForecaster(RuntimeModelResolver(backend))
    return RuntimeForecastProviderPair(input_batch_provider, forecaster), forecaster


class TestRuntimeForecastProvider(unittest.TestCase):
    """Verify request-scoped sharing, branch contracts, and failure propagation."""

    def test_concurrent_branches_share_one_inference_and_partition_all_targets(self) -> None:
        batch = _build()
        input_calls = []

        def provide_input(_state: dict):
            input_calls.append(1)
            return batch

        with tempfile.TemporaryDirectory() as tmpdir:
            pair, forecaster = _build_pair(Path(tmpdir), provide_input)
            original_forecast = forecaster.forecast
            with mock.patch.object(
                forecaster,
                "forecast",
                wraps=original_forecast,
            ) as forecast_spy:
                start = threading.Barrier(2, timeout=5)

                def invoke(provider):
                    start.wait()
                    return provider(_state())

                with ThreadPoolExecutor(max_workers=2) as executor:
                    weather_future = executor.submit(invoke, pair.weather_provider)
                    aq_future = executor.submit(invoke, pair.air_quality_provider)
                    weather = weather_future.result(timeout=30)
                    air_quality = aq_future.result(timeout=30)

        self.assertEqual(forecast_spy.call_count, 1)
        self.assertEqual(len(input_calls), 1)
        self.assertEqual(tuple(weather["forecasts"]), WEATHER_TARGETS)
        self.assertEqual(tuple(air_quality["forecasts"]), AIR_QUALITY_TARGETS)
        self.assertTrue(
            all(len(values) == 24 for values in weather["forecasts"].values())
        )
        self.assertTrue(
            all(len(values) == 24 for values in air_quality["forecasts"].values())
        )
        self.assertEqual(set(weather["model_metadata"]), set(WEATHER_TARGETS))
        self.assertEqual(set(air_quality["model_metadata"]), set(AIR_QUALITY_TARGETS))
        self.assertTrue(
            all(weather["model_metadata"][target]["status"] == "approved" for target in WEATHER_TARGETS)
        )
        self.assertTrue(
            all(
                air_quality["model_metadata"][target]["status"] == "approved"
                for target in AIR_QUALITY_TARGETS
            )
        )
        self.assertEqual(
            weather["input_provenance"],
            air_quality["input_provenance"],
        )
        self.assertEqual(weather["input_provenance"], batch.provenance)
        self.assertTrue(_state(batch=batch)["origin_time_utc"].endswith("Z"))
        self.assertTrue(
            all(timestamp.endswith("Z") for timestamp in _state(batch=batch)["target_timestamps_utc"])
        )
        json.dumps(weather)
        json.dumps(air_quality)

    def test_origin_and_horizon_mismatches_fail_before_input_or_inference(self) -> None:
        batch = _build()
        input_calls = []

        def provide_input(_state: dict):
            input_calls.append(1)
            return batch

        with tempfile.TemporaryDirectory() as tmpdir:
            pair, forecaster = _build_pair(Path(tmpdir), provide_input)
            with mock.patch.object(forecaster, "forecast") as forecast_spy:
                wrong_origin = build_initial_state(
                    (batch.origin_time_utc + pd.Timedelta(hours=1)).to_pydatetime(),
                    run_id="wrong-origin",
                )
                with self.assertRaisesRegex(RuntimeForecastProviderError, "origin"):
                    pair.weather_provider(wrong_origin)

                wrong_horizon = _state("wrong-horizon", batch)
                wrong_horizon["target_timestamps_utc"][7] = "2025-04-10T20:00:00Z"
                with self.assertRaisesRegex(RuntimeForecastProviderError, "target timestamps"):
                    pair.air_quality_provider(wrong_horizon)

        self.assertEqual(input_calls, [1])
        forecast_spy.assert_not_called()

    def test_two_concurrent_graph_runs_keep_batches_and_results_isolated(self) -> None:
        first_batch = _build()
        second_batch = replace(
            first_batch,
            provenance={**first_batch.provenance, "run_marker": "second"},
        )
        input_by_run = {"run-first": first_batch, "run-second": second_batch}
        input_counts: dict[str, int] = {}
        input_lock = threading.Lock()

        def provide_input(state: dict):
            with input_lock:
                run_id = state["run_id"]
                input_counts[run_id] = input_counts.get(run_id, 0) + 1
            return input_by_run[run_id]

        with tempfile.TemporaryDirectory() as tmpdir:
            pair, forecaster = _build_pair(Path(tmpdir), provide_input)
            original_forecast = forecaster.forecast
            with mock.patch.object(
                forecaster,
                "forecast",
                wraps=original_forecast,
            ) as forecast_spy:
                start = threading.Barrier(4, timeout=5)

                def invoke(provider, state):
                    start.wait()
                    return provider(state)

                states = {
                    run_id: _state(run_id, batch)
                    for run_id, batch in input_by_run.items()
                }
                with ThreadPoolExecutor(max_workers=4) as executor:
                    futures = {
                        (run_id, branch): executor.submit(
                            invoke,
                            provider,
                            states[run_id],
                        )
                        for run_id in states
                        for branch, provider in (
                            ("weather", pair.weather_provider),
                            ("air_quality", pair.air_quality_provider),
                        )
                    }
                    results = {key: future.result(timeout=30) for key, future in futures.items()}

        self.assertEqual(forecast_spy.call_count, 2)
        self.assertEqual(input_counts, {"run-first": 1, "run-second": 1})
        self.assertEqual(
            results[("run-first", "weather")]["input_provenance"],
            first_batch.provenance,
        )
        self.assertEqual(
            results[("run-second", "air_quality")]["input_provenance"],
            second_batch.provenance,
        )

    def test_runtime_failure_is_shared_with_both_branches_and_keeps_provenance(self) -> None:
        batch = _build()
        input_calls = []

        def provide_input(_state: dict):
            input_calls.append(1)
            return batch

        with tempfile.TemporaryDirectory() as tmpdir:
            pair, forecaster = _build_pair(Path(tmpdir), provide_input)
            with mock.patch.object(
                forecaster,
                "forecast",
                side_effect=RuntimeError("controlled inference failure"),
            ) as forecast_spy:
                start = threading.Barrier(2, timeout=5)

                def invoke(provider):
                    start.wait()
                    try:
                        provider(_state())
                    except RuntimeForecastProviderError as exc:
                        return exc
                    self.fail("Expected a shared runtime failure.")

                with ThreadPoolExecutor(max_workers=2) as executor:
                    weather_future = executor.submit(invoke, pair.weather_provider)
                    aq_future = executor.submit(invoke, pair.air_quality_provider)
                    weather_error = weather_future.result(timeout=30)
                    aq_error = aq_future.result(timeout=30)

        self.assertIs(weather_error, aq_error)
        self.assertIn("controlled inference failure", str(weather_error))
        self.assertEqual(weather_error.input_provenance, batch.provenance)
        self.assertEqual(len(input_calls), 1)
        forecast_spy.assert_called_once()

    def test_runtime_origin_and_horizon_mismatches_are_rejected(self) -> None:
        batch = _build()

        with tempfile.TemporaryDirectory() as tmpdir:
            pair, forecaster = _build_pair(Path(tmpdir), lambda _state: batch)
            features = build_forecast_feature_batch(batch)
            valid_result = forecaster.forecast(features)
            wrong_origin = replace(
                valid_result,
                origin_time_utc=valid_result.origin_time_utc + pd.Timedelta(hours=1),
            )
            wrong_target_times = list(valid_result.target_timestamps_utc)
            wrong_target_times[11] += pd.Timedelta(hours=1)
            wrong_horizons = replace(
                valid_result,
                target_timestamps_utc=tuple(wrong_target_times),
            )
            with mock.patch.object(
                forecaster,
                "forecast",
                side_effect=[wrong_origin, wrong_horizons],
            ):
                for run_id, message in (
                    ("runtime-origin-mismatch", "Runtime forecast origin"),
                    ("runtime-horizon-mismatch", "Runtime forecast horizons"),
                ):
                    state = _state(run_id, batch)
                    with self.assertRaisesRegex(RuntimeForecastProviderError, message):
                        pair.weather_provider(state)
                    with self.assertRaisesRegex(RuntimeForecastProviderError, message):
                        pair.air_quality_provider(state)

    def test_runtime_provenance_conflict_is_rejected(self) -> None:
        batch = _build()

        with tempfile.TemporaryDirectory() as tmpdir:
            pair, forecaster = _build_pair(Path(tmpdir), lambda _state: batch)
            features = build_forecast_feature_batch(batch)
            valid_result = forecaster.forecast(features)
            conflicting_result = replace(
                valid_result,
                input_provenance={**valid_result.input_provenance, "conflict": True},
            )
            with mock.patch.object(forecaster, "forecast", return_value=conflicting_result):
                with self.assertRaisesRegex(
                    RuntimeForecastProviderError,
                    "Conflicting input provenance",
                ):
                    pair.weather_provider(_state())


if __name__ == "__main__":
    unittest.main()
