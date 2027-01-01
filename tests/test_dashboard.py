"""Offline tests for dashboard data preparation and status labels."""

import base64
from datetime import date
import json
from pathlib import Path
from shutil import copyfile
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.agent.state import AIR_QUALITY_TARGETS, WEATHER_TARGETS  # noqa: E402
from agentweather.dashboard.data import (  # noqa: E402
    HISTORICAL_COLUMNS,
    HISTORICAL_FILENAME,
    filter_date_range,
    historical_data_path,
    load_historical_data,
    prepare_chart_data,
)
from agentweather.dashboard.status import (  # noqa: E402
    build_system_status,
    live_forecast_status,
    load_drift_report,
    load_forecast_metrics,
    summarize_execution_kinds,
)
from agentweather.monitoring_metrics import ForecastMetricsRecorder  # noqa: E402


def _fixture_frame() -> pd.DataFrame:
    timestamps = pd.date_range("2025-01-01", periods=4, freq="h", tz="UTC")
    values: dict[str, object] = {"time": timestamps}
    for index, column in enumerate(HISTORICAL_COLUMNS[1:]):
        values[column] = np.arange(4, dtype=float) + index
    return pd.DataFrame(values, columns=HISTORICAL_COLUMNS)


class TestDashboardData(unittest.TestCase):
    def test_historical_loader_validates_schema_and_utc_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "merged.csv"
            source = _fixture_frame()
            source.to_csv(path, index=False)
            loaded = load_historical_data(path)

        self.assertEqual(tuple(loaded.columns), HISTORICAL_COLUMNS)
        self.assertEqual(str(loaded["time"].dt.tz), "UTC")
        self.assertEqual(len(loaded), 4)
        self.assertEqual(loaded["time"].iloc[0], pd.Timestamp("2025-01-01T00:00:00Z"))

    def test_missing_dataset_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(FileNotFoundError, "not available"):
                load_historical_data(Path(tmpdir) / "missing.csv")

    def test_missing_schema_columns_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "incomplete.csv"
            pd.DataFrame({"time": ["2025-01-01T00:00:00Z"]}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "missing required columns"):
                load_historical_data(path)

    def test_date_filter_is_inclusive_and_does_not_mutate_source(self) -> None:
        frame = _fixture_frame()
        original = frame.copy(deep=True)
        filtered = filter_date_range(frame, date(2025, 1, 1), date(2025, 1, 1))

        self.assertEqual(len(filtered), 4)
        pd.testing.assert_frame_equal(frame, original)
        empty = filter_date_range(frame, date(2025, 1, 2), date(2025, 1, 3))
        self.assertTrue(empty.empty)

    def test_chart_preparation_omits_missing_and_non_finite_values(self) -> None:
        frame = pd.DataFrame(
            {
                "time": pd.date_range("2025-01-01", periods=4, freq="h", tz="UTC"),
                "temperature_2m": [1.0, np.nan, np.inf, 4.0],
            }
        )
        result = prepare_chart_data(frame, "temperature_2m")

        self.assertEqual(result["value"].tolist(), [1.0, 4.0])
        self.assertEqual(len(frame), 4)

    def test_historical_loading_does_not_call_external_apis(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "merged.csv"
            _fixture_frame().to_csv(path, index=False)
            with mock.patch("requests.get", side_effect=AssertionError("network call")) as get:
                load_historical_data(path)
        get.assert_not_called()

    def test_default_path_uses_inspected_merged_dataset_name(self) -> None:
        path = historical_data_path()
        self.assertEqual(path.name, "abbottabad_merged_base_2022-08-05_to_2025-12-31.csv")
        self.assertEqual(path.parent.name, "processed")
        self.assertEqual(path.parent.parent.name, "data")

    def test_historical_path_prefers_local_dataset_when_both_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            local_path = root / "data" / "processed" / HISTORICAL_FILENAME
            deployment_path = root / "deployment_data" / HISTORICAL_FILENAME
            local_path.parent.mkdir(parents=True)
            deployment_path.parent.mkdir(parents=True)
            local_path.write_text("local", encoding="utf-8")
            deployment_path.write_text("deployment", encoding="utf-8")

            self.assertEqual(historical_data_path(root), local_path)

    def test_historical_path_falls_back_to_deployment_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            deployment_path = (
                root
                / "deployment_data"
                / "abbottabad_merged_base_2022-08-05_to_2025-12-31.csv"
            )
            deployment_path.parent.mkdir(parents=True)
            _fixture_frame().to_csv(deployment_path, index=False)

            selected_path = historical_data_path(root)
            loaded = load_historical_data(selected_path)

        self.assertEqual(selected_path, deployment_path)
        self.assertEqual(len(loaded), 4)
        self.assertEqual(tuple(loaded.columns), HISTORICAL_COLUMNS)

    def test_missing_local_and_deployment_data_reports_deployment_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            selected_path = historical_data_path(root)
            self.assertEqual(selected_path.parent.name, "deployment_data")
            with self.assertRaisesRegex(FileNotFoundError, "not available"):
                load_historical_data(selected_path)


class TestDashboardStatus(unittest.TestCase):
    def test_live_forecasting_remains_unavailable_without_approved_models(self) -> None:
        registry = {
            "available": True,
            "approved_count": 0,
            "candidate_count": 22,
        }
        status = live_forecast_status(registry)

        self.assertIn("Not approved", status)
        self.assertIn("22 candidate", status)

    def test_system_status_does_not_claim_production_readiness(self) -> None:
        registry = {
            "available": True,
            "approved_count": 0,
            "candidate_count": 22,
        }
        status = build_system_status(
            data_available=True,
            registry=registry,
            workflow_configured=True,
        )

        self.assertEqual(status["historical_data"], "Available")
        self.assertEqual(status["deployment_readiness"], "Not production-operational")
        self.assertIn("Not approved", status["live_forecasting"])

    def test_metrics_keep_synthetic_and_production_counts_separate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            metrics_path = Path(tmpdir) / "forecast.jsonl"
            synthetic = ForecastMetricsRecorder(
                execution_kind="synthetic",
                storage_path=metrics_path,
            )
            production = ForecastMetricsRecorder(
                execution_kind="production",
                storage_path=metrics_path,
            )
            self.assertTrue(synthetic.record_run(outcome="success", run_id="synthetic-run"))
            self.assertTrue(production.record_run(outcome="failure", run_id="production-run"))
            snapshot = load_forecast_metrics(metrics_path)

        rows = summarize_execution_kinds(snapshot)
        self.assertEqual(rows[0]["run_kind"], "synthetic")
        self.assertEqual(rows[0]["successful_runs"], 1)
        self.assertEqual(rows[1]["run_kind"], "production")
        self.assertEqual(rows[1]["failed_runs"], 1)
        self.assertNotIn("run_id", rows[0])

    def test_drift_report_is_not_loaded_or_generated_without_explicit_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(FileNotFoundError, "unavailable"):
                load_drift_report(Path(tmpdir) / "missing.json")

    def test_only_non_production_phase7c_drift_report_schema_is_accepted(self) -> None:
        report = {
            "reference_metadata": {"baseline_kind": "synthetic"},
            "summary": {
                "feature_count": 1,
                "drifted_feature_count": 0,
                "drift_detected": False,
            },
            "features": [],
            "production_reference_baseline_available": False,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "drift.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            loaded = load_drift_report(path)
            report["production_reference_baseline_available"] = True
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-production"):
                load_drift_report(path)

        self.assertEqual(loaded["reference_metadata"]["baseline_kind"], "synthetic")

    def test_missing_metrics_path_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(FileNotFoundError, "unavailable"):
                load_forecast_metrics(Path(tmpdir) / "missing.jsonl")


class TestDashboardForecastingUI(unittest.TestCase):
    def test_forecasting_section_lists_targets_without_repeated_warnings(self) -> None:
        app_path = SRC_DIR / "agentweather" / "dashboard" / "app.py"
        app = AppTest.from_file(str(app_path))
        app.session_state["dashboard_section"] = "Forecasting"
        app.run(timeout=30)

        self.assertFalse(app.exception)
        markdown = "\n".join(element.value for element in app.markdown)
        for label in (
            "Temperature",
            "Precipitation",
            "Rain probability",
            "Relative humidity",
            "Wind speed",
            "Wind direction",
            "US AQI",
            "UV index",
        ):
            with self.subTest(target=label):
                self.assertIn(label, markdown)
        self.assertEqual(
            sum(
                element.value
                == "Live forecast generation is currently unavailable. "
                "Historical analytics remain available."
                for element in app.info
            ),
            1,
        )
        self.assertNotIn("Live forecast not approved", markdown)
        self.assertEqual(len(WEATHER_TARGETS) + len(AIR_QUALITY_TARGETS), 8)
        self.assertFalse(
            any("train" in button.label.lower() for button in app.button)
        )


class TestDashboardAppTest(unittest.TestCase):
    def test_weather_and_forecast_visualizations_restore_missing_data_layouts(self) -> None:
        app_path = SRC_DIR / "agentweather" / "dashboard" / "app.py"
        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch(
                "agentweather.dashboard.data.project_root",
                return_value=Path(tmpdir),
            ):
                weather_app = AppTest.from_file(str(app_path))
                weather_app.session_state["dashboard_section"] = "Weather analytics"
                weather_app.run(timeout=30)

                forecast_app = AppTest.from_file(str(app_path))
                forecast_app.session_state["dashboard_section"] = "Forecasting"
                forecast_app.run(timeout=30)

        self.assertFalse(weather_app.exception)
        self.assertFalse(forecast_app.exception)
        weather_markup = "\n".join(element.value for element in weather_app.markdown)
        for label in (
            "Temperature",
            "Precipitation",
            "Rain occurrence",
            "Relative humidity",
            "Sea-level pressure",
            "Cloud cover",
            "Wind speed",
            "Wind direction",
            "Wind gusts",
        ):
            self.assertIn(label, weather_markup)

        forecast_markup = "\n".join(element.value for element in forecast_app.markdown)
        self.assertIn("aw-target-grid", forecast_markup)
        for label in (
            "US AQI",
            "Temperature",
            "Precipitation",
            "Rain probability",
            "Relative humidity",
            "UV index",
            "Wind speed",
            "Wind direction",
        ):
            self.assertIn(label, forecast_markup)

    def test_overview_keeps_css_weather_fallback_when_photo_is_absent(self) -> None:
        app_path = SRC_DIR / "agentweather" / "dashboard" / "app.py"
        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch(
                "agentweather.dashboard.data.project_root",
                return_value=Path(tmpdir),
            ):
                app = AppTest.from_file(str(app_path))
                app.run(timeout=30)

        self.assertFalse(app.exception)
        markup = "\n".join(element.value for element in app.markdown)
        self.assertIn("--aw-background-photo: none;", markup)
        self.assertIn("aw-overview-rain-layer", markup)
        self.assertIn("linear-gradient(135deg", markup)

    def test_all_sections_render_with_local_photo_background(self) -> None:
        app_path = SRC_DIR / "agentweather" / "dashboard" / "app.py"
        image_path = app_path.parents[3] / "image-29-1-600x410.jpg"
        photo_data = (
            "data:image/jpeg;base64,"
            + base64.b64encode(image_path.read_bytes()).decode("ascii")
        )
        for section in (
            "Overview",
            "Weather analytics",
            "Air Quality",
            "Forecasting",
            "Monitoring",
            "System Status",
        ):
            with self.subTest(section=section):
                app = AppTest.from_file(str(app_path))
                app.session_state["dashboard_section"] = section
                app.run(timeout=30)
                self.assertFalse(app.exception)
                markup = "\n".join(element.value for element in app.markdown)
                self.assertIn(photo_data, markup)
                if section == "Overview":
                    normalized_markup = " ".join(markup.split())
                    self.assertIn("Weather data by", normalized_markup)
                    self.assertIn("Open-Meteo.com", normalized_markup)
                    self.assertIn("CC BY 4.0", normalized_markup)
                    self.assertIn(
                        "https://open-meteo.com/en/docs/air-quality-api",
                        normalized_markup,
                    )
                    self.assertIn("CAMS Global atmospheric model estimates", normalized_markup)
                    self.assertIn("Contains modified", normalized_markup)
                    self.assertIn(
                        "Copernicus Atmosphere Monitoring Service",
                        normalized_markup,
                    )
                    self.assertIn("Neither the European Commission nor ECMWF", normalized_markup)

    def test_deployment_dataset_runs_without_local_photo(self) -> None:
        app_path = SRC_DIR / "agentweather" / "dashboard" / "app.py"
        source = app_path.parents[3] / "deployment_data" / HISTORICAL_FILENAME
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            deployment_dir = root / "deployment_data"
            deployment_dir.mkdir()
            copyfile(source, deployment_dir / HISTORICAL_FILENAME)

            with mock.patch(
                "agentweather.dashboard.data.project_root",
                return_value=root,
            ):
                app = AppTest.from_file(str(app_path))
                app.run(timeout=30)

        self.assertFalse(app.exception)
        markup = "\n".join(element.value for element in app.markdown)
        self.assertIn("--aw-background-photo: none;", markup)
        self.assertNotIn("data:image/jpeg;base64", markup)
        self.assertIn("29,880", markup)

    def test_missing_hosted_dataset_shows_unavailable_without_crashing(self) -> None:
        app_path = SRC_DIR / "agentweather" / "dashboard" / "app.py"
        for section in (
            "Overview",
            "Weather analytics",
            "Air Quality",
            "Forecasting",
            "Monitoring",
            "System Status",
        ):
            with tempfile.TemporaryDirectory() as tmpdir:
                with mock.patch(
                    "agentweather.dashboard.data.project_root",
                    return_value=Path(tmpdir),
                ):
                    app = AppTest.from_file(str(app_path))
                    app.session_state["dashboard_section"] = section
                    app.run(timeout=30)

            self.assertFalse(app.exception)
            markup = "\n".join(element.value for element in app.markdown)
            self.assertIn("--aw-background-photo: none;", markup)
            self.assertNotIn(tmpdir, markup)
            self.assertNotIn("Check its local path", markup)
            self.assertNotIn("Traceback", markup)
            if section in ("Overview", "System Status"):
                self.assertIn("Unavailable", markup)
            elif section in ("Weather analytics", "Air Quality"):
                self.assertIn(
                    "Historical data is currently unavailable.",
                    markup,
                )
                self.assertIn(
                    "These visualizations will appear when the authorized archive is available.",
                    markup,
                )
            elif section == "Forecasting":
                self.assertIn("Eight forecast targets", markup)
                self.assertIn("Data unavailable", markup)
            elif section == "Monitoring":
                self.assertIn("No metrics file supplied", markup)
                self.assertIn("No drift report supplied", markup)

    def test_air_quality_charts_use_distinct_colors_and_dark_tooltips(self) -> None:
        app_path = SRC_DIR / "agentweather" / "dashboard" / "app.py"
        app = AppTest.from_file(str(app_path))
        app.session_state["dashboard_section"] = "Air Quality"
        app.run(timeout=30)

        self.assertFalse(app.exception)
        charts = app.get("vega_lite_chart")
        self.assertEqual(len(charts), 4)
        specs = [json.loads(chart.proto.spec) for chart in charts]
        line_colors = {
            spec["mark"]["color"]
            for spec in specs
            if spec["mark"]["type"] == "line"
        }
        self.assertEqual(line_colors, {"#FB7185", "#FBBF24", "#A78BFA"})

        aqi_spec = next(
            spec for spec in specs if spec["mark"]["type"] == "point"
        )
        aqi_colors = aqi_spec["encoding"]["color"]["scale"]["range"]
        self.assertEqual(len(set(aqi_colors)), 6)
        for spec in specs:
            self.assertEqual(spec["config"]["axis"]["labelColor"], "#B8BDB0")
            self.assertEqual(spec["config"]["tooltip"]["fill"], "#2F3329")
            self.assertEqual(spec["config"]["tooltip"]["titleColor"], "#F4F1E8")


if __name__ == "__main__":
    unittest.main(verbosity=2)
