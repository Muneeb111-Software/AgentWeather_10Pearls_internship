"""Synthetic integration tests for the offline forecast feature adapter."""

from copy import deepcopy
from dataclasses import replace
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.features.build_features import (  # noqa: E402
    FEATURE_COLUMNS,
    FINAL_FEATURE_COLUMNS,
    build_full_feature_timeline,
)
from agentweather.features.forecast_adapter import (  # noqa: E402
    ForecastFeatureAdapterError,
    build_forecast_feature_batch,
)
from agentweather.models.config import HORIZON_FEATURE_COLUMNS  # noqa: E402
from agentweather.models.horizon_dataset import build_long_horizon_features  # noqa: E402
from tests.test_forecast_input import _build  # noqa: E402


class TestForecastFeatureAdapter(unittest.TestCase):
    """Verify the validated 169-hour batch becomes one finite ordered 24x94 matrix."""

    def test_full_input_pipeline_produces_ordered_horizons_and_preserves_provenance(self) -> None:
        input_batch = _build()
        original_provenance = deepcopy(input_batch.provenance)

        output = build_forecast_feature_batch(input_batch)

        self.assertEqual(output.features.shape, (24, 94))
        self.assertEqual(list(output.features.columns), HORIZON_FEATURE_COLUMNS)
        self.assertEqual(list(output.features.columns[:91]), FEATURE_COLUMNS)
        self.assertEqual(list(output.features.columns[-3:]), [
            "horizon",
            "target_hour_sin_pkt",
            "target_hour_cos_pkt",
        ])
        self.assertEqual(
            list(output.horizon_metadata.columns),
            ["origin_time", "horizon", "target_time"],
        )
        self.assertEqual(output.origin_time_utc, input_batch.origin_time_utc)
        self.assertEqual(output.horizon_metadata["horizon"].tolist(), list(range(1, 25)))
        self.assertEqual(
            output.horizon_metadata["origin_time"].tolist(),
            [input_batch.origin_time_utc] * 24,
        )
        self.assertEqual(
            output.horizon_metadata["target_time"].tolist(),
            [
                input_batch.origin_time_utc + pd.Timedelta(hours=horizon)
                for horizon in range(1, 25)
            ],
        )
        self.assertTrue((output.horizon_metadata["target_time"] > output.origin_time_utc).all())
        self.assertTrue(np.isfinite(output.features.to_numpy(dtype=float)).all())
        self.assertEqual(output.input_provenance, original_provenance)
        output.input_provenance["sources"]["weather"]["source_id"] = "changed-copy"
        self.assertEqual(input_batch.provenance, original_provenance)

    def test_feature_functions_are_used_with_the_complete_window_and_single_origin(self) -> None:
        input_batch = _build()
        with (
            patch(
                "agentweather.features.forecast_adapter.build_full_feature_timeline",
                wraps=build_full_feature_timeline,
            ) as feature_builder,
            patch(
                "agentweather.features.forecast_adapter.build_long_horizon_features",
                wraps=build_long_horizon_features,
            ) as horizon_builder,
        ):
            output = build_forecast_feature_batch(input_batch)

        feature_builder.assert_called_once()
        self.assertEqual(feature_builder.call_args.kwargs["expected_records"], 169)
        horizon_builder.assert_called_once()
        passed_origins = horizon_builder.call_args.args[0]
        self.assertEqual(len(passed_origins), 1)
        self.assertEqual(passed_origins["origin_time"].iloc[0], input_batch.origin_time_utc)
        self.assertFalse(passed_origins.isna().any().any())
        self.assertEqual(output.features.shape, (24, 94))

    def test_batch_with_future_timestamp_is_rejected(self) -> None:
        input_batch = _build()
        altered = input_batch.data.copy()
        altered.loc[altered.index[-1], "time"] += pd.Timedelta(hours=1)

        with self.assertRaisesRegex(ForecastFeatureAdapterError, "exact 169-hour UTC window"):
            build_forecast_feature_batch(replace(input_batch, data=altered))

    def test_final_origin_nan_is_rejected_before_horizon_expansion(self) -> None:
        input_batch = _build()
        timeline = build_full_feature_timeline(input_batch.data, expected_records=169)
        timeline.loc[timeline.index[-1], FEATURE_COLUMNS[0]] = np.nan

        with (
            patch(
                "agentweather.features.forecast_adapter.build_full_feature_timeline",
                return_value=timeline,
            ),
            patch(
                "agentweather.features.forecast_adapter.build_long_horizon_features"
            ) as horizon_builder,
        ):
            with self.assertRaisesRegex(ForecastFeatureAdapterError, "warm-up NaNs"):
                build_forecast_feature_batch(input_batch)

        horizon_builder.assert_not_called()

    def test_invalid_batch_type_is_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "ForecastInputBatch"):
            build_forecast_feature_batch(pd.DataFrame())  # type: ignore[arg-type]

    def test_phase3_feature_schema_is_preserved(self) -> None:
        input_batch = _build()
        timeline = build_full_feature_timeline(input_batch.data, expected_records=169)

        self.assertEqual(list(timeline.columns), FINAL_FEATURE_COLUMNS)
        self.assertEqual(len(FEATURE_COLUMNS), 91)
        self.assertTrue(timeline.iloc[:-1][FEATURE_COLUMNS].isna().any().any())
        self.assertFalse(timeline.iloc[[-1]][FEATURE_COLUMNS].isna().any().any())


if __name__ == "__main__":
    unittest.main(verbosity=2)
