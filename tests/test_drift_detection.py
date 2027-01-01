"""Synthetic, offline tests for deterministic PSI drift detection."""

import json
from pathlib import Path
import sys
import unittest

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.drift_detection import (  # noqa: E402
    DriftDetector,
    PRODUCTION_REFERENCE_BASELINE_AVAILABLE,
    ReferenceMetadata,
)


def _metadata() -> ReferenceMetadata:
    return ReferenceMetadata(
        description="Synthetic test reference",
        baseline_kind="synthetic",
        time_window="synthetic fixture only",
        source_description="Generated in-memory test values",
    )


class TestDriftDetector(unittest.TestCase):
    def test_identical_distributions_have_zero_psi_and_no_drift(self) -> None:
        reference = pd.DataFrame({"temperature": list(range(100))})
        comparison = reference.copy(deep=True)
        result = DriftDetector(reference_metadata=_metadata()).detect(
            reference,
            comparison,
        )

        self.assertAlmostEqual(result.features[0].psi, 0.0, places=12)
        self.assertFalse(result.features[0].drift_detected)
        self.assertFalse(result.summary.drift_detected)
        self.assertEqual(result.summary.reference_sample_count, 100)
        self.assertEqual(result.summary.comparison_sample_count, 100)

    def test_identical_distributions_with_different_sample_counts_have_zero_psi(self) -> None:
        reference = pd.DataFrame({"feature": [0.0] * 50 + [1.0] * 50})
        comparison = pd.DataFrame({"feature": [0.0] * 100 + [1.0] * 100})
        result = DriftDetector(reference_metadata=_metadata()).detect(
            reference,
            comparison,
        )

        self.assertAlmostEqual(result.features[0].psi, 0.0, places=12)
        self.assertFalse(result.features[0].drift_detected)

    def test_shifted_distribution_is_flagged_and_summary_is_structured(self) -> None:
        reference = pd.DataFrame({"temperature": list(range(100))})
        comparison = pd.DataFrame({"temperature": list(range(100, 200))})
        result = DriftDetector(reference_metadata=_metadata()).detect(
            reference,
            comparison,
        )

        feature = result.features[0]
        self.assertGreater(feature.psi, feature.threshold)
        self.assertTrue(feature.drift_detected)
        self.assertTrue(result.summary.drift_detected)
        self.assertEqual(result.summary.drifted_feature_count, 1)
        self.assertEqual(result.summary.feature_count, 1)

    def test_constant_features_are_stable_or_flagged_when_values_change(self) -> None:
        detector = DriftDetector(reference_metadata=_metadata())
        reference = pd.DataFrame({"constant": [4.0] * 20})
        identical = detector.detect(reference, pd.DataFrame({"constant": [4.0] * 8}))
        shifted = detector.detect(reference, pd.DataFrame({"constant": [5.0] * 8}))

        self.assertAlmostEqual(identical.features[0].psi, 0.0, places=12)
        self.assertFalse(identical.summary.drift_detected)
        self.assertTrue(shifted.summary.drift_detected)
        self.assertTrue(pd.notna(shifted.features[0].psi))

    def test_zero_frequency_bins_are_smoothed_to_finite_psi(self) -> None:
        reference = pd.DataFrame({"feature": list(range(20))})
        comparison = pd.DataFrame({"feature": [1000.0] * 20})
        result = DriftDetector(reference_metadata=_metadata()).detect(
            reference,
            comparison,
        )

        self.assertTrue(pd.notna(result.features[0].psi))
        self.assertGreater(result.features[0].psi, 0.0)
        self.assertTrue(result.summary.drift_detected)

    def test_missing_additional_and_reordered_features_are_rejected(self) -> None:
        detector = DriftDetector(reference_metadata=_metadata())
        reference = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})

        with self.assertRaisesRegex(ValueError, "feature names and order"):
            detector.detect(reference, pd.DataFrame({"a": [1.0, 2.0]}))
        with self.assertRaisesRegex(ValueError, "feature names and order"):
            detector.detect(
                reference,
                pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0], "c": [5.0, 6.0]}),
            )
        with self.assertRaisesRegex(ValueError, "feature names and order"):
            detector.detect(
                reference,
                pd.DataFrame({"b": [3.0, 4.0], "a": [1.0, 2.0]}),
            )

    def test_empty_datasets_and_duplicate_columns_are_rejected(self) -> None:
        detector = DriftDetector(reference_metadata=_metadata())
        with self.assertRaisesRegex(ValueError, "contain rows and feature columns"):
            detector.detect(pd.DataFrame({"a": []}), pd.DataFrame({"a": [1.0]}))
        with self.assertRaisesRegex(ValueError, "contain rows and feature columns"):
            detector.detect(pd.DataFrame(index=[0]), pd.DataFrame(index=[0]))

        duplicate_columns = pd.DataFrame([[1.0, 2.0]], columns=["a", "a"])
        with self.assertRaisesRegex(ValueError, "duplicate feature names"):
            detector.detect(duplicate_columns, duplicate_columns)

    def test_nan_infinity_boolean_and_complex_values_are_rejected(self) -> None:
        detector = DriftDetector(reference_metadata=_metadata())
        valid = pd.DataFrame({"feature": [1.0, 2.0]})
        for invalid in (
            pd.DataFrame({"feature": [1.0, float("nan")]}),
            pd.DataFrame({"feature": [1.0, float("inf")]}),
            pd.DataFrame({"feature": [True, False]}),
            pd.DataFrame({"feature": [1.0 + 2.0j, 2.0 + 1.0j]}),
        ):
            with self.subTest(dtype=str(invalid["feature"].dtype)):
                with self.assertRaises((TypeError, ValueError)):
                    detector.detect(valid, invalid)

    def test_invalid_thresholds_bin_counts_and_smoothing_are_rejected(self) -> None:
        invalid_thresholds = (0, -0.1, float("inf"), float("nan"), True, "0.1")
        for threshold in invalid_thresholds:
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    DriftDetector(
                        reference_metadata=_metadata(),
                        thresholds=threshold,  # type: ignore[arg-type]
                    )

        for value in (0, 1, True, 2.5):
            with self.subTest(bin_count=value):
                with self.assertRaises(ValueError):
                    DriftDetector(
                        reference_metadata=_metadata(),
                        bin_count=value,  # type: ignore[arg-type]
                    )
        for value in (0, -1.0, float("inf"), float("nan"), True):
            with self.subTest(smoothing=value):
                with self.assertRaises(ValueError):
                    DriftDetector(
                        reference_metadata=_metadata(),
                        smoothing=value,  # type: ignore[arg-type]
                    )

    def test_per_feature_thresholds_require_exact_schema_and_are_applied(self) -> None:
        reference = pd.DataFrame({"a": list(range(20)), "b": list(range(20))})
        comparison = pd.DataFrame({"a": list(range(20, 40)), "b": list(range(20))})

        with self.assertRaisesRegex(ValueError, "exactly the dataset feature names"):
            DriftDetector(
                reference_metadata=_metadata(),
                thresholds={"a": 0.1},
            ).detect(reference, comparison)

        result = DriftDetector(
            reference_metadata=_metadata(),
            thresholds={"a": 0.01, "b": 0.5},
        ).detect(reference, comparison)
        self.assertTrue(result.features[0].drift_detected)
        self.assertFalse(result.features[1].drift_detected)
        self.assertEqual(result.features[0].threshold, 0.01)
        self.assertEqual(result.features[1].threshold, 0.5)

    def test_invalid_input_types_and_missing_reference_metadata_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            DriftDetector(reference_metadata=None)  # type: ignore[arg-type]
        detector = DriftDetector(reference_metadata=_metadata())
        with self.assertRaisesRegex(TypeError, "pandas DataFrame"):
            detector.detect([[1.0]], pd.DataFrame({"a": [1.0]}))  # type: ignore[arg-type]

    def test_reference_provenance_is_explicit_and_synthetic_is_not_production(self) -> None:
        metadata = _metadata()
        reference = pd.DataFrame({"feature": [1.0, 2.0]})
        result = DriftDetector(reference_metadata=metadata).detect(
            reference,
            reference.copy(),
        )

        payload = result.to_dict()
        self.assertEqual(payload["reference_metadata"]["baseline_kind"], "synthetic")
        self.assertEqual(
            payload["reference_metadata"]["source_description"],
            "Generated in-memory test values",
        )
        self.assertFalse(PRODUCTION_REFERENCE_BASELINE_AVAILABLE)
        self.assertFalse(payload["production_reference_baseline_available"])
        self.assertIn("No approved production reference baseline", payload["interpretation"])
        with self.assertRaisesRegex(ValueError, "no approved production baseline"):
            ReferenceMetadata(
                description="Unverified",
                baseline_kind="production",  # type: ignore[arg-type]
            )

    def test_inputs_are_unchanged_and_results_are_deterministic_json(self) -> None:
        reference = pd.DataFrame(
            {"a": [1.0, 2.0, 3.0], "b": [10.0, 20.0, 30.0]}
        )
        comparison = pd.DataFrame(
            {"a": [2.0, 3.0, 4.0], "b": [10.0, 20.0, 30.0]}
        )
        original_reference = reference.copy(deep=True)
        original_comparison = comparison.copy(deep=True)
        detector = DriftDetector(reference_metadata=_metadata())

        first = detector.detect(reference, comparison)
        second = detector.detect(reference, comparison)

        pd.testing.assert_frame_equal(reference, original_reference)
        pd.testing.assert_frame_equal(comparison, original_comparison)
        self.assertEqual(first.to_json(), second.to_json())
        self.assertEqual(json.loads(first.to_json()), first.to_dict())
        self.assertNotIn("feature_values", first.to_json())
        self.assertNotIn("[1.0,2.0,3.0]", first.to_json())


if __name__ == "__main__":
    unittest.main(verbosity=2)
