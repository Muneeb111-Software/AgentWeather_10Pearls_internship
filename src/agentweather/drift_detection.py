"""Deterministic PSI distribution-shift checks with explicit reference provenance.

PSI is a distribution-shift indicator only. It does not establish concept drift,
model degradation, or prediction-performance drift. No approved production
reference baseline is currently available for AgentWeather.
"""

from bisect import bisect_right
from dataclasses import asdict, dataclass
import json
import math
from typing import Any, Literal, Mapping

import pandas as pd

DEFAULT_PSI_THRESHOLD = 0.1
DEFAULT_BIN_COUNT = 10
DEFAULT_SMOOTHING = 1e-6
PRODUCTION_REFERENCE_BASELINE_AVAILABLE = False


@dataclass(frozen=True)
class ReferenceMetadata:
    """Caller-declared reference provenance; production is not an allowed label."""

    description: str
    baseline_kind: Literal["synthetic", "unapproved"]
    time_window: str | None = None
    source_description: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("Reference description must be a non-empty string.")
        if self.baseline_kind not in ("synthetic", "unapproved"):
            raise ValueError(
                "baseline_kind must be 'synthetic' or 'unapproved'; "
                "no approved production baseline is available."
            )
        for field_name in ("time_window", "source_description"):
            value = getattr(self, field_name)
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(f"{field_name} must be a non-empty string when supplied.")

    def to_dict(self) -> dict[str, str]:
        """Return supplied provenance, omitting unavailable optional fields."""
        return {
            key: value
            for key, value in asdict(self).items()
            if value is not None
        }


@dataclass(frozen=True)
class FeatureDriftResult:
    feature_name: str
    psi: float
    threshold: float
    drift_detected: bool
    reference_sample_count: int
    comparison_sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DriftSummary:
    feature_count: int
    drifted_feature_count: int
    drift_detected: bool
    reference_sample_count: int
    comparison_sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DriftDetectionResult:
    reference_metadata: ReferenceMetadata
    features: tuple[FeatureDriftResult, ...]
    summary: DriftSummary
    interpretation: str
    production_reference_baseline_available: bool = (
        PRODUCTION_REFERENCE_BASELINE_AVAILABLE
    )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible result without embedding input feature values."""
        return {
            "reference_metadata": self.reference_metadata.to_dict(),
            "features": [feature.to_dict() for feature in self.features],
            "summary": self.summary.to_dict(),
            "interpretation": self.interpretation,
            "production_reference_baseline_available": (
                self.production_reference_baseline_available
            ),
        }

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=True,
            separators=(",", ":"),
            allow_nan=False,
        )


def _validate_frame(frame: Any, label: str) -> tuple[list[str], dict[str, list[float]]]:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{label} dataset must be a pandas DataFrame.")
    if frame.ndim != 2 or frame.shape[0] == 0 or frame.shape[1] == 0:
        raise ValueError(f"{label} dataset must contain rows and feature columns.")
    if not frame.columns.is_unique:
        raise ValueError(f"{label} dataset contains duplicate feature names.")

    columns = list(frame.columns)
    if any(not isinstance(column, str) or not column.strip() for column in columns):
        raise ValueError(f"{label} feature names must be non-empty strings.")

    values_by_feature: dict[str, list[float]] = {}
    for column in columns:
        dtype = frame[column].dtype
        if (
            not pd.api.types.is_numeric_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_complex_dtype(dtype)
        ):
            raise TypeError(f"{label} feature '{column}' must contain real numeric values.")
        try:
            values = frame[column].to_numpy(
                dtype=float,
                na_value=math.nan,
                copy=True,
            ).tolist()
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError(
                f"{label} feature '{column}' must contain real numeric values."
            ) from exc
        if any(not math.isfinite(value) for value in values):
            raise ValueError(f"{label} feature '{column}' contains NaN or infinity.")
        values_by_feature[column] = values
    return columns, values_by_feature


def _quantile(sorted_values: list[float], probability: float) -> float:
    position = (len(sorted_values) - 1) * probability
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return sorted_values[lower_index]
    weight = position - lower_index
    return (
        sorted_values[lower_index] * (1.0 - weight)
        + sorted_values[upper_index] * weight
    )


def _population_counts(values: list[float], cut_points: list[float]) -> list[int]:
    counts = [0] * (len(cut_points) + 1)
    for value in values:
        counts[bisect_right(cut_points, value)] += 1
    return counts


def _psi_from_counts(
    reference_counts: list[int],
    comparison_counts: list[int],
    *,
    smoothing: float,
) -> float:
    bin_count = len(reference_counts)
    reference_total = sum(reference_counts)
    comparison_total = sum(comparison_counts)
    normalization = 1.0 + smoothing * bin_count
    score = 0.0
    for reference_count, comparison_count in zip(
        reference_counts,
        comparison_counts,
    ):
        reference_share = (
            reference_count / reference_total + smoothing
        ) / normalization
        comparison_share = (
            comparison_count / comparison_total + smoothing
        ) / normalization
        score += (comparison_share - reference_share) * math.log(
            comparison_share / reference_share
        )
    return score


class DriftDetector:
    """Compare explicit tabular datasets using per-feature population PSI.

    Quantile cut points are derived only from the reference values. Empty bins
    receive a small ``smoothing`` mass on normalized shares.
    For a constant reference feature, PSI compares reference-equal values with
    values outside that constant, so a changed constant is not hidden.
    """

    def __init__(
        self,
        *,
        reference_metadata: ReferenceMetadata,
        thresholds: float | Mapping[str, float] = DEFAULT_PSI_THRESHOLD,
        bin_count: int = DEFAULT_BIN_COUNT,
        smoothing: float = DEFAULT_SMOOTHING,
    ) -> None:
        if not isinstance(reference_metadata, ReferenceMetadata):
            raise TypeError("reference_metadata must be an explicit ReferenceMetadata.")
        if (
            isinstance(bin_count, bool)
            or not isinstance(bin_count, int)
            or bin_count < 2
        ):
            raise ValueError("bin_count must be an integer of at least 2.")
        if (
            isinstance(smoothing, bool)
            or not isinstance(smoothing, (int, float))
            or not math.isfinite(smoothing)
            or smoothing <= 0
        ):
            raise ValueError("smoothing must be a positive finite number.")

        if isinstance(thresholds, Mapping):
            if not thresholds:
                raise ValueError("thresholds mapping cannot be empty.")
            if any(
                not isinstance(name, str) or not name.strip()
                for name in thresholds
            ):
                raise ValueError("threshold mapping keys must be non-empty feature names.")
            for name, threshold in thresholds.items():
                self._validate_threshold(threshold, name)
            self._thresholds: float | dict[str, float] = dict(thresholds)
        else:
            self._validate_threshold(thresholds, "default")
            self._thresholds = float(thresholds)

        self._reference_metadata = reference_metadata
        self._bin_count = bin_count
        self._smoothing = float(smoothing)

    @staticmethod
    def _validate_threshold(value: Any, name: str) -> None:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"PSI threshold for '{name}' must be a positive finite number.")

    def _threshold_for(self, feature_name: str, feature_names: list[str]) -> float:
        if isinstance(self._thresholds, float):
            return self._thresholds
        if set(self._thresholds) != set(feature_names):
            raise ValueError(
                "Per-feature thresholds must contain exactly the dataset feature names."
            )
        return self._thresholds[feature_name]

    def detect(
        self,
        reference: pd.DataFrame,
        comparison: pd.DataFrame,
    ) -> DriftDetectionResult:
        """Calculate deterministic PSI results without modifying either input."""
        reference_features, reference_values = _validate_frame(reference, "Reference")
        comparison_features, comparison_values = _validate_frame(
            comparison,
            "Comparison",
        )
        if reference_features != comparison_features:
            raise ValueError(
                "Reference and comparison feature names and order must match exactly."
            )
        if isinstance(self._thresholds, dict) and set(self._thresholds) != set(
            reference_features
        ):
            raise ValueError(
                "Per-feature thresholds must contain exactly the dataset feature names."
            )

        feature_results: list[FeatureDriftResult] = []
        for feature_name in reference_features:
            reference_feature = reference_values[feature_name]
            comparison_feature = comparison_values[feature_name]
            reference_sorted = sorted(reference_feature)
            if reference_sorted[0] == reference_sorted[-1]:
                constant_value = reference_sorted[0]
                reference_counts = [
                    len(reference_feature),
                    0,
                ]
                comparison_equal_count = sum(
                    value == constant_value for value in comparison_feature
                )
                comparison_counts = [
                    comparison_equal_count,
                    len(comparison_feature) - comparison_equal_count,
                ]
            else:
                cut_points = sorted(
                    {
                        _quantile(reference_sorted, index / self._bin_count)
                        for index in range(1, self._bin_count)
                    }
                )
                reference_counts = _population_counts(reference_feature, cut_points)
                comparison_counts = _population_counts(
                    comparison_feature,
                    cut_points,
                )

            psi = _psi_from_counts(
                reference_counts,
                comparison_counts,
                smoothing=self._smoothing,
            )
            threshold = self._threshold_for(feature_name, reference_features)
            feature_results.append(
                FeatureDriftResult(
                    feature_name=feature_name,
                    psi=psi,
                    threshold=threshold,
                    drift_detected=psi >= threshold,
                    reference_sample_count=len(reference_feature),
                    comparison_sample_count=len(comparison_feature),
                )
            )

        drifted_count = sum(feature.drift_detected for feature in feature_results)
        summary = DriftSummary(
            feature_count=len(feature_results),
            drifted_feature_count=drifted_count,
            drift_detected=drifted_count > 0,
            reference_sample_count=len(reference),
            comparison_sample_count=len(comparison),
        )
        return DriftDetectionResult(
            reference_metadata=self._reference_metadata,
            features=tuple(feature_results),
            summary=summary,
            interpretation=(
                "PSI is a distribution-shift indicator only; it does not prove model "
                "degradation, concept drift, or prediction-performance drift. "
                "No approved production reference baseline is available."
            ),
        )
