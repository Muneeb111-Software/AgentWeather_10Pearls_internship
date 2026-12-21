"""Evaluation metrics for regression, rain probability, and circular wind direction."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)

from agentweather.models.config import CALM_WIND_THRESHOLD_KMH


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, RMSE, and R2 for continuous regression targets."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_t, y_p)),
        "rmse": float(root_mean_squared_error(y_t, y_p)),
        "r2": float(r2_score(y_t, y_p)),
    }


def compute_precipitation_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    wet_threshold: float = 0.1,
) -> dict[str, float]:
    """Compute MAE separately on wet (``>= 0.1 mm``) and dry target hours."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    wet_mask = y_t >= wet_threshold
    dry_mask = ~wet_mask

    return {
        "wet_count": float(np.sum(wet_mask)),
        "dry_count": float(np.sum(dry_mask)),
        "wet_mae": float(mean_absolute_error(y_t[wet_mask], y_p[wet_mask])) if np.any(wet_mask) else float("nan"),
        "dry_mae": float(mean_absolute_error(y_t[dry_mask], y_p[dry_mask])) if np.any(dry_mask) else float("nan"),
    }


def compute_probability_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    eps: float = 1e-15,
) -> dict[str, float]:
    """Compute Brier score, log loss, ROC-AUC, and PR-AUC for binary probabilities."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    if np.any((y_p < 0.0) | (y_p > 1.0)) or not np.isfinite(y_p).all():
        raise ValueError("Predicted probabilities must be finite and within [0, 1].")

    unique_classes = np.unique(y_t)
    if not set(unique_classes).issubset({0, 1}):
        raise ValueError("Binary ground-truth labels must contain only 0 and 1.")

    brier = float(brier_score_loss(y_t, y_p))
    clipped_probs = np.clip(y_p, eps, 1.0 - eps)
    ll = float(log_loss(y_t, clipped_probs, labels=[0, 1]))

    if len(unique_classes) < 2:
        roc_auc = float("nan")
    else:
        roc_auc = float(roc_auc_score(y_t, y_p))

    if int(np.sum(y_t == 1)) == 0:
        pr_auc = float("nan")
    else:
        pr_auc = float(average_precision_score(y_t, y_p))

    return {
        "brier_score": brier,
        "log_loss": ll,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


def normalize_degrees(angles_deg: np.ndarray) -> np.ndarray:
    """Normalize angles into the half-open interval ``[0, 360)``."""
    return np.mod(np.asarray(angles_deg, dtype=float), 360.0)


def reconstruct_wind_direction_deg(
    sin_values: np.ndarray,
    cos_values: np.ndarray,
) -> np.ndarray:
    """Reconstruct wind direction angles in ``[0, 360)`` from sine and cosine."""
    angles = np.degrees(np.arctan2(np.asarray(sin_values, dtype=float), np.asarray(cos_values, dtype=float)))
    return normalize_degrees(angles)


def circular_angular_error_deg(
    y_true_deg: np.ndarray,
    y_pred_deg: np.ndarray,
) -> np.ndarray:
    """Compute shortest circular angular distance in ``[0, 180]`` degrees."""
    true_norm = normalize_degrees(y_true_deg)
    pred_norm = normalize_degrees(y_pred_deg)
    diff = np.abs(pred_norm - true_norm)
    return np.minimum(diff, 360.0 - diff)


def compute_circular_metrics(
    y_true_deg: np.ndarray,
    y_pred_deg: np.ndarray,
    wind_speed: np.ndarray | None = None,
    calm_threshold: float = CALM_WIND_THRESHOLD_KMH,
) -> dict[str, float]:
    """Compute circular angular MAE/RMSE and optional non-calm diagnostics."""
    errors = circular_angular_error_deg(y_true_deg, y_pred_deg)
    metrics: dict[str, float] = {
        "circular_mae_deg": float(np.mean(errors)),
        "circular_rmse_deg": float(np.sqrt(np.mean(errors ** 2))),
    }

    if wind_speed is not None:
        ws = np.asarray(wind_speed, dtype=float)
        non_calm_mask = ws >= calm_threshold
        calm_mask = ~non_calm_mask
        metrics["calm_count"] = float(np.sum(calm_mask))
        metrics["non_calm_count"] = float(np.sum(non_calm_mask))
        metrics["non_calm_circular_mae_deg"] = (
            float(np.mean(errors[non_calm_mask])) if np.any(non_calm_mask) else float("nan")
        )
        metrics["calm_circular_mae_deg"] = (
            float(np.mean(errors[calm_mask])) if np.any(calm_mask) else float("nan")
        )

    return metrics
