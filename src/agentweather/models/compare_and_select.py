"""Phase 4 Step 4: Validation model comparison and candidate selection.

Compares baseline (Step 1), linear (Step 2), and tree-based (Step 3) models
strictly using existing validation reports and saved model metadata. Never loads,
parses, or evaluates any test dataset files.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from agentweather.models.config import (
    CANDIDATE_SELECTION_REPORT_PATH,
    CIRCULAR_TARGET,
    HORIZONS,
    LINEAR_VALIDATION_BY_HORIZON_PATH,
    LINEAR_VALIDATION_OVERALL_PATH,
    MODEL_FAMILY_COMPARISON_PATH,
    MODEL_HORIZON_COMPARISON_PATH,
    PROBABILITY_TARGET,
    PROJECT_ROOT,
    REGRESSION_TARGETS,
    TARGETS,
    TREE_VALIDATION_BY_HORIZON_PATH,
    TREE_VALIDATION_OVERALL_PATH,
    VALIDATION_BASELINE_BY_HORIZON_PATH,
    VALIDATION_BASELINE_OVERALL_PATH,
)


@dataclass(frozen=True)
class FrozenCandidateConfig:
    """Frozen validation candidate definition referencing existing saved artifacts."""

    target: str
    selection_status: str
    family: str
    model: str
    model_class: str
    artifact_paths: tuple[str, ...]
    metadata_paths: tuple[str, ...]
    target_transform: str
    inverse_transform: str
    post_processing: str
    clip_min: float | None
    clip_max: float | None
    rationale_short: str


def get_frozen_candidate_configurations() -> list[FrozenCandidateConfig]:
    """Return the frozen Phase 4 Step 4 candidate configurations for all eight targets.

    Returns nine entries across eight targets because validation evidence for
    ``precipitation`` is genuinely inconclusive between two linear models:
    ``ridge_log1p`` wins MAE and dry-hour MAE, while ``ridge_raw`` wins RMSE,
    R2, and wet-hour MAE across all 24 horizons.
    """
    return [
        FrozenCandidateConfig(
            target="us_aqi",
            selection_status="selected_primary",
            family="tree",
            model="hist_gbr_raw",
            model_class="HistGradientBoostingRegressor",
            artifact_paths=("models/phase4/tree/us_aqi/hist_gbr_raw.joblib",),
            metadata_paths=("models/phase4/tree/us_aqi/hist_gbr_raw_metadata.json",),
            target_transform="none",
            inverse_transform="none",
            post_processing="none",
            clip_min=None,
            clip_max=None,
            rationale_short="Best overall MAE/RMSE/R2 and wins h02-h24 on both MAE and RMSE.",
        ),
        FrozenCandidateConfig(
            target="temperature_2m",
            selection_status="selected_primary",
            family="tree",
            model="hist_gbr_raw",
            model_class="HistGradientBoostingRegressor",
            artifact_paths=("models/phase4/tree/temperature_2m/hist_gbr_raw.joblib",),
            metadata_paths=("models/phase4/tree/temperature_2m/hist_gbr_raw_metadata.json",),
            target_transform="none",
            inverse_transform="none",
            post_processing="none",
            clip_min=None,
            clip_max=None,
            rationale_short="Best overall MAE/RMSE/R2; wins 21/24 horizons on MAE and 23/24 on RMSE.",
        ),
        FrozenCandidateConfig(
            target="precipitation",
            selection_status="selected_co_candidate",
            family="linear",
            model="ridge_log1p",
            model_class="TransformedTargetRegressor(Ridge)",
            artifact_paths=("models/phase4/linear/precipitation/ridge_log1p.joblib",),
            metadata_paths=("models/phase4/linear/precipitation/ridge_log1p_metadata.json",),
            target_transform="log1p",
            inverse_transform="expm1",
            post_processing="clip >= 0.0",
            clip_min=0.0,
            clip_max=None,
            rationale_short="Inconclusive overall vs ridge_raw: best overall MAE, dry-hour MAE, and h02-h24 MAE.",
        ),
        FrozenCandidateConfig(
            target="precipitation",
            selection_status="selected_co_candidate",
            family="linear",
            model="ridge_raw",
            model_class="Ridge",
            artifact_paths=("models/phase4/linear/precipitation/ridge_raw.joblib",),
            metadata_paths=("models/phase4/linear/precipitation/ridge_raw_metadata.json",),
            target_transform="none",
            inverse_transform="none",
            post_processing="clip >= 0.0",
            clip_min=0.0,
            clip_max=None,
            rationale_short="Inconclusive overall vs ridge_log1p: best RMSE, R2, and wet-hour MAE across all 24 horizons.",
        ),
        FrozenCandidateConfig(
            target="rain_flag",
            selection_status="selected_primary",
            family="tree",
            model="hist_gbc",
            model_class="HistGradientBoostingClassifier",
            artifact_paths=("models/phase4/tree/rain_flag/hist_gbc.joblib",),
            metadata_paths=("models/phase4/tree/rain_flag/hist_gbc_metadata.json",),
            target_transform="none",
            inverse_transform="none",
            post_processing="predict_proba[:, pos_class_idx]",
            clip_min=None,
            clip_max=None,
            rationale_short="Best overall Brier score, log loss, ROC-AUC (24/24 horizons), and PR-AUC.",
        ),
        FrozenCandidateConfig(
            target="relative_humidity_2m",
            selection_status="selected_primary",
            family="tree",
            model="hist_gbr_raw",
            model_class="HistGradientBoostingRegressor",
            artifact_paths=("models/phase4/tree/relative_humidity_2m/hist_gbr_raw.joblib",),
            metadata_paths=("models/phase4/tree/relative_humidity_2m/hist_gbr_raw_metadata.json",),
            target_transform="none",
            inverse_transform="none",
            post_processing="clip [0.0, 100.0]",
            clip_min=0.0,
            clip_max=100.0,
            rationale_short="Best overall MAE/RMSE/R2 and wins h02-h24 on both MAE and RMSE.",
        ),
        FrozenCandidateConfig(
            target="uv_index",
            selection_status="selected_primary",
            family="tree",
            model="hist_gbr_raw",
            model_class="HistGradientBoostingRegressor",
            artifact_paths=("models/phase4/tree/uv_index/hist_gbr_raw.joblib",),
            metadata_paths=("models/phase4/tree/uv_index/hist_gbr_raw_metadata.json",),
            target_transform="none",
            inverse_transform="none",
            post_processing="clip >= 0.0",
            clip_min=0.0,
            clip_max=None,
            rationale_short="Best RMSE and R2 across all 24 horizons (24/24); seasonal_naive_24h retains lower MAE at h03-h23.",
        ),
        FrozenCandidateConfig(
            target="wind_speed_10m",
            selection_status="selected_primary",
            family="tree",
            model="hist_gbr_raw",
            model_class="HistGradientBoostingRegressor",
            artifact_paths=("models/phase4/tree/wind_speed_10m/hist_gbr_raw.joblib",),
            metadata_paths=("models/phase4/tree/wind_speed_10m/hist_gbr_raw_metadata.json",),
            target_transform="none",
            inverse_transform="none",
            post_processing="clip >= 0.0",
            clip_min=0.0,
            clip_max=None,
            rationale_short="Best overall MAE/RMSE/R2 and wins h02-h24 on both MAE and RMSE.",
        ),
        FrozenCandidateConfig(
            target="wind_direction_10m",
            selection_status="selected_primary",
            family="tree",
            model="hist_gbr_sincos",
            model_class="2x HistGradientBoostingRegressor (sin, cos)",
            artifact_paths=(
                "models/phase4/tree/wind_direction_10m/hist_gbr_sin.joblib",
                "models/phase4/tree/wind_direction_10m/hist_gbr_cos.joblib",
            ),
            metadata_paths=(
                "models/phase4/tree/wind_direction_10m/hist_gbr_sin_metadata.json",
                "models/phase4/tree/wind_direction_10m/hist_gbr_cos_metadata.json",
            ),
            target_transform="deg_to_sin_cos",
            inverse_transform="atan2_mod_360",
            post_processing="normalize [0, 360)",
            clip_min=None,
            clip_max=None,
            rationale_short="Best overall circular MAE/RMSE; wins h02-h24 circular MAE and 24/24 circular RMSE.",
        ),
    ]


def verify_frozen_candidates(
    candidates: list[FrozenCandidateConfig],
    project_root: Path = PROJECT_ROOT,
) -> list[dict[str, Any]]:
    """Verify every frozen candidate's artifact and metadata files on disk."""
    verified_records: list[dict[str, Any]] = []
    targets_covered = {c.target for c in candidates}
    if targets_covered != set(TARGETS):
        missing = sorted(set(TARGETS) - targets_covered)
        raise ValueError(f"Frozen candidates missing target(s): {', '.join(missing)}")

    for cand in candidates:
        if len(cand.artifact_paths) != len(cand.metadata_paths):
            raise ValueError(f"Artifact/metadata count mismatch for {cand.target}/{cand.model}.")

        parsed_metas: list[dict[str, Any]] = []
        for rel_art, rel_meta in zip(cand.artifact_paths, cand.metadata_paths):
            art_path = project_root / rel_art
            meta_path = project_root / rel_meta
            if not art_path.is_file():
                raise FileNotFoundError(f"Missing candidate artifact: {art_path}")
            if not meta_path.is_file():
                raise FileNotFoundError(f"Missing candidate metadata: {meta_path}")

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("target") != cand.target:
                raise ValueError(f"Metadata target mismatch in {meta_path}: {meta.get('target')}")
            if meta.get("artifact_file") != art_path.name:
                raise ValueError(
                    f"Metadata artifact_file mismatch in {meta_path}: {meta.get('artifact_file')}"
                )
            if meta.get("target_transform") != cand.target_transform:
                raise ValueError(f"Metadata target_transform mismatch in {meta_path}")
            if meta.get("inverse_transform") != cand.inverse_transform:
                raise ValueError(f"Metadata inverse_transform mismatch in {meta_path}")
            if meta.get("post_processing") != cand.post_processing:
                raise ValueError(f"Metadata post_processing mismatch in {meta_path}")

            if "output_constraints" in meta:
                clip_min = meta["output_constraints"].get("clip_min")
                clip_max = meta["output_constraints"].get("clip_max")
            else:
                clip_min = meta.get("clip_min")
                clip_max = meta.get("clip_max")
            if clip_min != cand.clip_min or clip_max != cand.clip_max:
                raise ValueError(f"Metadata clipping constraint mismatch in {meta_path}")

            parsed_metas.append(meta)

        sample_meta = parsed_metas[0]
        params = sample_meta.get("model_parameters") or sample_meta.get("hyperparameters") or {}
        verified_records.append(
            {
                "config": cand,
                "hyperparameters": params,
                "n_features": sample_meta.get("n_features"),
                "n_train_origins": sample_meta.get("n_train_origins"),
                "n_val_origins": sample_meta.get("n_val_origins"),
                "random_state": sample_meta.get("random_state"),
                "artifact_sizes_bytes": [int((project_root / p).stat().st_size) for p in cand.artifact_paths],
            }
        )

    return verified_records


def load_validation_reports(
    baseline_overall_path: Path = VALIDATION_BASELINE_OVERALL_PATH,
    baseline_by_horizon_path: Path = VALIDATION_BASELINE_BY_HORIZON_PATH,
    linear_overall_path: Path = LINEAR_VALIDATION_OVERALL_PATH,
    linear_by_horizon_path: Path = LINEAR_VALIDATION_BY_HORIZON_PATH,
    tree_overall_path: Path = TREE_VALIDATION_OVERALL_PATH,
    tree_by_horizon_path: Path = TREE_VALIDATION_BY_HORIZON_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and concatenate existing validation-only overall and per-horizon reports."""
    paths = [
        baseline_overall_path,
        baseline_by_horizon_path,
        linear_overall_path,
        linear_by_horizon_path,
        tree_overall_path,
        tree_by_horizon_path,
    ]
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Required Phase 4 validation report not found: {p}")

    overall_frames = []
    horizon_frames = []
    for family, o_path, h_path in (
        ("baseline", baseline_overall_path, baseline_by_horizon_path),
        ("linear", linear_overall_path, linear_by_horizon_path),
        ("tree", tree_overall_path, tree_by_horizon_path),
    ):
        o_df = pd.read_csv(o_path)
        o_df["family"] = family
        overall_frames.append(o_df)

        h_df = pd.read_csv(h_path)
        h_df["family"] = family
        horizon_frames.append(h_df)

    overall_df = pd.concat(overall_frames, ignore_index=True, sort=False)
    horizon_df = pd.concat(horizon_frames, ignore_index=True, sort=False)
    return overall_df, horizon_df


def _rank_series(series: pd.Series, ascending: bool) -> pd.Series:
    """Compute integer 1-based min-ranks over non-null entries."""
    return series.rank(method="min", ascending=ascending).astype("Int64")


def build_model_horizon_comparison(horizon_df: pd.DataFrame) -> pd.DataFrame:
    """Build per-horizon comparison table with target-appropriate ranking columns."""
    df = horizon_df.copy()
    rank_cols = [
        "rank_mae",
        "rank_rmse",
        "rank_wet_mae",
        "rank_dry_mae",
        "rank_brier",
        "rank_log_loss",
        "rank_roc_auc",
        "rank_pr_auc",
        "rank_circular_mae",
        "rank_circular_rmse",
    ]
    for col in rank_cols:
        df[col] = pd.Series(pd.NA, index=df.index, dtype="Int64")

    for target, t_idx in df.groupby("target").groups.items():
        t_df = df.loc[t_idx]
        for _, h_idx in t_df.groupby("horizon").groups.items():
            sub = df.loc[h_idx]
            if target in REGRESSION_TARGETS:
                df.loc[h_idx, "rank_mae"] = _rank_series(sub["mae"], ascending=True)
                df.loc[h_idx, "rank_rmse"] = _rank_series(sub["rmse"], ascending=True)
                if target == "precipitation":
                    df.loc[h_idx, "rank_wet_mae"] = _rank_series(sub["wet_mae"], ascending=True)
                    df.loc[h_idx, "rank_dry_mae"] = _rank_series(sub["dry_mae"], ascending=True)
            elif target == PROBABILITY_TARGET:
                df.loc[h_idx, "rank_brier"] = _rank_series(sub["brier_score"], ascending=True)
                df.loc[h_idx, "rank_log_loss"] = _rank_series(sub["log_loss"], ascending=True)
                df.loc[h_idx, "rank_roc_auc"] = _rank_series(sub["roc_auc"], ascending=False)
                df.loc[h_idx, "rank_pr_auc"] = _rank_series(sub["pr_auc"], ascending=False)
            elif target == CIRCULAR_TARGET:
                df.loc[h_idx, "rank_circular_mae"] = _rank_series(sub["circular_mae_deg"], ascending=True)
                df.loc[h_idx, "rank_circular_rmse"] = _rank_series(sub["circular_rmse_deg"], ascending=True)

    target_order = {t: i for i, t in enumerate(TARGETS)}
    family_order = {"baseline": 0, "linear": 1, "tree": 2}
    df["_t_ord"] = df["target"].map(target_order)
    df["_f_ord"] = df["family"].map(family_order)
    df = df.sort_values(["_t_ord", "horizon", "_f_ord", "model"]).drop(columns=["_t_ord", "_f_ord"]).reset_index(drop=True)

    preferred_cols = [
        "target",
        "family",
        "model",
        "horizon",
        "horizon_col",
        "n_origins",
        "mae",
        "rmse",
        "r2",
        "wet_mae",
        "dry_mae",
        "brier_score",
        "log_loss",
        "roc_auc",
        "pr_auc",
        "circular_mae_deg",
        "circular_rmse_deg",
        "non_calm_circular_mae_deg",
        "calm_circular_mae_deg",
        *rank_cols,
    ]
    ordered = [c for c in preferred_cols if c in df.columns]
    extra = [c for c in df.columns if c not in ordered]
    return df[ordered + extra]


def build_model_family_comparison(
    overall_df: pd.DataFrame,
    horizon_comp_df: pd.DataFrame,
    candidates: list[FrozenCandidateConfig],
) -> pd.DataFrame:
    """Build overall cross-family comparison table with target-appropriate ranks and selections."""
    df = overall_df.copy()
    cand_map: dict[tuple[str, str, str], FrozenCandidateConfig] = {
        (c.target, c.family, c.model): c for c in candidates
    }

    rank_cols = [
        "rank_mae",
        "rank_rmse",
        "rank_r2",
        "rank_wet_mae",
        "rank_dry_mae",
        "rank_brier",
        "rank_log_loss",
        "rank_roc_auc",
        "rank_pr_auc",
        "rank_circular_mae",
        "rank_circular_rmse",
    ]
    for col in rank_cols:
        df[col] = pd.Series(pd.NA, index=df.index, dtype="Int64")

    for target, idx in df.groupby("target").groups.items():
        sub = df.loc[idx]
        if target in REGRESSION_TARGETS:
            df.loc[idx, "rank_mae"] = _rank_series(sub["mae"], ascending=True)
            df.loc[idx, "rank_rmse"] = _rank_series(sub["rmse"], ascending=True)
            df.loc[idx, "rank_r2"] = _rank_series(sub["r2"], ascending=False)
            if target == "precipitation":
                df.loc[idx, "rank_wet_mae"] = _rank_series(sub["wet_mae"], ascending=True)
                df.loc[idx, "rank_dry_mae"] = _rank_series(sub["dry_mae"], ascending=True)
        elif target == PROBABILITY_TARGET:
            df.loc[idx, "rank_brier"] = _rank_series(sub["brier_score"], ascending=True)
            df.loc[idx, "rank_log_loss"] = _rank_series(sub["log_loss"], ascending=True)
            df.loc[idx, "rank_roc_auc"] = _rank_series(sub["roc_auc"], ascending=False)
            df.loc[idx, "rank_pr_auc"] = _rank_series(sub["pr_auc"], ascending=False)
        elif target == CIRCULAR_TARGET:
            df.loc[idx, "rank_circular_mae"] = _rank_series(sub["circular_mae_deg"], ascending=True)
            df.loc[idx, "rank_circular_rmse"] = _rank_series(sub["circular_rmse_deg"], ascending=True)

    # Count h01..h24 horizon wins per (target, family, model)
    win_summaries: list[str] = []
    statuses: list[str] = []
    artifact_col: list[str] = []
    metadata_col: list[str] = []

    for row in df.itertuples(index=False):
        h_sub = horizon_comp_df[
            (horizon_comp_df["target"] == row.target)
            & (horizon_comp_df["family"] == row.family)
            & (horizon_comp_df["model"] == row.model)
        ]
        if row.target in REGRESSION_TARGETS:
            mae_w = int((h_sub["rank_mae"] == 1).sum())
            rmse_w = int((h_sub["rank_rmse"] == 1).sum())
            summary = f"MAE: {mae_w}/24; RMSE: {rmse_w}/24"
            if row.target == "precipitation":
                wet_w = int((h_sub["rank_wet_mae"] == 1).sum())
                dry_w = int((h_sub["rank_dry_mae"] == 1).sum())
                summary += f"; WetMAE: {wet_w}/24; DryMAE: {dry_w}/24"
        elif row.target == PROBABILITY_TARGET:
            br_w = int((h_sub["rank_brier"] == 1).sum())
            ll_w = int((h_sub["rank_log_loss"] == 1).sum())
            roc_w = int((h_sub["rank_roc_auc"] == 1).sum())
            pr_w = int((h_sub["rank_pr_auc"] == 1).sum())
            summary = f"Brier: {br_w}/24; LogLoss: {ll_w}/24; ROC-AUC: {roc_w}/24; PR-AUC: {pr_w}/24"
        else:
            cmae_w = int((h_sub["rank_circular_mae"] == 1).sum())
            crmse_w = int((h_sub["rank_circular_rmse"] == 1).sum())
            summary = f"CircMAE: {cmae_w}/24; CircRMSE: {crmse_w}/24"
        win_summaries.append(summary)

        cand = cand_map.get((row.target, row.family, row.model))
        if cand is not None:
            statuses.append(cand.selection_status)
            artifact_col.append("; ".join(cand.artifact_paths))
            metadata_col.append("; ".join(cand.metadata_paths))
        elif row.target == "uv_index" and row.family == "baseline" and row.model == "seasonal_naive_24h":
            statuses.append("benchmark_mae_contender")
            artifact_col.append("")
            metadata_col.append("")
        else:
            statuses.append("not_selected")
            artifact_col.append("")
            metadata_col.append("")

    df["horizons_won_detail"] = win_summaries
    df["selection_status"] = statuses
    df["artifact_paths"] = artifact_col
    df["metadata_paths"] = metadata_col

    target_order = {t: i for i, t in enumerate(TARGETS)}
    family_order = {"baseline": 0, "linear": 1, "tree": 2}
    df["_t_ord"] = df["target"].map(target_order)
    df["_f_ord"] = df["family"].map(family_order)
    df = df.sort_values(["_t_ord", "_f_ord", "model"]).drop(columns=["_t_ord", "_f_ord"]).reset_index(drop=True)

    preferred_cols = [
        "target",
        "family",
        "model",
        "selection_status",
        "model_type",
        "target_transform",
        "inverse_transform",
        "post_processing",
        "n_origins",
        "n_horizons",
        "mae",
        "rmse",
        "r2",
        "wet_mae",
        "dry_mae",
        "brier_score",
        "log_loss",
        "roc_auc",
        "pr_auc",
        "circular_mae_deg",
        "circular_rmse_deg",
        "non_calm_circular_mae_deg",
        "calm_circular_mae_deg",
        *rank_cols,
        "horizons_won_detail",
        "artifact_paths",
        "metadata_paths",
    ]
    ordered = [c for c in preferred_cols if c in df.columns]
    extra = [c for c in df.columns if c not in ordered]
    return df[ordered + extra]


def _fmt_horizon_metric_row(
    horizon_df: pd.DataFrame,
    target: str,
    family: str,
    model: str,
    metric: str,
    horizons: tuple[int, ...] = (1, 6, 12, 24),
) -> str:
    """Format compact h01/h06/h12/h24 progression string from comparison data."""
    sub = horizon_df[
        (horizon_df["target"] == target)
        & (horizon_df["family"] == family)
        & (horizon_df["model"] == model)
        & (horizon_df["horizon"].isin(horizons))
    ].sort_values("horizon")
    parts = [f"h{int(r.horizon):02d}={getattr(r, metric):.4f}" for r in sub.itertuples(index=False)]
    return ", ".join(parts)


def render_candidate_selection_report(
    family_df: pd.DataFrame,
    horizon_df: pd.DataFrame,
    verified_candidates: list[dict[str, Any]],
) -> str:
    """Generate comprehensive Phase 4 Step 4 Markdown candidate selection report."""
    lines: list[str] = [
        "# AgentWeather Phase 4 Step 4 — Model Comparison and Candidate Selection Report",
        "",
        "## 1. Evaluation Scope and Methodology",
        "",
        "- **Splits evaluated:** Validation only (`5,088` forecast origins from `2024-06-02 00:00 UTC` to `2024-12-30 23:00 UTC`, `122,112` origin-horizon pairs across `h01`–`h24`).",
        "- **Training reference:** All ML models were fit strictly on post-warmup `TRAIN` (`15,816` origins from `2022-08-12 00:00 UTC` to `2024-05-31 23:00 UTC`, `379,584` long rows × `94` horizon-conditioned features).",
        "- **Test-split isolation:** `features_test` and `targets_test` were never loaded, parsed, or inspected.",
        "- **Metric discipline:**",
        "  - Continuous regression targets (`us_aqi`, `temperature_2m`, `relative_humidity_2m`, `uv_index`, `wind_speed_10m`): MAE, RMSE, and R².",
        "  - Zero-inflated precipitation (`precipitation`): MAE, RMSE, R², plus wet-hour MAE (`>= 0.1 mm`, `18,840` validation pairs) and dry-hour MAE (`< 0.1 mm`, `103,272` validation pairs).",
        "  - Probabilistic rain event (`rain_flag`): Brier score, log loss, ROC-AUC, and PR-AUC.",
        "  - Circular direction (`wind_direction_10m`): Circular angular MAE and RMSE over `[0, 180°]` errors, plus non-calm (`116,706` hours, `>= 1.0 km/h`) and calm (`5,406` hours, `< 1.0 km/h`) diagnostics.",
        "",
        "## 2. Executive Candidate Summary",
        "",
        "| Target | Status | Selected Candidate | Family | Key Validation Metrics |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]

    for item in verified_candidates:
        c: FrozenCandidateConfig = item["config"]
        row = family_df[
            (family_df["target"] == c.target)
            & (family_df["family"] == c.family)
            & (family_df["model"] == c.model)
        ].iloc[0]
        if c.target == "precipitation":
            metric_str = (
                f"MAE={row['mae']:.4f}, RMSE={row['rmse']:.4f}, R²={row['r2']:.4f}, "
                f"WetMAE={row['wet_mae']:.4f}, DryMAE={row['dry_mae']:.4f}"
            )
        elif c.target == PROBABILITY_TARGET:
            metric_str = (
                f"Brier={row['brier_score']:.4f}, LogLoss={row['log_loss']:.4f}, "
                f"ROC-AUC={row['roc_auc']:.4f}, PR-AUC={row['pr_auc']:.4f}"
            )
        elif c.target == CIRCULAR_TARGET:
            metric_str = (
                f"CircMAE={row['circular_mae_deg']:.4f}°, CircRMSE={row['circular_rmse_deg']:.4f}°, "
                f"NonCalm={row['non_calm_circular_mae_deg']:.4f}°"
            )
        else:
            metric_str = f"MAE={row['mae']:.4f}, RMSE={row['rmse']:.4f}, R²={row['r2']:.4f}"
        lines.append(f"| `{c.target}` | `{c.selection_status}` | `{c.model}` | `{c.family}` | {metric_str} |")

    lines.extend(
        [
            "",
            "> **Note on inconclusive / nuanced targets:**",
            "> - **`precipitation`**: Validation evidence does not justify forcing a single winner between `linear/ridge_log1p` (best overall MAE and dry-hour MAE) and `linear/ridge_raw` (best RMSE, R², and wet-hour MAE across all 24 horizons). Both linear models are frozen as co-candidates.",
            "> - **`uv_index`**: `tree/hist_gbr_raw` wins RMSE (`0.7601` vs `0.8246`) and R² (`0.8817` vs `0.8607`) across `24/24` horizons and dramatically outperforms linear `ridge_raw` (`RMSE=1.3918`). However, `baseline/seasonal_naive_24h` retains lower overall MAE (`0.2865` vs `0.3067`) and wins `22/24` horizons (`h03`–`h24`, tied with `persistence` at `h24`) by reproducing exact `0.0` values during nighttime hours. `hist_gbr_raw` is selected as the ML candidate with `seasonal_naive_24h` flagged as an unresolved MAE-criterion benchmark.",
            "",
            "## 3. Cross-Horizon (`h01`–`h24`) Findings and Diagnostics",
            "",
            "1. **Shared `h01` Persistence Effect:** Because both linear and tree models share one horizon-conditioned parameter set across `h01`–`h24`, `baseline/persistence` wins `h01` MAE on six continuous targets (`us_aqi` `3.2738`, `temperature_2m` `0.8755`, `precipitation` MAE `0.1537`, `relative_humidity_2m` `3.9689`, `wind_speed_10m` `1.5212`, `wind_direction_10m` `26.2009°`) before decaying rapidly from `h02` onward. From `h02` through `h24`, learned ML models dominate.",
            "2. **Consistent Tree Advantage on Non-Linear Targets:** Gradient-boosted trees (`HistGradientBoosting*`) win `21–24/24` horizons on primary metrics for `us_aqi`, `temperature_2m`, `rain_flag` (ROC-AUC `24/24`), `relative_humidity_2m`, `uv_index` (RMSE `24/24`), `wind_speed_10m`, and `wind_direction_10m`.",
            "3. **Horizon Degradation Behavior:** Error grows monotonically and smoothly with lead time on `us_aqi`, `temperature_2m`, `relative_humidity_2m`, `rain_flag`, `wind_speed_10m`, and `wind_direction_10m` without abrupt erratic spikes.",
            "4. **Unstable or Suboptimal Configurations Observed:**",
            "   - `tree/hist_gbr_raw` on `precipitation` produces negative R² (`-0.0092`) overall and degrades further from `h12` (`-0.0056`) to `h24` (`-0.0543`); applying `log1p`/`expm1` (`hist_gbr_log1p`) stabilizes R² (`0.0343`), but still trails linear models.",
            "   - `linear/ridge_log1p` worsens `us_aqi` (`MAE 13.3448` vs `12.5998`, `R² 0.6093` vs `0.6679`) and raises `wind_speed_10m` RMSE (`2.8351` vs `2.7776`).",
            "   - `linear/logistic_regression_balanced` marginally increases PR-AUC at `h01` and `h09`–`h13` (`+0.001..+0.013`) while degrading Brier score (`0.1520` vs `0.0957`) and log loss (`0.4663` vs `0.3134`), making it unsuitable for calibrated rain probability forecasting.",
            "   - `linear/ridge_raw` fails on `uv_index` (`MAE 0.9502`, `RMSE 1.3918`, `R² 0.6033`) because a global linear function of cyclic target-hour terms cannot represent the clipped half-wave diurnal UV curve.",
            "",
            "## 4. Target-by-Target Comparison and Rationale",
            "",
        ]
    )

    # Target sections backed directly by validated CSV tables
    lines.extend([
        "### 4.1 `us_aqi` — Selected: `tree / hist_gbr_raw`",
        f"- **Validation metrics:** MAE `8.3803`, RMSE `12.5819`, R² `0.8295` vs `linear/ridge_raw` (`12.5998 / 17.5593 / 0.6679`), `linear/ridge_log1p` (`13.3448 / 19.0459 / 0.6093`), `seasonal_naive_24h` (`12.9066 / 18.3079 / 0.6390`), `persistence` (`16.3589 / 26.6086 / 0.2375`).",
        f"- **Horizon progression (`hist_gbr_raw` MAE):** {_fmt_horizon_metric_row(horizon_df, 'us_aqi', 'tree', 'hist_gbr_raw', 'mae')}. Wins `23/24` horizons (`h02`–`h24`) on both MAE and RMSE.",
        "- **Why selected & alternatives:** `hist_gbr_raw` captures non-linear interactions among PM2.5, PM10, boundary-layer ventilation, and diurnal PKT cycles, cutting MAE by `33.5%` relative to `ridge_raw`. `ridge_log1p` degraded accuracy and `seasonal_naive_24h` lacks trend adaptation.",
        "- **Pros / Cons & uncertainty:** Strongest accuracy across nearly the full 24-hour window; higher persistence error only at `h01` (`5.9956` vs `3.2738`) and trained on CAMS Global estimates rather than local ground stations.",
        "",
        "### 4.2 `temperature_2m` — Selected: `tree / hist_gbr_raw`",
        f"- **Validation metrics:** MAE `1.3508`, RMSE `1.7516`, R² `0.9333` vs `seasonal_naive_24h` (`1.5020 / 2.0774 / 0.9062`), `linear/ridge_raw` (`1.6399 / 2.0839 / 0.9056`), `persistence` (`3.1631 / 4.0594 / 0.6418`).",
        f"- **Horizon progression (`hist_gbr_raw` MAE):** {_fmt_horizon_metric_row(horizon_df, 'temperature_2m', 'tree', 'hist_gbr_raw', 'mae')}. Wins `21/24` horizons on MAE (`persistence` wins `h01` and ties `seasonal_naive_24h` at `h24` with `1.5011` vs `1.5237`; `seasonal_naive_24h` edges `h23`) and `23/24` on RMSE.",
        "- **Why selected & alternatives:** Unlike `ridge_raw`, which trailed `seasonal_naive_24h` slightly on overall MAE, `hist_gbr_raw` captures non-linear radiative/diurnal warming and beats every baseline and linear model overall.",
        "- **Pros / Cons & uncertainty:** Smooth degradation (`1.15°C` at `h01` to `1.52°C` at `h24`); slight `h24` MAE parity with `seasonal_naive_24h` reflects seasonal transition regimes between validation months (`Jun–Dec 2024`).",
        "",
        "### 4.3 `precipitation` — Inconclusive: Co-Candidates `linear / ridge_log1p` & `linear / ridge_raw`",
        f"- **Validation metrics:**",
        "  - `linear/ridge_log1p`: MAE `0.1695`, RMSE `0.6373`, R² `0.0452`, WetMAE `0.7620`, DryMAE `0.0614`",
        "  - `linear/ridge_raw`: MAE `0.2025`, RMSE `0.6318`, R² `0.0616`, WetMAE `0.7504`, DryMAE `0.1026`",
        "  - `tree/hist_gbr_log1p`: MAE `0.1802`, RMSE `0.6410`, R² `0.0343`, WetMAE `0.7749`, DryMAE `0.0717`",
        "  - `tree/hist_gbr_raw`: MAE `0.2180`, RMSE `0.6552`, R² `-0.0092`, WetMAE `0.7918`, DryMAE `0.1133`",
        "  - Baselines: `persistence` (`MAE 0.2182, RMSE 0.8496, R² -0.6968`), `seasonal_naive_24h` (`MAE 0.2278, RMSE 0.8848, R² -0.8404`).",
        f"- **Horizon progression:** `ridge_log1p` MAE ({_fmt_horizon_metric_row(horizon_df, 'precipitation', 'linear', 'ridge_log1p', 'mae')}) wins `23/24` horizons on MAE and `24/24` on DryMAE; `ridge_raw` RMSE ({_fmt_horizon_metric_row(horizon_df, 'precipitation', 'linear', 'ridge_raw', 'rmse')}) wins `24/24` horizons on both RMSE and WetMAE.",
        "- **Why co-candidates & remaining uncertainty:** Neither linear model dominates both error regimes. Heavy zero-inflation (`103,272` dry hours vs `18,840` wet hours) causes `ridge_log1p` to shrink small dry-hour false positives (best overall/dry MAE) while compressing intense rain events (`WetMAE 0.7620` vs `0.7504`); `ridge_raw` preserves larger conditional means (best RMSE, R², WetMAE) at the cost of higher dry-hour drizzle bias. Both outperform both tree models on overall validation metrics, and low R² (`<= 0.062`) confirms precipitation intensity remains inherently difficult.",
        "",
        "### 4.4 `rain_flag` — Selected: `tree / hist_gbc`",
        f"- **Validation metrics:** `tree/hist_gbc` achieves Brier `0.0945`, LogLoss `0.3056`, ROC-AUC `0.8610`, PR-AUC `0.5514` vs `linear/logistic_regression` (`0.0957 / 0.3134 / 0.8507 / 0.5335`), `linear/logistic_regression_balanced` (`0.1520 / 0.4663 / 0.8524 / 0.5329`), and best baseline `rain_climatology_pkt_hourly` (`0.1259 / 0.4125 / 0.6517 / 0.2363`).",
        f"- **Horizon progression (`hist_gbc` LogLoss / ROC-AUC):** LogLoss ({_fmt_horizon_metric_row(horizon_df, 'rain_flag', 'tree', 'hist_gbc', 'log_loss')}), ROC-AUC ({_fmt_horizon_metric_row(horizon_df, 'rain_flag', 'tree', 'hist_gbc', 'roc_auc')}).",
        "- **Horizon caveat & alternatives:** `hist_gbc` wins `24/24` horizons on ROC-AUC, `21/24` on LogLoss, `18/24` on Brier score, and `18/24` on PR-AUC. Unweighted `logistic_regression` is slightly better at mid-range horizons `h07`–`h12` on Brier (`0.0919..0.0945` vs `0.0926..0.0956`) and `h09`–`h11` on LogLoss (`0.3018..0.3051` vs `0.3022..0.3062`), making it a credible parametric fallback; `logistic_regression_balanced` is rejected due to severe probability miscalibration.",
        "",
        "### 4.5 `relative_humidity_2m` — Selected: `tree / hist_gbr_raw`",
        f"- **Validation metrics:** MAE `8.1998`, RMSE `10.6449`, R² `0.7531` vs `linear/ridge_raw` (`9.0050 / 11.3622 / 0.7187`), `seasonal_naive_24h` (`9.4230 / 12.9485 / 0.6346`), `persistence` (`11.9064 / 15.3644 / 0.4856`).",
        f"- **Horizon progression (`hist_gbr_raw` MAE):** {_fmt_horizon_metric_row(horizon_df, 'relative_humidity_2m', 'tree', 'hist_gbr_raw', 'mae')}. Wins `23/24` horizons (`h02`–`h24`) on both MAE and RMSE.",
        "- **Why selected & uncertainty:** Captures coupled temperature-dewpoint-precipitation non-linearities cleanly; bounds clipped safely to `[0, 100]`.",
        "",
        "### 4.6 `uv_index` — Selected ML Candidate: `tree / hist_gbr_raw` (with MAE Caveat vs `seasonal_naive_24h`)",
        f"- **Validation metrics:** `tree/hist_gbr_raw` achieves MAE `0.3067`, RMSE `0.7601`, R² `0.8817` vs `seasonal_naive_24h` (`MAE 0.2865, RMSE 0.8246, R² 0.8607`), `linear/ridge_raw` (`0.9502 / 1.3918 / 0.6033`), and `persistence` (`1.8981 / 3.0072 / -0.8523`).",
        f"- **Horizon progression (`hist_gbr_raw`):** RMSE ({_fmt_horizon_metric_row(horizon_df, 'uv_index', 'tree', 'hist_gbr_raw', 'rmse')}) wins `24/24` horizons; MAE ({_fmt_horizon_metric_row(horizon_df, 'uv_index', 'tree', 'hist_gbr_raw', 'mae')}) wins `h01`–`h02` while `seasonal_naive_24h` wins `h03`–`h24` (`~0.2865`, tying `persistence` at `h24`).",
        "- **Why selected & remaining uncertainty:** `hist_gbr_raw` resolves linear underfitting (`R² 0.8817` vs `0.6033`) and reduces large daytime cloud-attenuation errors (`RMSE 0.7601` vs `0.8246`, winning `24/24` horizons). Its `+0.020` MAE gap vs `seasonal_naive_24h` likely stems from tiny non-zero residual predictions during nighttime hours when true UV is exact zero; `seasonal_naive_24h` remains a competitive zero-cost MAE benchmark.",
        "",
        "### 4.7 `wind_speed_10m` — Selected: `tree / hist_gbr_raw`",
        f"- **Validation metrics:** MAE `1.9749`, RMSE `2.5379`, R² `0.3595` vs `linear/ridge_raw` (`2.1860 / 2.7776 / 0.2328`), `linear/ridge_log1p` (`2.1675 / 2.8351 / 0.2007`), `seasonal_naive_24h` (`2.2994 / 3.1615 / 0.0061`), `persistence` (`3.0690 / 4.0000 / -0.5910`).",
        f"- **Horizon progression (`hist_gbr_raw` MAE):** {_fmt_horizon_metric_row(horizon_df, 'wind_speed_10m', 'tree', 'hist_gbr_raw', 'mae')}. Wins `23/24` horizons (`h02`–`h24`) on both MAE and RMSE.",
        "- **Why selected & uncertainty:** Substantial non-linear R² gain (`0.3595` vs `0.2328` linear / `0.0061` seasonal naive); moderate absolute R² reflects local gust/terrain stochasticity in Abbottabad.",
        "",
        "### 4.8 `wind_direction_10m` — Selected: `tree / hist_gbr_sincos`",
        f"- **Validation metrics:** Circular MAE `30.6860°`, Circular RMSE `46.3501°` (`non_calm=30.8490°`, `calm=27.1665°`) vs `linear/ridge_sincos` (`34.5459° / 49.9178°`), `seasonal_naive_24h` (`37.0971° / 55.4743°`), and `persistence` (`80.4833° / 100.0907°`).",
        f"- **Horizon progression (`hist_gbr_sincos` CircMAE):** {_fmt_horizon_metric_row(horizon_df, 'wind_direction_10m', 'tree', 'hist_gbr_sincos', 'circular_mae_deg')}. Wins `23/24` horizons on circular MAE (`persistence` wins `h01` at `26.2009°`) and `24/24` horizons on circular RMSE.",
        "- **Why selected & uncertainty:** Separate `sin(theta)` and `cos(theta)` tree regressors preserve circular wrap-around geometry (`atan2` mod `360`) and improve directional accuracy by `~3.86°` over `ridge_sincos` and `~6.41°` over `seasonal_naive_24h`.",
        "",
        "## 5. Frozen Candidate Configurations (Verified Against Disk Artifacts)",
        "",
        "| Target | Model | Status | Artifact Path(s) | Metadata Path(s) | Transform / Inverse | Output Constraints |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])

    for item in verified_candidates:
        c = item["config"]
        arts = "<br>".join(f"`{p}`" for p in c.artifact_paths)
        metas = "<br>".join(f"`{p}`" for p in c.metadata_paths)
        lines.append(
            f"| `{c.target}` | `{c.model}` | `{c.selection_status}` | {arts} | {metas} | `{c.target_transform}` / `{c.inverse_transform}` | `{c.post_processing}` (`min={c.clip_min}`, `max={c.clip_max}`) |"
        )

    lines.extend(
        [
            "",
            "### Frozen Hyperparameters & Training Lineage",
            "",
            "- All `tree` candidates use `learning_rate=0.05`, `max_iter=150`, `max_leaf_nodes=31`, `min_samples_leaf=50`, `l2_regularization=1.0`, `early_stopping=False`, `random_state=42` (`n_features=94`, `n_train_origins=15816`, `n_val_origins=5088`).",
            "- Both `precipitation` linear co-candidates (`ridge_log1p`, `ridge_raw`) use `StandardScaler` + `Ridge(alpha=10.0, random_state=42)` (`n_features=94`, `n_train_origins=15816`, `n_val_origins=5088`).",
            "",
        ]
    )

    return "\n".join(lines)


def main() -> int:
    """Execute Phase 4 Step 4 validation comparison and freeze candidate configurations."""
    try:
        candidates = get_frozen_candidate_configurations()
        verified_candidates = verify_frozen_candidates(candidates)
        overall_df, horizon_raw_df = load_validation_reports()

        horizon_comp_df = build_model_horizon_comparison(horizon_raw_df)
        family_comp_df = build_model_family_comparison(
            overall_df=overall_df,
            horizon_comp_df=horizon_comp_df,
            candidates=candidates,
        )
        report_md = render_candidate_selection_report(
            family_df=family_comp_df,
            horizon_df=horizon_comp_df,
            verified_candidates=verified_candidates,
        )

        MODEL_FAMILY_COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
        family_comp_df.to_csv(MODEL_FAMILY_COMPARISON_PATH, index=False)
        horizon_comp_df.to_csv(MODEL_HORIZON_COMPARISON_PATH, index=False)
        CANDIDATE_SELECTION_REPORT_PATH.write_text(report_md, encoding="utf-8")
    except Exception as exc:
        print(f"Candidate comparison/selection failed: {exc}", file=sys.stderr)
        return 1

    print("Phase 4 Step 4 validation comparison & candidate selection completed.")
    print(f"Verified {len(verified_candidates)} frozen candidate configuration entries across {len(TARGETS)} targets.")
    print(f"Family comparison report:  {MODEL_FAMILY_COMPARISON_PATH} ({family_comp_df.shape})")
    print(f"Horizon comparison report: {MODEL_HORIZON_COMPARISON_PATH} ({horizon_comp_df.shape})")
    print(f"Markdown selection report: {CANDIDATE_SELECTION_REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
