"""Model result tables for the dashboard: metrics, threshold curve and local reasons.

These are the stage B tables of DASHBOARD_PLAN.md (B3, B5, B7). Each is computed here,
in Python, because DAX cannot produce confidence intervals, and because a threshold
curve precomputed per threshold keeps the what-if measures to sums and products.

Holdout outcomes are read for reporting only, after the model, calibrator and threshold
were frozen and the single acceptance read of Task 11 was logged. Nothing computed here
feeds back into a model decision; the same TARGET column already sits in
Fact_Application for the dashboard's holdout pages.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Final

import numpy as np
import pandas as pd
import polars as pl

from hcr.config import (
    EXPECTED_HOLDOUT_ROWS,
    FEATURE_CONFIGURATION,
    FEATURE_VERSION,
    ID_COLUMN,
    LABEL_COLUMN,
)
from hcr.config.rules import FEATURE_PREFIXES
from hcr.evaluation.holdout_report import select_holdout_rows
from hcr.features.build import CONFIGURATIONS
from hcr.modeling.calibrate import CALIBRATED_PROBABILITY_COLUMN
from hcr.modeling.frozen import FrozenModel, latest_training_run, load_frozen_model
from hcr.modeling.training_log import (
    METRIC_OOF_AUC,
    METRIC_OOF_AUC_CI_LOWER,
    METRIC_OOF_AUC_CI_UPPER,
    METRIC_OOF_PR_AUC,
)
from hcr.paths import (
    calibrated_oof_path,
    calibration_result_path,
    ensure_parent,
    features_path,
    holdout_ids_path,
    holdout_results_path,
    manifest_path,
    model_metrics_path,
    scored_applications_path,
    shap_global_path,
    shap_global_report_path,
    shap_local_path,
    silver_path,
    threshold_report_path,
)
from hcr.serving.dimensions import THRESHOLD_PERCENT_MAX, THRESHOLD_PERCENT_MIN, THRESHOLD_SCALE
from hcr.split.make_holdout import load_holdout_ids

if TYPE_CHECKING:
    from pathlib import Path

    import numpy.typing as npt

logger = logging.getLogger(__name__)

CV_DATASET: Final = "CV"
OOF_DATASET: Final = "OOF"
HOLDOUT_DATASET: Final = "Holdout"
CREDIT_COLUMN: Final = "AMT_CREDIT"
TOP_REASONS: Final = 3
FEATURE_VALUE_DECIMALS: Final = 4
EXPLAINED_CONFIGURATION: Final = "no_ext_source"
APPLICATION_PREFIX: Final = "APP"
PROTECTED_SOURCE_COLUMNS: Final = ("CODE_GENDER", "DAYS_BIRTH", "AGE_YEARS")
METRIC_SCHEMA: Final = pl.Schema(
    {
        "Model_Version": pl.String,
        "Dataset": pl.String,
        "Metric": pl.String,
        "Value": pl.Float64,
        "CI_Low": pl.Float64,
        "CI_High": pl.Float64,
    }
)


def ks_statistic(probabilities: npt.NDArray[np.float64], labels: npt.NDArray[np.int64]) -> float:
    """Return the Kolmogorov-Smirnov distance between defaulter and repayer scores.

    Raises:
        ValueError: If either class is absent.
    """
    positives = np.sort(probabilities[labels == 1])
    negatives = np.sort(probabilities[labels == 0])
    if positives.size == 0 or negatives.size == 0:
        raise ValueError("KS needs both defaulters and repayers")
    grid = np.unique(probabilities)
    positive_cdf = np.searchsorted(positives, grid, side="right") / positives.size
    negative_cdf = np.searchsorted(negatives, grid, side="right") / negatives.size
    return float(np.max(np.abs(negative_cdf - positive_cdf)))


def metric_row(
    model_version: str,
    dataset: str,
    metric: str,
    value: float,
    interval: tuple[float, float] | None = None,
) -> dict[str, object]:
    """Return one Fact_ModelMetrics row; metrics without an interval leave it null."""
    low, high = interval if interval is not None else (None, None)
    return {
        "Model_Version": model_version,
        "Dataset": dataset,
        "Metric": metric,
        "Value": value,
        "CI_Low": low,
        "CI_High": high,
    }


def threshold_curve(
    probabilities: npt.NDArray[np.float64],
    labels: npt.NDArray[np.int64],
    credit: npt.NDArray[np.float64],
    thresholds: npt.NDArray[np.float64],
) -> pl.DataFrame:
    """Return approval counts and the two cost bases at each threshold.

    An application is approved when its probability is below the threshold, the same
    rule as the cost-based threshold of Task 10. The dashboard multiplies the two
    credit sums by its what-if loss-given-default and margin.
    """
    is_default = labels == 1
    rows = []
    for threshold in thresholds:
        is_approved = probabilities < threshold
        rows.append(
            {
                "Threshold": float(threshold),
                "TotalCount": int(labels.size),
                "ApprovedCount": int(is_approved.sum()),
                "ApprovedDefaultCount": int((is_approved & is_default).sum()),
                "ApprovedDefaultCredit": float(credit[is_approved & is_default].sum()),
                "RejectedRepaidCredit": float(credit[~is_approved & ~is_default].sum()),
            }
        )
    return pl.DataFrame(rows)


def dashboard_thresholds() -> npt.NDArray[np.float64]:
    """Return the thresholds of Dim_Threshold, 0.01 to 0.60 in steps of 0.01."""
    percents = np.arange(THRESHOLD_PERCENT_MIN, THRESHOLD_PERCENT_MAX + 1)
    return np.round(percents / THRESHOLD_SCALE, 2)


def protected_feature_columns(manifest_columns: list[dict[str, str]]) -> frozenset[str]:
    """Return every feature traced to gender or age, which must never be shown as a reason."""
    return frozenset(
        entry["name"]
        for entry in manifest_columns
        if any(source in entry["source_column"] for source in PROTECTED_SOURCE_COLUMNS)
    )


def format_feature_value(value: object) -> str | None:
    """Return a feature value as short display text, or None when it is missing.

    Numbers keep at most FEATURE_VALUE_DECIMALS decimals and a thousands separator,
    so a ratio reads 0.2415 rather than 0.24152631578947367. A missing value stays
    None, because the absence itself is the reason the dashboard shows.
    """
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float | np.floating):
        if np.isnan(value):
            return None
        return f"{value:,.{FEATURE_VALUE_DECIMALS}f}".rstrip("0").rstrip(".")
    return str(value)


def local_reasons(
    model: FrozenModel, features: pl.DataFrame, excluded: frozenset[str], top_n: int
) -> pl.DataFrame:
    """Return the top risk-increasing SHAP contributions of each application.

    Contributions are on the raw LightGBM log-odds scale, before calibration, which is
    monotone and so keeps the order of reasons. Features traced to gender or age are
    dropped before ranking, so a protected attribute is never presented as a reason.
    """
    prepared = model.prepare(features)
    contributions = np.asarray(
        model.estimator.predict(prepared, pred_contrib=True), dtype=np.float64
    )[:, :-1]
    columns = list(model.artifact.feature_columns)
    allowed = np.array([column not in excluded for column in columns])
    masked = np.where(allowed, contributions, -np.inf)
    order = np.argsort(-masked, axis=1, kind="stable")[:, :top_n]
    identifiers = features.get_column(ID_COLUMN).to_numpy()
    rows = []
    for row_index, feature_indices in enumerate(order):
        for rank, feature_index in enumerate(feature_indices, start=1):
            column = columns[feature_index]
            value = prepared.iloc[row_index, feature_index]
            rows.append(
                {
                    ID_COLUMN: int(identifiers[row_index]),
                    "Rank": rank,
                    "Feature": column,
                    "FeatureValue": format_feature_value(value),
                    "SHAP": float(contributions[row_index, feature_index]),
                }
            )
    return pl.DataFrame(
        rows,
        schema={
            ID_COLUMN: pl.Int64,
            "Rank": pl.Int8,
            "Feature": pl.String,
            "FeatureValue": pl.String,
            "SHAP": pl.Float64,
        },
    )


def source_prefix(feature: str) -> str:
    """Return the source prefix of a feature; raw application columns count as APP."""
    prefix = feature.split("_", 1)[0]
    return prefix if prefix in FEATURE_PREFIXES else APPLICATION_PREFIX


def build_shap_global(shap_global: pl.DataFrame, model_version: str) -> pl.DataFrame:
    """Return Fact_ShapGlobal rows: one per feature, ranked by mean absolute SHAP."""
    ranked = shap_global.sort(["mean_absolute_shap", "column"], descending=[True, False])
    return pl.DataFrame(
        {
            "Model_Version": [model_version] * ranked.height,
            "Feature": ranked.get_column("column"),
            "SourcePrefix": [source_prefix(name) for name in ranked.get_column("column")],
            "Family": ranked.get_column("family"),
            "MeanAbsSHAP": ranked.get_column("mean_absolute_shap"),
            "Rank": pl.int_range(1, ranked.height + 1, eager=True).cast(pl.Int32),
        }
    )


def _cv_metric_rows(configuration: str, model_version: str) -> list[dict[str, object]]:
    _, metrics = latest_training_run(configuration)
    oof = pl.read_parquet(calibrated_oof_path(FEATURE_VERSION, configuration))
    calibration = json.loads(
        calibration_result_path(FEATURE_VERSION, configuration).read_text(encoding="utf-8")
    )
    ks = ks_statistic(
        oof.get_column("oof_probability").to_numpy(),
        oof.get_column(LABEL_COLUMN).cast(pl.Int64).to_numpy(),
    )
    interval = (metrics[METRIC_OOF_AUC_CI_LOWER], metrics[METRIC_OOF_AUC_CI_UPPER])
    return [
        metric_row(model_version, CV_DATASET, "AUC", metrics[METRIC_OOF_AUC], interval),
        metric_row(model_version, CV_DATASET, "PR_AUC", metrics[METRIC_OOF_PR_AUC]),
        metric_row(model_version, CV_DATASET, "Brier", float(calibration["brier_after"])),
        metric_row(model_version, CV_DATASET, "KS", ks),
    ]


def _holdout_metric_rows(
    report: dict[str, object], model_version: str, ks: float
) -> list[dict[str, object]]:
    interval = (float(str(report["auc_ci_lower"])), float(str(report["auc_ci_upper"])))
    return [
        metric_row(model_version, HOLDOUT_DATASET, "AUC", float(str(report["auc"])), interval),
        metric_row(model_version, HOLDOUT_DATASET, "PR_AUC", float(str(report["pr_auc"]))),
        metric_row(model_version, HOLDOUT_DATASET, "Brier", float(str(report["brier"]))),
        metric_row(model_version, HOLDOUT_DATASET, "KS", ks),
    ]


def _holdout_outcomes(holdout_ids: pl.Series) -> pl.DataFrame:
    """Read TARGET and AMT_CREDIT of the holdout rows, sorted by SK_ID_CURR."""
    applications = pl.read_parquet(
        silver_path("application_train"), columns=[ID_COLUMN, LABEL_COLUMN, CREDIT_COLUMN]
    )
    return select_holdout_rows(applications, holdout_ids, EXPECTED_HOLDOUT_ROWS)


def build_model_metrics(
    outcomes: pl.DataFrame, holdout_features: dict[str, pl.DataFrame]
) -> tuple[pl.DataFrame, dict[str, FrozenModel]]:
    """Return Fact_ModelMetrics rows for CV and holdout of both configurations.

    Raises:
        ValueError: If holdout features and outcomes are not aligned row by row.
    """
    reports = {
        str(row["configuration"]): row
        for row in pl.read_parquet(holdout_results_path()).iter_rows(named=True)
    }
    labels = outcomes.get_column(LABEL_COLUMN).cast(pl.Int64).to_numpy()
    rows: list[dict[str, object]] = []
    models = {}
    for configuration in CONFIGURATIONS:
        identifiers = holdout_features[configuration].get_column(ID_COLUMN)
        if not identifiers.equals(outcomes.get_column(ID_COLUMN)):
            raise ValueError(f"Holdout features of {configuration} are not aligned with outcomes")
        model = load_frozen_model(configuration)
        models[configuration] = model
        version = f"{model.model_version}_{configuration}"
        probabilities = model.calibrated_probabilities(holdout_features[configuration])
        rows += _cv_metric_rows(configuration, version)
        rows += _holdout_metric_rows(
            reports[configuration], version, ks_statistic(probabilities, labels)
        )
    return pl.DataFrame(rows, schema=METRIC_SCHEMA), models


def build_threshold_report(outcomes: pl.DataFrame, configuration: str) -> pl.DataFrame:
    """Return Fact_ThresholdCurve rows for the OOF and holdout datasets."""
    thresholds = dashboard_thresholds()
    credit = pl.read_parquet(silver_path("application_train"), columns=[ID_COLUMN, CREDIT_COLUMN])
    oof = (
        pl.read_parquet(calibrated_oof_path(FEATURE_VERSION, configuration))
        .filter(~pl.col("is_calibration_fold"))
        .join(credit, on=ID_COLUMN, how="left", validate="1:1")
    )
    scored = pl.read_parquet(scored_applications_path(FEATURE_VERSION, configuration))
    holdout = outcomes.join(
        scored.select(ID_COLUMN, "PD_Predicted"), on=ID_COLUMN, how="left", validate="1:1"
    )
    if holdout.get_column("PD_Predicted").null_count():
        raise ValueError("Some holdout applications have no prediction")
    frames = []
    for dataset, frame, probability_column in (
        (OOF_DATASET, oof, CALIBRATED_PROBABILITY_COLUMN),
        (HOLDOUT_DATASET, holdout, "PD_Predicted"),
    ):
        curve = threshold_curve(
            frame.get_column(probability_column).to_numpy(),
            frame.get_column(LABEL_COLUMN).cast(pl.Int64).to_numpy(),
            frame.get_column(CREDIT_COLUMN).cast(pl.Float64).to_numpy(),
            thresholds,
        )
        frames.append(curve.with_columns(pl.lit(dataset).alias("Dataset")))
    return pl.concat(frames).with_columns(
        pl.lit(f"{FEATURE_VERSION}_{configuration}").alias("Model_Version")
    )


def _write(frame: pl.DataFrame, destination: Path) -> None:
    frame.write_parquet(ensure_parent(destination), compression="zstd")
    logger.info("Wrote %s rows to %s", frame.height, destination)


def run() -> None:
    """Write the model metrics, threshold curve and local reasons for the mart."""
    holdout_ids = load_holdout_ids(holdout_ids_path())
    outcomes = _holdout_outcomes(holdout_ids)
    holdout_features = {
        configuration: select_holdout_rows(
            pl.read_parquet(features_path(FEATURE_VERSION, configuration)),
            holdout_ids,
            EXPECTED_HOLDOUT_ROWS,
        )
        for configuration in CONFIGURATIONS
    }
    metrics, models = build_model_metrics(outcomes, holdout_features)
    _write(metrics, model_metrics_path())
    _write(build_threshold_report(outcomes, FEATURE_CONFIGURATION), threshold_report_path())
    manifest = json.loads(
        manifest_path(FEATURE_VERSION, FEATURE_CONFIGURATION).read_text(encoding="utf-8")
    )
    reasons = local_reasons(
        models[FEATURE_CONFIGURATION],
        holdout_features[FEATURE_CONFIGURATION],
        protected_feature_columns(manifest["columns"]),
        TOP_REASONS,
    )
    _write(reasons, shap_local_path())
    _write(
        build_shap_global(
            pl.read_parquet(shap_global_path(EXPLAINED_CONFIGURATION)),
            f"{FEATURE_VERSION}_{EXPLAINED_CONFIGURATION}",
        ),
        shap_global_report_path(),
    )


def main() -> None:
    """Entry point for `python -m hcr.serving.model_results`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run()


if __name__ == "__main__":
    main()
