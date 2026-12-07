"""Write pipeline metrics into README between two marker lines.

The figures in the result document are generated, never typed. A document updated by
hand drifts from the code on the next run, and the drift is invisible because the stale
number looks exactly as plausible as the current one. A script that replaces the block
between two markers removes that possibility.

Scalar metrics come from MLflow, the record of what actually ran; each figure is taken
from the latest run of its name, and the run ids are printed so any number traces back.
The decile and fairness tables are grouped results, written by the pipeline as Parquet
rather than logged as metrics, so they are read from those files. Every AUC carries its
confidence interval, because an AUC without one invites a comparison the interval would
have refused.
"""

from __future__ import annotations

import logging
import math
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import mlflow
import polars as pl

from hcr.config import (
    FEATURE_VERSION,
    CostConfig,
    load_cost_config,
    mlflow_experiment_name,
    mlflow_tracking_uri,
)
from hcr.evaluation.confidence import AUC_DECIMAL_PLACES
from hcr.paths import decile_table_path, fairness_results_path, project_root

logger = logging.getLogger(__name__)

MARKER_BEGIN: Final = "<!-- BEGIN GENERATED METRICS -->"
MARKER_END: Final = "<!-- END GENERATED METRICS -->"
README_NAME: Final = "README.md"
RELIABILITY_FIGURE: Final = "reports/figures/holdout_reliability_v1_full.png"
REPORTED_CONFIGURATION: Final = "full"
CONFIGURATIONS: Final = ("full", "no_ext_source")
PERCENT: Final = 100

MODEL_SEQUENCE: Final = (
    ("0", "constant_rate", "Constant base rate", "auc", "0.500"),
    ("1", "logistic_ext_source_only", "Logistic, EXT_SOURCE only", "auc", "~0.70"),
    ("2", "logistic_application_and_ratios", "Logistic, application + ratios", "auc", "~0.74"),
    ("3", "lightgbm_full", "LightGBM, all features", "oof_auc", "0.78-0.79"),
    ("4", "lightgbm_no_ext_source", "LightGBM without EXT_SOURCE", "oof_auc", "~0.74"),
)
ABLATION_RUN: Final = "lightgbm_feature_ablation"
ABLATION_AUC_PREFIX: Final = "auc_without_"
ABLATION_DELTA_PREFIX: Final = "auc_delta_"

LIMITATIONS: Final = (
    "**No absolute dates.** Every time field is a day offset from the application, so "
    "there is no calendar trend, no vintage and no time-based validation. SK_ID_CURR is "
    "not guaranteed to follow application order, so it cannot stand in for time; "
    "validation is stratified 5-fold cross-validation plus a 20% holdout.",
    "**The probability is not a Basel PD.** The label thresholds X and Y are unpublished, "
    "so the calibrated probability is the probability of this dataset's event and does "
    "not convert into realised loss.",
    "**application_test has no label.** Every measurement rests on the holdout carved "
    "from application_train before any feature was computed.",
)


@dataclass(frozen=True)
class ReportPayload:
    """Everything the generated block contains.

    Attributes:
        metrics: Latest MLflow metrics by run name.
        run_ids: MLflow run id by run name, printed for provenance.
        deciles: Out-of-fold decile table of the reported configuration.
        fairness: Holdout fairness measurements by gender and age band.
        cost: The assumed cost structure behind the threshold.
    """

    metrics: dict[str, dict[str, float]]
    run_ids: dict[str, str]
    deciles: pl.DataFrame
    fairness: pl.DataFrame
    cost: CostConfig


def required_run_names() -> tuple[str, ...]:
    """Return every MLflow run name the report reads."""
    return (
        *(name for _, name, _, _, _ in MODEL_SEQUENCE),
        *(f"holdout_{configuration}" for configuration in CONFIGURATIONS),
        *(f"isotonic_calibration_{configuration}" for configuration in CONFIGURATIONS),
        f"cost_threshold_{REPORTED_CONFIGURATION}",
        ABLATION_RUN,
    )


def latest_run(experiment_name: str, run_name: str) -> tuple[str, dict[str, float]]:
    """Return the id and metrics of the most recent run with this name.

    Raises:
        ValueError: If no run of that name exists, so the report never shows a blank.
    """
    runs = mlflow.search_runs(
        experiment_names=[experiment_name],
        filter_string=f"attributes.run_name = '{run_name}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
        output_format="list",
    )
    if not runs:
        raise ValueError(f"MLflow experiment {experiment_name} has no run named {run_name}")
    return runs[0].info.run_id, dict(runs[0].data.metrics)


def read_metrics_from_mlflow(
    experiment_name: str,
) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    """Collect the latest metrics of every required run.

    Returns:
        Metrics by run name and run id by run name.
    """
    mlflow.set_tracking_uri(mlflow_tracking_uri())
    metrics: dict[str, dict[str, float]] = {}
    run_ids: dict[str, str] = {}
    for run_name in required_run_names():
        run_ids[run_name], metrics[run_name] = latest_run(experiment_name, run_name)
    return metrics, run_ids


def metric(payload: ReportPayload, run_name: str, name: str) -> float:
    """Return one metric, naming the run and metric when it is absent.

    Raises:
        ValueError: If the run did not log the metric.
    """
    values = payload.metrics[run_name]
    if name not in values:
        raise ValueError(f"MLflow run {run_name} has no metric {name}")
    return values[name]


def format_auc(auc: float, lower: float, upper: float) -> str:
    """Format an AUC with its 95% interval, three decimals throughout."""
    places = AUC_DECIMAL_PLACES
    return f"{auc:.{places}f} (95% CI {lower:.{places}f} to {upper:.{places}f})"


def _auc_from(payload: ReportPayload, run_name: str, prefix: str) -> str:
    return format_auc(
        metric(payload, run_name, prefix),
        metric(payload, run_name, f"{prefix}_ci_lower"),
        metric(payload, run_name, f"{prefix}_ci_upper"),
    )


def _percent(value: float) -> str:
    return f"{value * PERCENT:.1f}%"


def _table(header: tuple[str, ...], rows: Sequence[tuple[str, ...]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def render_model_sequence_table(payload: ReportPayload) -> str:
    """Render the five-row model sequence, each AUC with its interval and expected range."""
    rows = [
        (step, label, _auc_from(payload, run_name, prefix), expected)
        for step, run_name, label, prefix, expected in MODEL_SEQUENCE
    ]
    return "### Model sequence (5-fold CV on training rows)\n\n" + _table(
        ("Step", "Model", "AUC", "Expected"), rows
    )


def render_holdout_section(payload: ReportPayload) -> str:
    """Render the single holdout read for both configurations."""
    rows = []
    for configuration in CONFIGURATIONS:
        run_name = f"holdout_{configuration}"
        rows.append(
            (
                configuration,
                _auc_from(payload, run_name, "auc"),
                f"{metric(payload, run_name, 'pr_auc'):.3f}",
                f"{metric(payload, run_name, 'brier'):.4f}",
                f"{metric(payload, run_name, 'cv_auc'):.3f}",
                f"{metric(payload, run_name, 'cv_holdout_gap'):+.3f}",
            )
        )
    header = ("Configuration", "Holdout AUC", "PR-AUC", "Brier", "CV AUC", "CV minus holdout")
    return "### Holdout acceptance (read once)\n\n" + _table(header, rows)


def render_calibration_and_threshold(payload: ReportPayload) -> str:
    """Render calibration, the cost threshold and its stated cost assumption."""
    calibration = [
        f"`{configuration}` "
        f"{metric(payload, f'isotonic_calibration_{configuration}', 'brier_before'):.4f} to "
        f"{metric(payload, f'isotonic_calibration_{configuration}', 'brier_after'):.4f}"
        for configuration in CONFIGURATIONS
    ]
    threshold_run = f"cost_threshold_{REPORTED_CONFIGURATION}"
    calibration_run = f"isotonic_calibration_{REPORTED_CONFIGURATION}"
    return "\n".join(
        (
            "### Calibration and decision threshold",
            "",
            f"- Isotonic calibration lowers the Brier score: {'; '.join(calibration)}. "
            "AUC is unchanged by design, so it is not used to judge calibration. "
            f"Reliability diagram: [{RELIABILITY_FIGURE}]({RELIABILITY_FIGURE}).",
            f"- Threshold {metric(payload, threshold_run, 'selected_threshold'):.3f} "
            f"(`{REPORTED_CONFIGURATION}`, out-of-fold) approves "
            f"{_percent(metric(payload, threshold_run, 'approval_rate'))} of applications; "
            "the default rate among approved is "
            f"{_percent(metric(payload, threshold_run, 'default_rate_approved'))} against "
            f"{_percent(metric(payload, calibration_run, 'observed_rate'))} overall.",
            f"- The cost structure is an **assumption**, not a measurement: a wrongly "
            f"rejected good applicant costs AMT_CREDIT x {payload.cost.profit_margin:.2f} "
            "(margin), a wrongly approved defaulter costs AMT_CREDIT x "
            f"{payload.cost.loss_given_default:.2f} (loss given default).",
        )
    )


def render_decile_table(payload: ReportPayload) -> str:
    """Render the out-of-fold decile table, riskiest decile first."""
    rows = [
        (
            str(row["decile"]),
            f"{row['applications']:,}",
            _percent(row["observed_default_rate"]),
            _percent(row["mean_predicted_probability"]),
        )
        for row in payload.deciles.sort("decile").iter_rows(named=True)
    ]
    header = ("Decile", "Applications", "Observed default rate", "Mean predicted")
    title = f"### Decile table (`{REPORTED_CONFIGURATION}`, out-of-fold)\n\n"
    return title + _table(header, rows)


def _group_auc(row: dict[str, Any]) -> str:
    if row["auc"] is None or math.isnan(row["auc"]):
        return "n/a"
    return format_auc(row["auc"], row["auc_ci_lower"], row["auc_ci_upper"])


def render_fairness_section(payload: ReportPayload) -> str:
    """Render every holdout group, unfavourable rows included, led by calibration gap."""
    rows = [
        (
            str(row["attribute"]),
            str(row["group"]),
            f"{row['rows']:,}",
            f"{row['calibration_gap'] * PERCENT:+.2f} pp",
            _percent(row["approval_rate"]),
            _group_auc(row),
            "" if row["reliable"] else "too small to read",
        )
        for row in payload.fairness.iter_rows(named=True)
    ]
    header = ("Attribute", "Group", "n", "Calibration gap", "Approval", "AUC", "Note")
    note = (
        "Calibration gap is mean predicted minus observed default rate; positive means "
        "the group is priced as riskier than it is. Measured and published, not corrected."
    )
    return f"### Fairness on holdout\n\n{note}\n\n" + _table(header, rows)


def render_ablation_section(payload: ReportPayload) -> str:
    """Render the leave-one-out test for the five strongest features."""
    values = payload.metrics[ABLATION_RUN]
    features = sorted(
        name.removeprefix(ABLATION_AUC_PREFIX)
        for name in values
        if name.startswith(ABLATION_AUC_PREFIX)
    )
    rows = [
        (
            f"`{feature}`",
            f"{metric(payload, ABLATION_RUN, ABLATION_AUC_PREFIX + feature):.4f}",
            f"{metric(payload, ABLATION_RUN, ABLATION_DELTA_PREFIX + feature):+.4f}",
        )
        for feature in features
    ]
    title = "### Leave-one-out ablation (CV AUC without the feature)\n\n"
    return title + _table(("Removed feature", "AUC without", "AUC drop"), rows)


def render_limitations_section() -> str:
    """Render the three data limitations, unconditionally and in full."""
    return "### Limitations\n\n" + "\n".join(f"- {item}" for item in LIMITATIONS)


def render_provenance(payload: ReportPayload) -> str:
    """List the MLflow run id behind each group of figures."""
    runs = ", ".join(f"`{name}` {run_id[:8]}" for name, run_id in payload.run_ids.items())
    return f"Generated by `make readme` from MLflow runs: {runs}."


def render_report(payload: ReportPayload) -> str:
    """Render the full generated block."""
    sections = (
        render_model_sequence_table(payload),
        render_holdout_section(payload),
        render_calibration_and_threshold(payload),
        render_decile_table(payload),
        render_fairness_section(payload),
        render_ablation_section(payload),
        render_limitations_section(),
        render_provenance(payload),
    )
    return "\n\n".join(sections)


def replace_marked_block(document: Path, content: str) -> Path:
    """Replace the content between the two markers, keeping every other byte.

    Writes through a temporary file and a rename, so an interrupted run never leaves a
    truncated README.

    Raises:
        ValueError: If either marker is absent, repeated, or out of order; appending a
            block instead would duplicate the metrics on every run.
    """
    text = document.read_bytes().decode("utf-8")
    if text.count(MARKER_BEGIN) != 1 or text.count(MARKER_END) != 1:
        raise ValueError(f"{document} must contain each marker exactly once")
    begin = text.index(MARKER_BEGIN) + len(MARKER_BEGIN)
    end = text.index(MARKER_END)
    if end < begin:
        raise ValueError(f"{document} has the end marker before the begin marker")
    newline = "\r\n" if "\r\n" in text else "\n"
    block = newline + content.replace("\n", newline) + newline
    updated = text[:begin] + block + text[end:]
    handle, temporary = tempfile.mkstemp(dir=document.parent, suffix=".tmp")
    with os.fdopen(handle, "wb") as stream:
        stream.write(updated.encode("utf-8"))
    Path(temporary).replace(document)
    return document


def run() -> Path:
    """Read every figure, render the block and write it into README."""
    experiment = mlflow_experiment_name()
    metrics, run_ids = read_metrics_from_mlflow(experiment)
    payload = ReportPayload(
        metrics=metrics,
        run_ids=run_ids,
        deciles=pl.read_parquet(decile_table_path(FEATURE_VERSION, REPORTED_CONFIGURATION)),
        fairness=pl.read_parquet(fairness_results_path()),
        cost=load_cost_config(),
    )
    destination = replace_marked_block(project_root() / README_NAME, render_report(payload))
    logger.info("Wrote metrics from %s MLflow runs into %s", len(run_ids), destination)
    return destination


def main() -> None:
    """Entry point for `python -m reports.readme_fill`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run()


if __name__ == "__main__":
    main()
