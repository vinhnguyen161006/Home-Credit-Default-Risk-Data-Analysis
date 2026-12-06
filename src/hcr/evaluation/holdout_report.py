"""Open the holdout once, produce the final numbers, and record that it was used.

The holdout keeps its independence only while it informs no decision. After many
experiments a cross-validated score drifts optimistic, because the choices were
themselves selected against it; the holdout is the one estimate not subject to that,
and it stops being so the moment a result from it changes anything.

So this module is deliberately awkward to run twice. It reads the labels through the
single-use guard in split.make_holdout, which records every read and refuses a second
one without --force and a written reason. The mechanism is not security, it is a
speed bump against the thing people actually do: look at the holdout, dislike the
number, adjust something, look again.

Everything this module reports must already be decided elsewhere: the model, the
calibrator and the threshold all come in fixed, as one FrozenModel per configuration.
Nothing here is tuned. Fairness is measured from the same predictions, so one read
covers both. The result document is generated from MLflow by reports.readme_fill.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Final

import mlflow
import numpy as np
import polars as pl

from hcr.config import (
    APPLICATION_TABLE,
    FEATURE_VERSION,
    ID_COLUMN,
    LABEL_COLUMN,
    load_model_config,
    mlflow_experiment_name,
    mlflow_tracking_uri,
)
from hcr.evaluation.confidence import AucInterval, format_auc_with_interval
from hcr.evaluation.fairness import (
    AGE_COLUMN,
    PROTECTED_ATTRIBUTES,
    GroupMeasurement,
    measure_fairness,
    write_fairness_table,
)
from hcr.evaluation.metrics import compute_metrics
from hcr.features.build import CONFIGURATIONS
from hcr.modeling.frozen import FrozenModel, load_frozen_model
from hcr.paths import (
    ensure_parent,
    fairness_results_path,
    features_path,
    frozen_model_path,
    holdout_ids_path,
    holdout_results_path,
    holdout_usage_path,
    silver_path,
)
from hcr.split.make_holdout import (
    EXPECTED_HOLDOUT_ROWS,
    HoldoutReadError,
    load_holdout_ids,
    read_holdout_labels,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import numpy.typing as npt

logger = logging.getLogger(__name__)

PLAUSIBLE_AUC_MIN: Final = 0.74
PLAUSIBLE_AUC_MAX: Final = 0.80
LEAKAGE_ALARM_AUC: Final = 0.85
CV_HOLDOUT_GAP_WARNING: Final = 0.02
FAIRNESS_CONFIGURATION: Final = "full"
HOLDOUT_RUN_PREFIX: Final = "holdout"
TAG_TRAINING_RUN_ID: Final = "training_run_id"
TAG_FORCED_READ: Final = "forced_holdout_read"
GENDER_COLUMN: Final = PROTECTED_ATTRIBUTES[0]
APPLICATION_COLUMNS: Final = (ID_COLUMN, LABEL_COLUMN, GENDER_COLUMN, AGE_COLUMN)
REPORT_METRICS: Final = (
    "auc",
    "auc_ci_lower",
    "auc_ci_upper",
    "pr_auc",
    "brier",
    "cv_auc",
    "cv_holdout_gap",
    "approval_rate",
    "default_rate_approved",
)


class HoldoutLeakageError(Exception):
    """Raised after the results are written when a holdout AUC exceeds LEAKAGE_ALARM_AUC.

    Above that figure the number is a leakage finding to investigate and justify in
    writing, not a result.
    """


@dataclass(frozen=True)
class HoldoutReport:
    """The final acceptance numbers for one configuration.

    Attributes:
        configuration: Feature configuration evaluated.
        rows: Holdout size, expected 61502.
        positives: Realised defaults, expected about 4964.
        auc: Holdout AUC.
        auc_ci_lower: Lower bound of the 95 percent interval.
        auc_ci_upper: Upper bound.
        pr_auc: Holdout PR-AUC.
        brier: Brier score of the calibrated probabilities.
        cv_auc: Cross-validated AUC for comparison.
        cv_holdout_gap: CV minus holdout, the leakage indicator.
        approval_rate: Approval rate at the frozen threshold.
        default_rate_approved: Default rate among the approved, NaN if none approved.
        within_plausible_range: Whether AUC fell in 0.74 to 0.80.
        exceeds_leakage_alarm: Whether AUC exceeded 0.85.
    """

    configuration: str
    rows: int
    positives: int
    auc: float
    auc_ci_lower: float
    auc_ci_upper: float
    pr_auc: float
    brier: float
    cv_auc: float
    cv_holdout_gap: float
    approval_rate: float
    default_rate_approved: float
    within_plausible_range: bool
    exceeds_leakage_alarm: bool


@dataclass(frozen=True)
class HoldoutEvaluation:
    """Everything one holdout read produces.

    Attributes:
        reports: One acceptance report per configuration.
        fairness: The three fairness measures per protected group.
        forced: Whether the read bypassed the single-use guard.
    """

    reports: tuple[HoldoutReport, ...]
    fairness: tuple[GroupMeasurement, ...]
    forced: bool


def summarise_holdout(
    configuration: str,
    probabilities: npt.NDArray[np.float64],
    labels: npt.NDArray[np.int64],
    threshold: float,
    cv_auc: float,
) -> HoldoutReport:
    """Compute the acceptance numbers for one configuration from frozen predictions.

    A CV minus holdout gap above CV_HOLDOUT_GAP_WARNING is the signature of aggregating
    before splitting. It is reported even though step 4 should have prevented it,
    because the gap is the measurement that confirms the prevention worked.
    """
    metrics = compute_metrics(probabilities, labels)
    approved = probabilities < threshold
    report = HoldoutReport(
        configuration=configuration,
        rows=metrics.rows,
        positives=metrics.positives,
        auc=metrics.auc,
        auc_ci_lower=metrics.auc_ci_lower,
        auc_ci_upper=metrics.auc_ci_upper,
        pr_auc=metrics.pr_auc,
        brier=metrics.brier,
        cv_auc=cv_auc,
        cv_holdout_gap=cv_auc - metrics.auc,
        approval_rate=float(approved.mean()),
        default_rate_approved=float(labels[approved].mean()) if approved.any() else np.nan,
        within_plausible_range=PLAUSIBLE_AUC_MIN <= metrics.auc <= PLAUSIBLE_AUC_MAX,
        exceeds_leakage_alarm=metrics.auc > LEAKAGE_ALARM_AUC,
    )
    _log_report_warnings(report)
    return report


def select_holdout_rows(
    matrix: pl.DataFrame, holdout_ids: pl.Series, expected_rows: int
) -> pl.DataFrame:
    """Return the holdout rows of a feature matrix, sorted by SK_ID_CURR.

    Selected by the identifier file written at step 4, never by index, fraction or
    complement: those break silently when the matrix row order changes.

    Raises:
        ValueError: If the selection does not hold exactly expected_rows rows.
    """
    selected = matrix.join(holdout_ids.alias(ID_COLUMN).to_frame(), on=ID_COLUMN, how="semi").sort(
        ID_COLUMN
    )
    if selected.height != expected_rows:
        raise ValueError(f"Holdout selection has {selected.height} rows, expected {expected_rows}")
    return selected


def evaluate_holdout(
    models: Mapping[str, FrozenModel],
    holdout_features: Mapping[str, pl.DataFrame],
    applications: pl.DataFrame,
    holdout_ids: pl.Series,
    usage_path: Path,
    *,
    seed: int,
    force: bool = False,
    reason: str | None = None,
    fairness_configuration: str = FAIRNESS_CONFIGURATION,
) -> HoldoutEvaluation:
    """Score every configuration, then read the holdout labels once and report.

    Scoring runs before the labels are read, so a broken model or matrix fails without
    consuming the single read.

    Args:
        models: Frozen model per configuration.
        holdout_features: Holdout rows per configuration, sorted by SK_ID_CURR.
        applications: Silver rows with SK_ID_CURR, TARGET, CODE_GENDER and AGE_YEARS.
        holdout_ids: Identifier list from step 4.
        usage_path: Holdout usage log.
        seed: Seed for the small-group bootstrap intervals.
        force: Allow a read after an earlier one.
        reason: Required with force, written into the usage log.
        fairness_configuration: Configuration whose predictions the fairness table uses.

    Raises:
        HoldoutReadError: If the holdout was read before and force or reason is missing.
    """
    probabilities = {
        configuration: model.calibrated_probabilities(holdout_features[configuration])
        for configuration, model in models.items()
    }
    labels = read_holdout_labels(applications, holdout_ids, usage_path, force, reason).sort(
        ID_COLUMN
    )
    for configuration, frame in holdout_features.items():
        _assert_aligned(frame.get_column(ID_COLUMN), labels.get_column(ID_COLUMN), configuration)
    label_values = labels.get_column(LABEL_COLUMN).cast(pl.Int64).to_numpy()
    reports = tuple(
        summarise_holdout(
            configuration,
            probabilities[configuration],
            label_values,
            model.threshold,
            model.cv_auc,
        )
        for configuration, model in models.items()
    )
    attributes = labels.select(ID_COLUMN).join(applications, on=ID_COLUMN, how="left")
    fairness = measure_fairness(
        attributes,
        probabilities[fairness_configuration],
        label_values,
        models[fairness_configuration].threshold,
        seed=seed,
    )
    return HoldoutEvaluation(reports=reports, fairness=fairness, forced=force)


def run(force: bool = False, reason: str | None = None) -> HoldoutEvaluation:
    """Evaluate both configurations in one holdout read, then write and log the results.

    Raises:
        HoldoutReadError: If the holdout was read before without force and reason.
        HoldoutLeakageError: If a configuration exceeds LEAKAGE_ALARM_AUC, after writing.
    """
    model_config = load_model_config()
    models = {
        configuration: load_frozen_model(frozen_model_path(FEATURE_VERSION, configuration))
        for configuration in CONFIGURATIONS
    }
    holdout_ids = load_holdout_ids(holdout_ids_path())
    holdout_features = {
        configuration: select_holdout_rows(
            pl.read_parquet(features_path(FEATURE_VERSION, configuration)),
            holdout_ids,
            EXPECTED_HOLDOUT_ROWS,
        )
        for configuration in CONFIGURATIONS
    }
    applications = pl.read_parquet(
        silver_path(APPLICATION_TABLE), columns=list(APPLICATION_COLUMNS)
    )
    evaluation = evaluate_holdout(
        models,
        holdout_features,
        applications,
        holdout_ids,
        holdout_usage_path(),
        seed=model_config.random_seed,
        force=force,
        reason=reason,
    )
    _write_reports(evaluation.reports, holdout_results_path())
    write_fairness_table(evaluation.fairness, fairness_results_path())
    _log_to_mlflow(evaluation, models)
    _raise_on_leakage(evaluation.reports)
    return evaluation


def main() -> None:
    """Entry point for `python -m hcr.evaluation.holdout_report [--force --reason TEXT]`.

    The force flag exists because a legitimate rerun happens, for instance after a bug
    in the metric code; the reason is written to the usage log so the rerun is never
    silent.
    """
    parser = argparse.ArgumentParser(description="Evaluate the frozen models on the holdout.")
    parser.add_argument("--force", action="store_true", help="Read the holdout again.")
    parser.add_argument("--reason", default=None, help="Why the holdout is read again.")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        evaluation = run(force=arguments.force, reason=arguments.reason)
    except (HoldoutReadError, HoldoutLeakageError) as error:
        logger.exception("Holdout evaluation stopped")
        raise SystemExit(1) from error
    for report in evaluation.reports:
        logger.info(
            "%s holdout AUC %s",
            report.configuration,
            _format_auc(report),
        )


def _format_auc(report: HoldoutReport) -> str:
    interval = AucInterval(
        auc=report.auc,
        standard_error=np.nan,
        lower=report.auc_ci_lower,
        upper=report.auc_ci_upper,
        method="hanley_mcneil",
        positives=report.positives,
        negatives=report.rows - report.positives,
    )
    return format_auc_with_interval(interval)


def _assert_aligned(feature_ids: pl.Series, label_ids: pl.Series, configuration: str) -> None:
    if not feature_ids.equals(label_ids, check_names=False):
        raise ValueError(f"{configuration} holdout features are not aligned with the labels")


def _log_report_warnings(report: HoldoutReport) -> None:
    if report.cv_holdout_gap > CV_HOLDOUT_GAP_WARNING:
        logger.warning(
            "%s CV minus holdout AUC gap %.4f exceeds %.4f",
            report.configuration,
            report.cv_holdout_gap,
            CV_HOLDOUT_GAP_WARNING,
        )
    if not report.within_plausible_range:
        logger.warning(
            "%s holdout AUC %.4f is outside %.2f to %.2f and needs a written justification",
            report.configuration,
            report.auc,
            PLAUSIBLE_AUC_MIN,
            PLAUSIBLE_AUC_MAX,
        )


def _write_reports(reports: tuple[HoldoutReport, ...], destination: Path) -> Path:
    pl.DataFrame([asdict(report) for report in reports]).write_parquet(ensure_parent(destination))
    logger.info("Wrote %s holdout reports to %s", len(reports), destination)
    return destination


def _log_to_mlflow(evaluation: HoldoutEvaluation, models: Mapping[str, FrozenModel]) -> None:
    mlflow.set_tracking_uri(mlflow_tracking_uri())
    mlflow.set_experiment(mlflow_experiment_name())
    for report in evaluation.reports:
        with mlflow.start_run(run_name=f"{HOLDOUT_RUN_PREFIX}_{report.configuration}"):
            mlflow.set_tags(
                {
                    TAG_TRAINING_RUN_ID: models[report.configuration].training_run_id,
                    TAG_FORCED_READ: str(evaluation.forced),
                }
            )
            mlflow.log_metrics({name: float(getattr(report, name)) for name in REPORT_METRICS})


def _raise_on_leakage(reports: tuple[HoldoutReport, ...]) -> None:
    alarmed = [report.configuration for report in reports if report.exceeds_leakage_alarm]
    if alarmed:
        raise HoldoutLeakageError(
            f"Holdout AUC above {LEAKAGE_ALARM_AUC} for {alarmed}; investigate before use"
        )


if __name__ == "__main__":
    main()
