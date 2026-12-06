"""Three fairness measurements by gender and age band, computed on the holdout.

The data carries CODE_GENDER and DAYS_BIRTH, and consumer lending is legally
constrained on gender and age discrimination in many markets. All three measures are
mandatory.

    approval rate by group    who is refused more often at the same threshold
    AUC by group              is the model equally accurate across groups
    calibration by group      does predicted PD match the realised rate per group

The third matters most. If the model overstates one group's risk, that group is
systematically priced against while carrying equivalent real risk. That is an
unfairness measurable in numbers rather than argued about, and it is invisible to the
first two measures: a model can approve both groups at the same rate, rank equally
well within each, and still be miscalibrated between them.

Scope stops at measuring and reporting. Bias remediation is out of scope, but the
results are published even when unfavourable. A measurement taken and withheld is
worse than one never taken, because the withholding is itself a finding about the
process.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass
from itertools import combinations
from typing import TYPE_CHECKING, Final

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from hcr.evaluation.confidence import (
    BOOTSTRAP_RESAMPLES,
    AucInterval,
    auc_interval,
    bootstrap_auc_interval,
)
from hcr.evaluation.metrics import calibration_gap
from hcr.paths import ensure_parent
from hcr.serving.dimensions import AGE_BAND_BREAKS, AGE_BANDS, UNKNOWN_LABEL

if TYPE_CHECKING:
    from pathlib import Path

    import numpy.typing as npt

logger = logging.getLogger(__name__)

PROTECTED_ATTRIBUTES: Final = ("CODE_GENDER", "AGE_BAND")
AGE_COLUMN: Final = "AGE_YEARS"
UNKNOWN_GROUP: Final = UNKNOWN_LABEL
MIN_GROUP_SIZE: Final = 500
MIN_GROUP_POSITIVES: Final = 50
GAP_MEASURES: Final = ("approval_rate", "auc", "calibration_gap")


@dataclass(frozen=True)
class GroupMeasurement:
    """All three measures for one group of one attribute.

    Attributes:
        attribute: Protected attribute name.
        group: Group value, or UNKNOWN_GROUP for the null group.
        rows: Applicants in this group.
        positives: Realised defaults among them.
        approval_rate: Share approved at the chosen threshold.
        auc: AUC within this group, NaN when the group holds a single class.
        auc_ci_lower: Lower interval bound.
        auc_ci_upper: Upper bound.
        mean_predicted: Mean predicted probability.
        observed_rate: Realised default rate.
        calibration_gap: Mean predicted minus observed, positive meaning overstated.
        reliable: Whether the group is large enough for the numbers to mean anything.
    """

    attribute: str
    group: str
    rows: int
    positives: int
    approval_rate: float
    auc: float
    auc_ci_lower: float
    auc_ci_upper: float
    mean_predicted: float
    observed_rate: float
    calibration_gap: float
    reliable: bool


def build_age_bands(ages: pl.Series) -> pl.Series:
    """Cut AGE_YEARS into the bands used by Dim_AgeBand.

    The breaks and labels come from serving.dimensions, so the fairness report and the
    dashboard cannot publish two different definitions of the same age group. Nulls go
    to an explicit unknown band, so the group counts reconcile with the holdout rows.
    """
    return (
        ages.cut(list(AGE_BAND_BREAKS), labels=list(AGE_BANDS), left_closed=True)
        .cast(pl.String)
        .fill_null(UNKNOWN_GROUP)
        .alias(PROTECTED_ATTRIBUTES[1])
    )


def measure_group(
    probabilities: npt.NDArray[np.float64],
    labels: npt.NDArray[np.int64],
    threshold: float,
    attribute: str,
    group: str,
    *,
    seed: int,
) -> GroupMeasurement:
    """Compute all three measures for one group.

    A group below MIN_GROUP_SIZE rows or MIN_GROUP_POSITIVES positives is still
    reported, flagged unreliable: suppressing it would hide the group, flagging it keeps
    it visible while warning against over-reading. Small groups take the bootstrap
    interval, where the analytic formula is least trustworthy. A single-class group,
    such as the four XNA gender rows, has no AUC and reports NaN rather than 0.5.
    """
    rows = int(labels.size)
    positives = int(labels.sum())
    reliable = rows >= MIN_GROUP_SIZE and positives >= MIN_GROUP_POSITIVES
    interval = _group_auc_interval(probabilities, labels, reliable=reliable, seed=seed)
    return GroupMeasurement(
        attribute=attribute,
        group=group,
        rows=rows,
        positives=positives,
        approval_rate=float((probabilities < threshold).mean()),
        auc=interval.auc if interval else math.nan,
        auc_ci_lower=interval.lower if interval else math.nan,
        auc_ci_upper=interval.upper if interval else math.nan,
        mean_predicted=float(probabilities.mean()),
        observed_rate=float(labels.mean()),
        calibration_gap=calibration_gap(probabilities, labels),
        reliable=reliable,
    )


def measure_attribute(
    frame: pl.DataFrame,
    probabilities: npt.NDArray[np.float64],
    labels: npt.NDArray[np.int64],
    threshold: float,
    attribute: str,
    *,
    seed: int,
) -> tuple[GroupMeasurement, ...]:
    """Measure every group of one protected attribute, largest group first.

    The stable order makes two runs produce comparable tables. The largest pairwise gap
    of each measure across reliable groups is logged, because it is the number a
    reviewer asks for and reading it off the table invites arithmetic mistakes.
    """
    groups = frame.get_column(attribute).cast(pl.String).fill_null(UNKNOWN_GROUP).to_numpy()
    names, counts = np.unique(groups, return_counts=True)
    ordered = sorted(zip(names, counts, strict=True), key=lambda pair: (-pair[1], pair[0]))
    measurements = tuple(
        measure_group(
            probabilities[groups == name],
            labels[groups == name],
            threshold,
            attribute,
            str(name),
            seed=seed,
        )
        for name, _ in ordered
    )
    _log_largest_gaps(attribute, measurements)
    return measurements


def measure_fairness(
    attributes: pl.DataFrame,
    probabilities: npt.NDArray[np.float64],
    labels: npt.NDArray[np.int64],
    threshold: float,
    *,
    seed: int,
) -> tuple[GroupMeasurement, ...]:
    """Measure both protected attributes on holdout predictions.

    Takes predictions computed by holdout_report rather than opening the holdout itself,
    so one holdout read covers the acceptance numbers and the fairness table alike.

    Args:
        attributes: CODE_GENDER and AGE_YEARS, row-aligned with the predictions.
        probabilities: Calibrated holdout probabilities.
        labels: Realised holdout TARGET.
        threshold: The frozen decision threshold.
        seed: Seed for the bootstrap intervals of small groups.
    """
    frame = attributes.with_columns(build_age_bands(attributes.get_column(AGE_COLUMN)))
    return tuple(
        measurement
        for attribute in PROTECTED_ATTRIBUTES
        for measurement in measure_attribute(
            frame, probabilities, labels, threshold, attribute, seed=seed
        )
    )


def write_fairness_table(measurements: tuple[GroupMeasurement, ...], destination: Path) -> Path:
    """Write every group and every measure, unfavourable rows included.

    The acceptance criterion is that the measurements were published, not that they
    were good. The probabilities behind them are not a Basel PD.
    """
    pl.DataFrame([asdict(measurement) for measurement in measurements]).write_parquet(
        ensure_parent(destination)
    )
    logger.info("Wrote %s fairness rows to %s", len(measurements), destination)
    return destination


def _group_auc_interval(
    probabilities: npt.NDArray[np.float64],
    labels: npt.NDArray[np.int64],
    *,
    reliable: bool,
    seed: int,
) -> AucInterval | None:
    positives = int(labels.sum())
    negatives = int(labels.size) - positives
    if positives == 0 or negatives == 0:
        return None
    if not reliable:
        return bootstrap_auc_interval(probabilities, labels, BOOTSTRAP_RESAMPLES, seed)
    return auc_interval(float(roc_auc_score(labels, probabilities)), positives, negatives)


def _log_largest_gaps(attribute: str, measurements: tuple[GroupMeasurement, ...]) -> None:
    reliable = [measurement for measurement in measurements if measurement.reliable]
    for measure in GAP_MEASURES:
        gaps = [
            abs(getattr(first, measure) - getattr(second, measure))
            for first, second in combinations(reliable, 2)
        ]
        if gaps:
            logger.info(
                "%s largest %s gap across reliable groups: %.4f", attribute, measure, max(gaps)
            )
