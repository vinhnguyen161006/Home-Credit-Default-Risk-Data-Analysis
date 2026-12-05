"""The metrics this system reports, and the one it does not.

AUC ROC is the headline comparison metric, but it measures ranking only: a model can
rank perfectly and still produce probabilities on the wrong scale, which is useless
for a cost-based decision. PR-AUC is more sensitive under an 11.4 to 1 imbalance.
The Brier score and the reliability diagram are the probability checks and both are
mandatory after calibration.

Accuracy is not reported. Predicting all zeros scores 91.93 percent while catching no
default, so the number is actively misleading rather than merely uninformative. The
constant baseline computes it once, to demonstrate exactly that.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from hcr.evaluation.confidence import auc_interval

if TYPE_CHECKING:
    import numpy.typing as npt

ACCURACY_OF_ALL_ZEROS: Final = 0.9193


@dataclass(frozen=True)
class MetricSet:
    """The metrics reported for one model on one dataset.

    Attributes:
        auc: ROC AUC, ranking quality.
        auc_ci_lower: Lower bound of the 95 percent interval.
        auc_ci_upper: Upper bound.
        pr_auc: Average precision, more sensitive on the minority class.
        brier: Brier score, probability accuracy.
        log_loss: Cross entropy, reported alongside Brier as a second proper score.
        rows: Rows evaluated.
        positives: Positive cases among them.
    """

    auc: float
    auc_ci_lower: float
    auc_ci_upper: float
    pr_auc: float
    brier: float
    log_loss: float
    rows: int
    positives: int


def compute_metrics(
    probabilities: npt.NDArray[np.float64], labels: npt.NDArray[np.int64]
) -> MetricSet:
    """Compute every reported metric for one set of predictions.

    The interval is attached here, not left to the caller, so the bare AUC is never
    the only figure a caller receives. Accuracy is deliberately absent: a caller that
    needs it must compute it in its own module and justify the need there.

    Args:
        probabilities: Default probabilities, calibrated or not.
        labels: Realised TARGET.

    Returns:
        The metric set, with the AUC confidence interval attached.

    Raises:
        ValueError: If labels hold a single class. A degenerate slice must fail loudly
            rather than return 0.5, which would read as a real measurement in a fairness
            table.
    """
    positives = int(labels.sum())
    negatives = int(labels.size) - positives
    if positives == 0 or negatives == 0:
        raise ValueError(
            f"Labels must hold both classes, got {positives} positives of {labels.size} rows"
        )
    interval = auc_interval(float(roc_auc_score(labels, probabilities)), positives, negatives)
    return MetricSet(
        auc=interval.auc,
        auc_ci_lower=interval.lower,
        auc_ci_upper=interval.upper,
        pr_auc=float(average_precision_score(labels, probabilities)),
        brier=float(brier_score_loss(labels, probabilities)),
        log_loss=float(log_loss(labels, probabilities)),
        rows=int(labels.size),
        positives=positives,
    )


def decile_lift(
    probabilities: npt.NDArray[np.float64],
    labels: npt.NDArray[np.int64],
    deciles: int = 10,
) -> npt.NDArray[np.float64]:
    """Return the observed default rate per predicted-risk decile.

    TODO:
        - Rank descending so decile 1 is the riskiest, matching the report.
        - Return the rates only; the full table with cumulative shares belongs to
          modeling.threshold, which owns the decile acceptance condition.

    Raises:
        ValueError: If there are fewer rows than deciles, which would leave a decile
            empty and its rate undefined.
    """
    if labels.size < deciles:
        raise ValueError(f"Need at least {deciles} rows for {deciles} deciles, got {labels.size}")
    riskiest_first = np.argsort(-probabilities, kind="stable")
    groups = np.array_split(labels[riskiest_first], deciles)
    return np.array([float(group.mean()) for group in groups])


def calibration_gap(probabilities: npt.NDArray[np.float64], labels: npt.NDArray[np.int64]) -> float:
    """Return mean predicted probability minus observed default rate.

    The single number that says whether the model over- or under-states risk on a
    slice. Positive means overstated. Sliced by gender and age band, this same
    quantity performs the third fairness check.

    TODO:
        - Return a signed value in probability units; the direction is the point.
        - Let the caller convert to percentage points for display. Mixing units
          between computation and presentation is how a 0.07 ends up labelled as
          7 percentage points.
    """
    return float(probabilities.mean() - labels.mean())
