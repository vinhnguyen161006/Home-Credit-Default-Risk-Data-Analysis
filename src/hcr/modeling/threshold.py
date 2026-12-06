"""Choose decision thresholds using the declared cost assumptions."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from decimal import Decimal
from itertools import pairwise
from typing import TYPE_CHECKING, Final

import mlflow
import numpy as np
import polars as pl

from hcr.config import (
    FEATURE_VERSION,
    ID_COLUMN,
    LABEL_COLUMN,
    load_cost_config,
    mlflow_experiment_name,
    mlflow_tracking_uri,
)
from hcr.modeling.calibrate import CALIBRATED_PROBABILITY_COLUMN
from hcr.paths import (
    calibrated_oof_path,
    decile_table_path,
    ensure_parent,
    silver_path,
    threshold_curve_path,
    threshold_plot_path,
    threshold_selection_path,
)

if TYPE_CHECKING:
    import numpy.typing as npt

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLD_FORBIDDEN: Final = 0.5
DECILE_COUNT: Final = 10
FIGURE_DPI: Final = 120


@dataclass(frozen=True)
class ThresholdPoint:
    """Expected outcomes at one candidate threshold.

    Attributes:
        threshold: Calibrated probability cutoff; approve below it.
        approval_rate: Share of applicants approved.
        default_rate_approved: Observed default rate among approved applicants.
        false_positive_cost: Cost of wrongly rejecting applicants who do not default.
        false_negative_cost: Cost of wrongly approving applicants who default.
        total_cost: Sum of both error costs.
    """

    threshold: float
    approval_rate: float
    default_rate_approved: float
    false_positive_cost: float
    false_negative_cost: float
    total_cost: float


@dataclass(frozen=True)
class DecileRow:
    """Risk and calibration metrics for one equal-sized score decile.

    Attributes:
        decile: 1 for the riskiest tenth, 10 for the safest.
        applications: Number of applications in this decile.
        observed_default_rate: Observed rate of defaults in this decile.
        mean_predicted_probability: Mean calibrated probability in this decile.
        cumulative_default_share: Share of defaults captured through this decile.
    """

    decile: int
    applications: int
    observed_default_rate: float
    mean_predicted_probability: float
    cumulative_default_share: float


def cost_at_threshold(
    probabilities: npt.NDArray[np.float64],
    labels: npt.NDArray[np.int64],
    credit_amounts: npt.NDArray[np.float64],
    threshold: float,
    profit_margin: float,
    loss_given_default: float,
) -> ThresholdPoint:
    """Compute weighted false-rejection and false-approval costs.

    Args:
        probabilities: Calibrated default probabilities.
        labels: Observed binary outcomes.
        credit_amounts: Credit amount for each applicant.
        threshold: Applicants below the threshold are approved.
        profit_margin: Assumed lost margin for a wrongly rejected applicant.
        loss_given_default: Assumed loss share for a wrongly approved applicant.

    Raises:
        ValueError: If inputs are misaligned, non-finite, or outside their valid ranges.
    """
    scores, target, amounts = _validated_cost_inputs(
        probabilities, labels, credit_amounts, profit_margin, loss_given_default
    )
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must lie in [0, 1]")

    approved = scores < threshold
    wrong_rejections = ~approved & (target == 0)
    wrong_approvals = approved & (target == 1)
    false_positive_cost = float(amounts[wrong_rejections].sum() * profit_margin)
    false_negative_cost = float(amounts[wrong_approvals].sum() * loss_given_default)
    approved_count = int(approved.sum())
    approved_defaults = int((approved & (target == 1)).sum())

    return ThresholdPoint(
        threshold=float(threshold),
        approval_rate=approved_count / len(target),
        default_rate_approved=(approved_defaults / approved_count if approved_count else 0.0),
        false_positive_cost=false_positive_cost,
        false_negative_cost=false_negative_cost,
        total_cost=false_positive_cost + false_negative_cost,
    )


def search_threshold(
    probabilities: npt.NDArray[np.float64],
    labels: npt.NDArray[np.int64],
    credit_amounts: npt.NDArray[np.float64],
    grid: dict[str, float],
    profit_margin: float,
    loss_given_default: float,
) -> tuple[ThresholdPoint, tuple[ThresholdPoint, ...]]:
    """Find the minimum-cost threshold across a deterministic inclusive grid.

    Returns:
        The minimum-cost point and the full cost curve, in ascending threshold order.

    Raises:
        ValueError: If the grid is invalid or the optimum is the forbidden midpoint.
    """
    _validated_cost_inputs(probabilities, labels, credit_amounts, profit_margin, loss_given_default)
    if set(grid) != {"min", "max", "step"}:
        raise ValueError("Threshold grid must contain exactly min, max and step")
    minimum = Decimal(str(grid["min"]))
    maximum = Decimal(str(grid["max"]))
    step = Decimal(str(grid["step"]))
    if not minimum.is_finite() or not maximum.is_finite() or not step.is_finite():
        raise ValueError("Threshold grid values must be finite")
    if minimum < 0 or maximum > 1 or minimum >= maximum or step <= 0:
        raise ValueError("Threshold grid must be ordered within [0, 1] with a positive step")

    candidate_count = int((maximum - minimum) // step)
    thresholds = tuple(float(minimum + step * index) for index in range(candidate_count + 1))
    if thresholds[-1] != float(maximum):
        thresholds = (*thresholds, float(maximum))
    curve = tuple(
        cost_at_threshold(
            probabilities,
            labels,
            credit_amounts,
            threshold,
            profit_margin,
            loss_given_default,
        )
        for threshold in thresholds
    )
    optimum = min(curve, key=lambda point: point.total_cost)
    if np.isclose(optimum.threshold, DEFAULT_THRESHOLD_FORBIDDEN, rtol=0.0, atol=1e-12):
        raise ValueError("The cost-minimizing threshold must not be the default 0.5")
    return optimum, curve


def build_decile_table(
    probabilities: npt.NDArray[np.float64],
    labels: npt.NDArray[np.int64],
    deciles: int = DECILE_COUNT,
) -> tuple[DecileRow, ...]:
    """Build equal-sized risk groups with decile 1 holding the highest probabilities.

    Raises:
        ValueError: If inputs are invalid or fewer rows than requested deciles are given.
    """
    scores = np.asarray(probabilities, dtype=np.float64)
    target = np.asarray(labels, dtype=np.int64)
    if scores.ndim != 1 or target.ndim != 1:
        raise ValueError("Decile inputs must be one-dimensional")
    if len(scores) != len(target):
        raise ValueError("Decile probability and label row counts do not match")
    if deciles < 2:
        raise ValueError("At least two deciles are required")
    if len(scores) < deciles:
        raise ValueError(f"At least {deciles} rows are required to build deciles")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Decile probabilities must be finite and lie in [0, 1]")
    if not np.isin(target, (0, 1)).all():
        raise ValueError("Decile labels must contain only 0 and 1")
    positive_count = int(target.sum())
    if positive_count == 0:
        raise ValueError("Decile table requires at least one default")

    sorted_positions = np.argsort(-scores, kind="stable")
    groups = np.array_split(sorted_positions, deciles)
    cumulative_defaults = 0
    rows: list[DecileRow] = []
    for index, group in enumerate(groups, start=1):
        group_labels = target[group]
        group_defaults = int(group_labels.sum())
        cumulative_defaults += group_defaults
        rows.append(
            DecileRow(
                decile=index,
                applications=len(group),
                observed_default_rate=float(group_labels.mean()),
                mean_predicted_probability=float(scores[group].mean()),
                cumulative_default_share=cumulative_defaults / positive_count,
            )
        )
    return tuple(rows)


def run(configuration: str = "full") -> ThresholdPoint:
    """Choose the minimum-cost threshold from non-calibration OOF rows."""
    prediction_path = calibrated_oof_path(FEATURE_VERSION, configuration)
    if not prediction_path.is_file():
        raise FileNotFoundError(f"Calibrated OOF predictions are missing: {prediction_path}")
    predictions = pl.read_parquet(prediction_path)
    required_columns = {
        ID_COLUMN,
        LABEL_COLUMN,
        CALIBRATED_PROBABILITY_COLUMN,
        "is_calibration_fold",
    }
    if not required_columns.issubset(predictions.columns):
        missing_columns = sorted(required_columns - set(predictions.columns))
        raise ValueError(f"Calibrated OOF file lacks required columns: {missing_columns}")
    evaluation_predictions = predictions.filter(~pl.col("is_calibration_fold"))
    if evaluation_predictions.is_empty():
        raise ValueError("No OOF rows remain after excluding the calibration fold")

    applications_path = silver_path("application_train")
    if not applications_path.is_file():
        raise FileNotFoundError(f"Silver applications are missing: {applications_path}")
    credit_amounts = pl.read_parquet(applications_path, columns=[ID_COLUMN, "AMT_CREDIT"])
    aligned = evaluation_predictions.join(
        credit_amounts,
        on=ID_COLUMN,
        how="left",
        validate="1:1",
    )
    if aligned.get_column("AMT_CREDIT").null_count():
        raise ValueError("Some OOF identifiers have no matching AMT_CREDIT")

    cost_config = load_cost_config()
    probabilities = aligned.get_column(CALIBRATED_PROBABILITY_COLUMN).to_numpy().astype(np.float64)
    labels = aligned.get_column(LABEL_COLUMN).cast(pl.Int64).to_numpy()
    amounts = aligned.get_column("AMT_CREDIT").cast(pl.Float64).to_numpy()
    optimum, curve = search_threshold(
        probabilities,
        labels,
        amounts,
        cost_config.threshold_grid,
        cost_config.profit_margin,
        cost_config.loss_given_default,
    )
    deciles = build_decile_table(probabilities, labels, cost_config.decile_count)
    rates = tuple(row.observed_default_rate for row in deciles)
    is_monotonic = all(left >= right for left, right in pairwise(rates))
    if not is_monotonic:
        logger.warning("Observed default rates are not monotonic across risk deciles")

    curve_path = ensure_parent(threshold_curve_path(FEATURE_VERSION, configuration))
    pl.DataFrame([asdict(point) for point in curve]).write_parquet(
        curve_path,
        compression="zstd",
    )
    deciles_path = ensure_parent(decile_table_path(FEATURE_VERSION, configuration))
    pl.DataFrame([asdict(row) for row in deciles]).write_parquet(
        deciles_path,
        compression="zstd",
    )
    selection_path = ensure_parent(threshold_selection_path(FEATURE_VERSION, configuration))
    selection_path.write_text(
        json.dumps(
            {
                "configuration": configuration,
                "selected": asdict(optimum),
                "cost_assumptions": {
                    "profit_margin": cost_config.profit_margin,
                    "loss_given_default": cost_config.loss_given_default,
                    "classification": "assumptions, not measured Home Credit economics",
                },
                "calibration_fold_excluded": True,
                "decile_default_rates_monotonic": is_monotonic,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    import matplotlib.pyplot as plt

    plot_path = threshold_plot_path(FEATURE_VERSION, configuration)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots()
    axis.plot(
        [point.threshold for point in curve],
        [point.total_cost for point in curve],
    )
    axis.axvline(optimum.threshold, linestyle="--", color="gray")
    axis.set(
        xlabel="Default-probability threshold",
        ylabel="Total assumed cost",
        title=f"Cost curve: {configuration}",
    )
    figure.tight_layout()
    figure.savefig(plot_path, dpi=FIGURE_DPI)
    plt.close(figure)

    mlflow.set_tracking_uri(mlflow_tracking_uri())
    mlflow.set_experiment(mlflow_experiment_name())
    with mlflow.start_run(run_name=f"cost_threshold_{configuration}"):
        mlflow.set_tags(
            {
                "model_configuration": configuration,
                "validation_strategy": "out_of_fold",
                "cost_structure": "assumption",
            }
        )
        mlflow.log_params(
            {
                "feature_version": FEATURE_VERSION,
                "profit_margin": cost_config.profit_margin,
                "loss_given_default": cost_config.loss_given_default,
                "threshold_min": cost_config.threshold_grid["min"],
                "threshold_max": cost_config.threshold_grid["max"],
                "threshold_step": cost_config.threshold_grid["step"],
            }
        )
        mlflow.log_metrics(
            {
                "selected_threshold": optimum.threshold,
                "approval_rate": optimum.approval_rate,
                "default_rate_approved": optimum.default_rate_approved,
                "false_positive_cost": optimum.false_positive_cost,
                "false_negative_cost": optimum.false_negative_cost,
                "total_cost": optimum.total_cost,
            }
        )
        mlflow.log_artifact(str(curve_path), artifact_path="threshold")
        mlflow.log_artifact(str(deciles_path), artifact_path="threshold")
        mlflow.log_artifact(str(selection_path), artifact_path="threshold")
        mlflow.log_artifact(str(plot_path), artifact_path="threshold")
    logger.info(
        "%s selected threshold %.3f; approval rate %.3f; default rate among approved %.3f",
        configuration,
        optimum.threshold,
        optimum.approval_rate,
        optimum.default_rate_approved,
    )
    return optimum


def main() -> None:
    """Entry point for `python -m hcr.modeling.threshold`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        for configuration in ("full", "no_ext_source"):
            result = run(configuration)
            logger.info(
                "%s threshold %.3f, approval %.1f%%, approved default rate %.2f%%",
                configuration,
                result.threshold,
                result.approval_rate * 100,
                result.default_rate_approved * 100,
            )
    except (FileNotFoundError, ValueError) as error:
        logger.exception("Threshold selection failed")
        raise SystemExit(1) from error


def _validated_cost_inputs(
    probabilities: npt.NDArray[np.float64],
    labels: npt.NDArray[np.int64],
    credit_amounts: npt.NDArray[np.float64],
    profit_margin: float,
    loss_given_default: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    scores = np.asarray(probabilities, dtype=np.float64)
    target = np.asarray(labels, dtype=np.int64)
    amounts = np.asarray(credit_amounts, dtype=np.float64)
    if scores.ndim != 1 or target.ndim != 1 or amounts.ndim != 1:
        raise ValueError("Threshold inputs must be one-dimensional")
    if len(scores) == 0 or not (len(scores) == len(target) == len(amounts)):
        raise ValueError("Threshold input row counts must be equal and non-empty")
    if not np.isfinite(scores).all() or not np.isfinite(amounts).all():
        raise ValueError("Threshold probabilities and credit amounts must be finite")
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Threshold probabilities must lie in [0, 1]")
    if (amounts < 0).any():
        raise ValueError("Credit amounts must be non-negative")
    if not np.isin(target, (0, 1)).all():
        raise ValueError("Threshold labels must contain only 0 and 1")
    if not 0 < profit_margin < 1 or not 0 < loss_given_default < 1:
        raise ValueError("Cost fractions must lie in (0, 1)")
    return scores, target, amounts


if __name__ == "__main__":
    main()
