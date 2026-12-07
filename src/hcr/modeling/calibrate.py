"""Fit probability calibration and prepare reliability-diagram data."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Final

import joblib
import mlflow
import numpy as np
import pandas as pd
import polars as pl
from mlflow.tracking import MlflowClient
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from hcr.config import (
    FEATURE_VERSION,
    ID_COLUMN,
    LABEL_COLUMN,
    load_feature_spec,
    load_model_config,
    mlflow_experiment_name,
    mlflow_tracking_uri,
)
from hcr.modeling.calibrated_artifact import CalibratedModelArtifact
from hcr.modeling.train import (
    OOF_PROBABILITY_COLUMN,
    fit_final_estimator,
    load_training_split,
    prepare_lightgbm_frame,
    stratified_folds,
)
from hcr.modeling.training_log import (
    PARAM_FEATURE_VERSION,
    TAG_CONFIGURATION,
    TAG_TRAINING_VERDICT,
)
from hcr.paths import (
    calibrated_model_path,
    calibrated_oof_path,
    calibration_model_path,
    calibration_result_path,
    ensure_parent,
    oof_predictions_path,
    reliability_data_path,
    reliability_plot_path,
)

if TYPE_CHECKING:
    import numpy.typing as npt
    from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

CALIBRATION_METHOD: Final = "isotonic"
CALIBRATED_PROBABILITY_COLUMN: Final = "calibrated_probability"
RELIABILITY_BINS: Final = 20
AUC_DRIFT_TOLERANCE: Final = 0.001
MINIMUM_CALIBRATION_ROWS: Final = 100
CALIBRATION_FOLD_INDEX: Final = 0
FIGURE_DPI: Final = 120


@dataclass(frozen=True)
class CalibrationResult:
    """Outcome of calibrating one model.

    Attributes:
        brier_before: Brier score before calibration.
        brier_after: Brier score after calibration.
        auc_before: AUC before calibration.
        auc_after: AUC after calibration.
        mean_predicted_before: Mean predicted probability before calibration.
        mean_predicted_after: Mean predicted probability after calibration.
        observed_rate: Actual positive rate in the evaluation sample.
        calibration_rows: Number of rows used to fit the calibrator.
        evaluation_rows: Number of independent OOF rows used to evaluate calibration.
    """

    brier_before: float
    brier_after: float
    auc_before: float
    auc_after: float
    mean_predicted_before: float
    mean_predicted_after: float
    observed_rate: float
    calibration_rows: int
    evaluation_rows: int


def fit_calibrator(
    model: Pipeline,
    calibration_frame: pd.DataFrame | pl.DataFrame | npt.NDArray[np.float64],
    calibration_labels: pl.Series | npt.NDArray[np.int64],
    training_identifiers: npt.NDArray[np.int64],
    calibration_identifiers: npt.NDArray[np.int64],
) -> CalibratedClassifierCV:
    """Fit isotonic calibration without refitting the base model.

    Args:
        model: Fitted estimator whose training rows are disjoint from calibration rows.
        calibration_frame: Features for the dedicated calibration fold.
        calibration_labels: Binary outcomes for that fold.
        training_identifiers: Identifiers used to fit the base estimator.
        calibration_identifiers: Identifiers used to fit the calibrator.

    Returns:
        A calibrated classifier wrapping the already-fitted model.

    Raises:
        ValueError: If identifiers overlap, inputs are empty, or calibration data is invalid.
    """
    if len(calibration_frame) != len(calibration_labels):
        raise ValueError("Calibration feature and label row counts do not match")
    if len(training_identifiers) == 0 or len(calibration_identifiers) == 0:
        raise ValueError("Training and calibration identifiers must not be empty")
    if np.intersect1d(training_identifiers, calibration_identifiers).size:
        raise ValueError("Calibration identifiers overlap with base-model training identifiers")
    if len(calibration_labels) < MINIMUM_CALIBRATION_ROWS:
        raise ValueError(f"Isotonic calibration requires at least {MINIMUM_CALIBRATION_ROWS} rows")

    labels = np.asarray(calibration_labels, dtype=np.int64)
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Calibration labels must contain both binary classes")

    calibrated_model = CalibratedClassifierCV(
        estimator=FrozenEstimator(model),
        method=CALIBRATION_METHOD,
    )
    calibrated_model.fit(calibration_frame, labels)
    return calibrated_model


def verify_calibration(
    probabilities_before: npt.NDArray[np.float64],
    probabilities_after: npt.NDArray[np.float64],
    labels: npt.NDArray[np.int64],
    *,
    calibration_rows: int | None = None,
) -> CalibrationResult:
    """Compare Brier score, ranking and mean probability before and after calibration.

    Raises:
        ValueError: If predictions are invalid, empirical AUC drift exceeds tolerance,
            or Brier score does not improve. Isotonic plateaus can create ties and
            slightly change empirical AUC despite preserving score order.
    """
    before = np.asarray(probabilities_before, dtype=np.float64)
    after = np.asarray(probabilities_after, dtype=np.float64)
    target = np.asarray(labels, dtype=np.int64)
    if before.ndim != 1 or after.ndim != 1 or target.ndim != 1:
        raise ValueError("Calibration inputs must be one-dimensional")
    if not (len(before) == len(after) == len(target)):
        raise ValueError("Calibration input row counts do not match")
    if len(target) < MINIMUM_CALIBRATION_ROWS:
        raise ValueError(
            f"Calibration verification requires at least {MINIMUM_CALIBRATION_ROWS} rows"
        )
    if not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError("Calibration probabilities must be finite")
    if ((before < 0) | (before > 1)).any() or ((after < 0) | (after > 1)).any():
        raise ValueError("Calibration probabilities must lie in [0, 1]")
    if set(np.unique(target)) != {0, 1}:
        raise ValueError("Calibration labels must contain both binary classes")
    if calibration_rows is not None and calibration_rows < 1:
        raise ValueError("Calibration row count must be greater than zero")

    brier_before = float(brier_score_loss(target, before))
    brier_after = float(brier_score_loss(target, after))
    auc_before = float(roc_auc_score(target, before))
    auc_after = float(roc_auc_score(target, after))
    if abs(auc_before - auc_after) > AUC_DRIFT_TOLERANCE:
        raise ValueError(f"Calibration changed AUC from {auc_before:.8f} to {auc_after:.8f}")
    if brier_after >= brier_before:
        raise ValueError(
            f"Calibration did not improve Brier score: {brier_before:.6f} -> {brier_after:.6f}"
        )

    return CalibrationResult(
        brier_before=brier_before,
        brier_after=brier_after,
        auc_before=auc_before,
        auc_after=auc_after,
        mean_predicted_before=float(before.mean()),
        mean_predicted_after=float(after.mean()),
        observed_rate=float(target.mean()),
        calibration_rows=len(target) if calibration_rows is None else calibration_rows,
        evaluation_rows=len(target),
    )


def reliability_curve(
    probabilities: npt.NDArray[np.float64],
    labels: npt.NDArray[np.int64],
    bins: int = RELIABILITY_BINS,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """Compute equal-population reliability-diagram points and counts.

    Returns:
        Mean predicted probability, observed default rate and row count for each bin.
    """
    scores = np.asarray(probabilities, dtype=np.float64)
    target = np.asarray(labels, dtype=np.int64)
    if scores.ndim != 1 or target.ndim != 1:
        raise ValueError("Reliability inputs must be one-dimensional")
    if len(scores) != len(target):
        raise ValueError("Reliability probability and label row counts do not match")
    if len(scores) == 0:
        raise ValueError("Reliability curve requires at least one row")
    if bins < 1:
        raise ValueError("Reliability bins must be greater than zero")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Reliability probabilities must be finite and lie in [0, 1]")
    if not np.isin(target, (0, 1)).all():
        raise ValueError("Reliability labels must contain only 0 and 1")

    order = np.argsort(scores, kind="stable")
    groups = np.array_split(order, min(bins, len(scores)))
    mean_predictions = np.array([scores[group].mean() for group in groups], dtype=np.float64)
    observed_rates = np.array([target[group].mean() for group in groups], dtype=np.float64)
    counts = np.array([len(group) for group in groups], dtype=np.int64)
    return mean_predictions, observed_rates, counts


def run(configuration: str = "full") -> CalibrationResult:
    """Fit a final model and calibrator from the existing Task 9 fold definitions.

    The OOF file is never modified. One existing fold remains reserved for calibration;
    its complement fits the final model, using the median best iteration from Task 9.
    """
    training = load_training_split(configuration)
    source_path = oof_predictions_path(FEATURE_VERSION, configuration)
    if not source_path.is_file():
        raise FileNotFoundError(f"Out-of-fold predictions are missing: {source_path}")
    oof = pl.read_parquet(source_path)
    required = {ID_COLUMN, LABEL_COLUMN, OOF_PROBABILITY_COLUMN}
    if not required.issubset(oof.columns):
        raise ValueError(
            f"OOF predictions lack required columns: {sorted(required - set(oof.columns))}"
        )
    if oof.get_column(ID_COLUMN).null_count() or oof.get_column(ID_COLUMN).n_unique() != oof.height:
        raise ValueError("OOF predictions must have unique non-null identifiers")

    expected = pl.DataFrame({ID_COLUMN: training.identifiers, LABEL_COLUMN: training.labels})
    aligned_oof = oof.rename({LABEL_COLUMN: "oof_target"})
    aligned = expected.join(aligned_oof, on=ID_COLUMN, how="left", validate="1:1")
    if aligned.get_column(OOF_PROBABILITY_COLUMN).null_count():
        raise ValueError("OOF predictions do not cover every training identifier")
    unexpected_ids = oof.join(expected.select(ID_COLUMN), on=ID_COLUMN, how="anti")
    if unexpected_ids.height:
        raise ValueError("OOF predictions contain identifiers outside the training split")
    if not aligned.get_column(LABEL_COLUMN).equals(aligned.get_column("oof_target")):
        raise ValueError("OOF labels do not match Silver training labels")

    labels = training.labels.cast(pl.Int64).to_numpy()
    raw_probabilities = aligned.get_column(OOF_PROBABILITY_COLUMN).to_numpy().astype(np.float64)
    if not np.isfinite(raw_probabilities).all():
        raise ValueError("OOF predictions contain non-finite probabilities")
    if ((raw_probabilities < 0) | (raw_probabilities > 1)).any():
        raise ValueError("OOF probabilities must lie in [0, 1]")
    model_config = load_model_config()
    folds = stratified_folds(training.labels, model_config.n_splits, model_config.random_seed)
    if len(folds) <= CALIBRATION_FOLD_INDEX:
        raise ValueError("Configured cross-validation does not contain the calibration fold")
    calibration_positions = folds[CALIBRATION_FOLD_INDEX][1]
    training_positions = folds[CALIBRATION_FOLD_INDEX][0]
    calibration_mask = np.zeros(len(labels), dtype=np.bool_)
    calibration_mask[calibration_positions] = True
    calibration_labels = labels[calibration_mask]
    if len(calibration_labels) < MINIMUM_CALIBRATION_ROWS:
        raise ValueError("Calibration fold is too small for isotonic regression")

    best_iteration = _best_iteration_from_training_run(
        configuration,
        model_config.n_splits,
    )
    training_ids = training.identifiers[training_positions].cast(pl.Int64).to_numpy()
    calibration_ids = training.identifiers[calibration_positions].cast(pl.Int64).to_numpy()
    estimator, feature_columns, categorical_categories = fit_final_estimator(
        training.features[training_positions],
        training.labels[training_positions],
        model_config=model_config,
        selection_settings=load_feature_spec().selection,
        n_estimators=best_iteration,
    )
    calibration_frame = prepare_lightgbm_frame(
        training.features[calibration_positions],
        feature_columns,
        categorical_categories,
    )
    calibrated_classifier = fit_calibrator(
        estimator,
        calibration_frame,
        calibration_labels,
        training_ids,
        calibration_ids,
    )
    calibration_probabilities = np.asarray(
        estimator.predict_proba(calibration_frame)[:, 1],
        dtype=np.float64,
    )
    isotonic = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    isotonic.fit(calibration_probabilities, calibration_labels)
    calibrated_probabilities = np.asarray(isotonic.predict(raw_probabilities), dtype=np.float64)
    evaluation_mask = ~calibration_mask
    evaluation_labels = labels[evaluation_mask]
    evaluation_probabilities_before = raw_probabilities[evaluation_mask]
    evaluation_probabilities_after = calibrated_probabilities[evaluation_mask]
    result = verify_calibration(
        evaluation_probabilities_before,
        evaluation_probabilities_after,
        evaluation_labels,
        calibration_rows=len(calibration_labels),
    )
    mean_probability, observed_rate, bin_count = reliability_curve(
        evaluation_probabilities_after,
        evaluation_labels,
        bins=model_config.reliability_bins,
    )

    output = aligned.select(ID_COLUMN, LABEL_COLUMN).with_columns(
        pl.Series(OOF_PROBABILITY_COLUMN, raw_probabilities),
        pl.Series(CALIBRATED_PROBABILITY_COLUMN, calibrated_probabilities),
        pl.Series("is_calibration_fold", calibration_mask),
    )
    calibrated_path = ensure_parent(calibrated_oof_path(FEATURE_VERSION, configuration))
    output.write_parquet(calibrated_path, compression="zstd")
    model_path = ensure_parent(calibration_model_path(FEATURE_VERSION, configuration))
    joblib.dump(isotonic, model_path)
    result_path = ensure_parent(calibration_result_path(FEATURE_VERSION, configuration))
    result_path.write_text(
        json.dumps(asdict(result), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    final_model_path = ensure_parent(calibrated_model_path(FEATURE_VERSION, configuration))
    joblib.dump(
        CalibratedModelArtifact(
            classifier=calibrated_classifier,
            feature_columns=feature_columns,
            categorical_categories=categorical_categories,
        ),
        final_model_path,
    )
    reliability_path = ensure_parent(reliability_data_path(FEATURE_VERSION, configuration))
    pl.DataFrame(
        {
            "mean_predicted_probability": mean_probability,
            "observed_default_rate": observed_rate,
            "applications": bin_count,
        }
    ).write_parquet(reliability_path, compression="zstd")

    import matplotlib.pyplot as plt

    plot_path = reliability_plot_path(FEATURE_VERSION, configuration)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots()
    axis.plot((0.0, 1.0), (0.0, 1.0), linestyle="--", color="gray")
    axis.plot(mean_probability, observed_rate, marker="o")
    axis.set(
        xlabel="Mean predicted default probability",
        ylabel="Observed default rate",
        title=f"Reliability diagram: {configuration}",
        xlim=(0.0, 1.0),
        ylim=(0.0, 1.0),
    )
    figure.tight_layout()
    figure.savefig(plot_path, dpi=FIGURE_DPI)
    plt.close(figure)

    mlflow.set_tracking_uri(mlflow_tracking_uri())
    mlflow.set_experiment(mlflow_experiment_name())
    with mlflow.start_run(run_name=f"isotonic_calibration_{configuration}"):
        mlflow.set_tags(
            {
                "model_configuration": configuration,
                "validation_strategy": "dedicated_oof_fold",
                "calibration_method": model_config.calibration_method,
            }
        )
        mlflow.log_params(
            {
                "feature_version": FEATURE_VERSION,
                "calibration_fold": CALIBRATION_FOLD_INDEX,
                "reliability_bins": model_config.reliability_bins,
                "final_model_n_estimators": best_iteration,
            }
        )
        mlflow.log_metrics(
            {
                "brier_before": result.brier_before,
                "brier_after": result.brier_after,
                "auc_before": result.auc_before,
                "auc_after": result.auc_after,
                "mean_predicted_before": result.mean_predicted_before,
                "mean_predicted_after": result.mean_predicted_after,
                "observed_rate": result.observed_rate,
            }
        )
        mlflow.log_artifact(str(model_path), artifact_path="calibration")
        mlflow.log_artifact(str(result_path), artifact_path="calibration")
        mlflow.log_artifact(str(final_model_path), artifact_path="calibration")
        mlflow.log_artifact(str(calibrated_path), artifact_path="calibration")
        mlflow.log_artifact(str(reliability_path), artifact_path="calibration")
        mlflow.log_artifact(str(plot_path), artifact_path="calibration")
    logger.info(
        "Calibrated %s OOF predictions for %s; Brier %.6f -> %.6f",
        len(output),
        configuration,
        result.brier_before,
        result.brier_after,
    )
    return result


def _best_iteration_from_training_run(configuration: str, fold_count: int) -> int:
    """Return the median best iteration from the latest successful Task 9 run."""
    mlflow.set_tracking_uri(mlflow_tracking_uri())
    client = MlflowClient()
    experiment = client.get_experiment_by_name(mlflow_experiment_name())
    if experiment is None:
        raise FileNotFoundError("The Task 9 MLflow experiment does not exist")
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=(
            f"tags.{TAG_CONFIGURATION} = '{configuration}' "
            f"and tags.{TAG_TRAINING_VERDICT} = 'passed'"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=100,
    )
    metric_names = [f"best_iteration_fold_{index}" for index in range(fold_count)]
    for training_run in runs:
        if training_run.data.params.get(PARAM_FEATURE_VERSION) != FEATURE_VERSION:
            continue
        iterations = [training_run.data.metrics.get(name) for name in metric_names]
        if any(value is None or value < 1 for value in iterations):
            continue
        return int(np.rint(np.median(iterations)))
    raise FileNotFoundError(
        f"No successful Task 9 run has all fold iterations for {configuration} "
        f"and feature version {FEATURE_VERSION}"
    )


def main() -> None:
    """Entry point for `python -m hcr.modeling.calibrate`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        for configuration in ("full", "no_ext_source"):
            result = run(configuration)
            logger.info(
                "%s calibration Brier %.6f -> %.6f",
                configuration,
                result.brier_before,
                result.brier_after,
            )
    except (FileNotFoundError, ValueError) as error:
        logger.exception("Calibration failed")
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
