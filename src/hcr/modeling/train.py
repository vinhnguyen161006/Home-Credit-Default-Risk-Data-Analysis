"""Train the two LightGBM configurations with leakage-safe cross-validation.

The holdout is removed before folds are created and its labels are never read.
Feature selection is fitted on each training fold only, then applied unchanged to
that fold's validation rows.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any, Final, cast

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import pandas as pd
import polars as pl
from sklearn.model_selection import StratifiedKFold

from hcr.config import (
    EXPECTED_APPLICATION_ROWS,
    EXPECTED_HOLDOUT_ROWS,
    FEATURE_VERSION,
    ID_COLUMN,
    LABEL_COLUMN,
    load_feature_spec,
    load_model_config,
)
from hcr.evaluation.metrics import MetricSet, compute_metrics
from hcr.features.build import CONFIGURATIONS
from hcr.features.select import apply_selection
from hcr.modeling.pipeline import (
    ESTIMATOR_STEP,
    build_lightgbm_pipeline,
    categorical_columns,
    scale_pos_weight_from_labels,
)
from hcr.modeling.training_log import (
    EARLY_STOPPING_PARAMETER,
    LeakageAlarmError,
    log_ablation_run,
    log_configuration_comparison,
    log_training_run,
)
from hcr.paths import (
    ablation_results_path,
    ensure_parent,
    features_path,
    holdout_ids_path,
    manifest_path,
    oof_predictions_path,
    silver_path,
)
from hcr.split.make_holdout import load_holdout_ids

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from sklearn.pipeline import Pipeline

    from hcr.config import ModelConfig
    from hcr.quality.leakage_checks import AblationResult

logger = logging.getLogger(__name__)

FOLD_AUC_SPREAD_WARNING: Final = 0.02
OOF_PROBABILITY_COLUMN: Final = "oof_probability"
EXPECTED_TRAINING_ROWS: Final = EXPECTED_APPLICATION_ROWS - EXPECTED_HOLDOUT_ROWS

Folds = tuple[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]], ...]


@dataclass(frozen=True)
class TrainingSplit:
    """Training features, labels and identifiers in stable customer order."""

    identifiers: pl.Series
    features: pl.DataFrame
    labels: pl.Series


@dataclass(frozen=True)
class FoldResult:
    """Metrics and fit details for one validation fold."""

    fold_index: int
    auc: float
    pr_auc: float
    brier: float
    best_iteration: int
    train_rows: int
    valid_rows: int


@dataclass(frozen=True)
class TrainingResult:
    """Cross-validated outcome for one model configuration."""

    configuration: str
    folds: tuple[FoldResult, ...]
    auc_mean: float
    auc_std: float
    auc_spread: float
    oof_auc: float
    oof_auc_ci_lower: float
    oof_auc_ci_upper: float
    oof_pr_auc: float
    oof_brier: float
    oof_log_loss: float
    oof_predictions: npt.NDArray[np.float64]
    feature_importance: dict[str, float]
    mlflow_run_id: str


@dataclass(frozen=True)
class CrossValidationOutcome:
    """Fold-level results and diagnostics before artifact logging."""

    folds: tuple[FoldResult, ...]
    oof_predictions: npt.NDArray[np.float64]
    oof_metrics: MetricSet
    feature_importance: dict[str, float]
    fold_selection: tuple[dict[str, object], ...]


def stratified_folds(
    labels: pl.Series,
    n_splits: int,
    random_seed: int,
) -> Folds:
    """Return stable train and validation positions stratified on TARGET."""
    if labels.null_count() > 0:
        raise ValueError("Training labels must not contain null values")
    if labels.n_unique() != 2:
        raise ValueError("Stratified folds require both TARGET classes")
    positive_count = int(labels.sum())
    negative_count = len(labels) - positive_count
    if min(positive_count, negative_count) < n_splits:
        raise ValueError("Each TARGET class must contain at least one row per fold")

    label_values = labels.cast(pl.Int64).to_numpy()
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    return tuple(splitter.split(label_values, label_values))


def load_training_split(
    configuration: str,
    *,
    expected_rows: int = EXPECTED_TRAINING_ROWS,
) -> TrainingSplit:
    """Load one feature matrix and labels after anti-joining the fixed holdout.

    The source matrix is used so each CV fold can fit feature selection on its
    training rows only. The returned IDs remain aligned with features and labels
    for OOF persistence.
    """
    if configuration not in CONFIGURATIONS:
        raise ValueError(f"Unknown feature configuration: {configuration}")
    if expected_rows < 1:
        raise ValueError("expected_rows must be greater than zero")

    feature_matrix_path = features_path(FEATURE_VERSION, configuration)
    feature_schema = pl.read_parquet_schema(feature_matrix_path)
    if ID_COLUMN not in feature_schema:
        raise ValueError(f"Feature matrix is missing {ID_COLUMN}")
    feature_columns = [column for column in feature_schema if column != LABEL_COLUMN]
    if LABEL_COLUMN in feature_schema:
        logger.warning(
            "Ignoring the legacy %s column in %s; labels are loaded from Silver",
            LABEL_COLUMN,
            feature_matrix_path,
        )
    feature_frame = pl.read_parquet(feature_matrix_path, columns=feature_columns)
    if feature_frame.get_column(ID_COLUMN).null_count() > 0:
        raise ValueError("Feature matrix contains null customer identifiers")
    if feature_frame.get_column(ID_COLUMN).n_unique() != feature_frame.height:
        raise ValueError("Feature matrix contains duplicate customer identifiers")

    applications = pl.read_parquet(
        silver_path("application_train"),
        columns=[ID_COLUMN, LABEL_COLUMN],
    )
    if applications.get_column(ID_COLUMN).n_unique() != applications.height:
        raise ValueError("Silver application data contains duplicate customer identifiers")

    holdout_ids = load_holdout_ids(holdout_ids_path())
    if holdout_ids.n_unique() != len(holdout_ids):
        raise ValueError("Holdout identifier file contains duplicates")
    holdout_frame = holdout_ids.rename(ID_COLUMN).to_frame()

    training = (
        feature_frame.join(applications, on=ID_COLUMN, how="left", validate="1:1")
        .join(holdout_frame, on=ID_COLUMN, how="anti")
        .sort(ID_COLUMN)
    )
    if training.height != expected_rows:
        raise ValueError(
            f"Training split contains {training.height} rows; expected {expected_rows}"
        )
    if training.get_column(LABEL_COLUMN).null_count() > 0:
        raise ValueError("Some feature-matrix identifiers have no application label")

    labels = training.get_column(LABEL_COLUMN).cast(pl.Int64)
    unexpected_labels = set(labels.unique().to_list()) - {0, 1}
    if unexpected_labels:
        raise ValueError(f"{LABEL_COLUMN} contains values outside {{0, 1}}: {unexpected_labels}")

    identifiers = training.get_column(ID_COLUMN)
    features = training.drop(ID_COLUMN, LABEL_COLUMN)
    if not features.columns:
        raise ValueError("Training feature matrix contains no model features")
    return TrainingSplit(identifiers=identifiers, features=features, labels=labels)


def train_single_fold(
    train_frame: pl.DataFrame,
    train_labels: pl.Series,
    valid_frame: pl.DataFrame,
    valid_labels: pl.Series,
    *,
    lightgbm_params: Mapping[str, object],
    early_stopping_rounds: int,
    fold_index: int,
) -> tuple[FoldResult, npt.NDArray[np.float64], dict[str, float]]:
    """Fit LightGBM on one fold and return metrics, probabilities and gain."""
    if train_frame.columns != valid_frame.columns:
        raise ValueError("Training and validation feature columns do not match")
    if not train_frame.columns:
        raise ValueError("LightGBM requires at least one feature")
    if len(train_frame) != len(train_labels) or len(valid_frame) != len(valid_labels):
        raise ValueError("Feature and label row counts do not match")
    if early_stopping_rounds < 1:
        raise ValueError("early_stopping_rounds must be greater than zero")

    train_x = _to_lightgbm_frame(train_frame)
    valid_x = _to_lightgbm_frame(valid_frame)
    for column in categorical_columns(train_frame.schema):
        categories = pd.Index(train_x[column].dropna().unique())
        train_x[column] = pd.Categorical(train_x[column], categories=categories)
        valid_x[column] = pd.Categorical(valid_x[column], categories=categories)

    train_y = train_labels.cast(pl.Int64).to_numpy()
    valid_y = valid_labels.cast(pl.Int64).to_numpy()
    estimator_params = cast(dict[str, Any], dict(lightgbm_params))
    estimator_params["scale_pos_weight"] = scale_pos_weight_from_labels(train_labels)
    pipeline = build_lightgbm_pipeline(estimator_params)
    pipeline.fit(
        train_x,
        train_y,
        estimator__eval_set=[(valid_x, valid_y)],
        estimator__callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )

    estimator = pipeline.named_steps[ESTIMATOR_STEP]
    valid_probabilities = pipeline.predict_proba(valid_x)[:, 1].astype(np.float64)
    metrics = compute_metrics(valid_probabilities, valid_y)
    best_iteration = int(estimator.best_iteration_ or estimator.n_estimators_)
    raw_importance = estimator.booster_.feature_importance(importance_type="gain")
    importance_total = float(raw_importance.sum())
    if importance_total == 0:
        feature_importance = {name: 0.0 for name in train_frame.columns}
    else:
        feature_importance = {
            name: float(value / importance_total)
            for name, value in zip(train_frame.columns, raw_importance, strict=True)
        }

    fold_result = FoldResult(
        fold_index=fold_index,
        auc=metrics.auc,
        pr_auc=metrics.pr_auc,
        brier=metrics.brier,
        best_iteration=best_iteration,
        train_rows=len(train_frame),
        valid_rows=len(valid_frame),
    )
    logger.info(
        "Fold %s: AUC %.4f, PR-AUC %.4f, best iteration %s",
        fold_index + 1,
        fold_result.auc,
        fold_result.pr_auc,
        fold_result.best_iteration,
    )
    return fold_result, valid_probabilities, feature_importance


def fit_final_estimator(
    features: pl.DataFrame,
    labels: pl.Series,
    *,
    model_config: ModelConfig,
    selection_settings: Mapping[str, object],
    n_estimators: int,
) -> tuple[Pipeline, tuple[str, ...], dict[str, tuple[str, ...]]]:
    """Fit the frozen base estimator and retain its selected feature schema.

    The caller supplies only non-calibration training rows. The number of boosting
    iterations comes from the successful Task 9 folds, so this final fit does not
    require another validation run.
    """
    if len(features) != len(labels) or not len(features):
        raise ValueError("Final model features and labels must have equal non-zero row counts")
    if n_estimators < 1:
        raise ValueError("Final model requires a positive boosting iteration count")

    selected, _ = apply_selection(
        features,
        seed=model_config.random_seed,
        max_null_fraction=_numeric_setting(selection_settings, "max_null_fraction"),
        drop_constant_columns=_boolean_setting(selection_settings, "drop_constant_columns"),
        max_absolute_correlation=_numeric_setting(selection_settings, "max_absolute_correlation"),
        correlation_sample_rows=_integer_setting(selection_settings, "correlation_sample_rows"),
    )
    if not selected.columns:
        raise ValueError("Feature selection removed every column before final fitting")

    train_frame = _to_lightgbm_frame(selected)
    categories: dict[str, tuple[str, ...]] = {}
    for column in categorical_columns(selected.schema):
        category_values = tuple(
            str(value) for value in pd.Index(train_frame[column].dropna().unique())
        )
        if not category_values:
            raise ValueError(f"Categorical feature {column} has no training categories")
        categories[column] = category_values
        train_frame[column] = pd.Categorical(train_frame[column], categories=category_values)

    parameters = _lightgbm_parameters(model_config)
    parameters["n_estimators"] = n_estimators
    parameters["scale_pos_weight"] = scale_pos_weight_from_labels(labels)
    model = build_lightgbm_pipeline(cast(dict[str, Any], parameters))
    model.fit(train_frame, labels.cast(pl.Int64).to_numpy())
    return model, tuple(selected.columns), categories


def prepare_lightgbm_frame(
    features: pl.DataFrame,
    feature_columns: tuple[str, ...],
    categorical_categories: Mapping[str, tuple[str, ...]],
) -> pd.DataFrame:
    """Prepare inference features with the final model's exact column/category schema."""
    missing_columns = set(feature_columns).difference(features.columns)
    if missing_columns:
        raise ValueError(f"Inference features lack selected columns: {sorted(missing_columns)}")
    frame = _to_lightgbm_frame(features.select(feature_columns))
    for column, categories in categorical_categories.items():
        if column not in frame.columns:
            raise ValueError(f"Categorical schema references absent feature {column}")
        frame[column] = pd.Categorical(frame[column], categories=categories)
    return frame


def cross_validate(configuration: str) -> TrainingResult:
    """Run fold-local feature selection and five-fold LightGBM validation."""
    if configuration not in CONFIGURATIONS:
        raise ValueError(f"Unknown feature configuration: {configuration}")

    model_config = load_model_config()
    feature_spec = load_feature_spec()
    split = load_training_split(configuration)
    folds = stratified_folds(split.labels, model_config.n_splits, model_config.random_seed)
    outcome = evaluate_folds(
        split.features,
        split.labels,
        folds,
        model_config,
        feature_spec.selection,
    )

    fold_aucs = tuple(fold.auc for fold in outcome.folds)
    auc_mean = float(np.mean(fold_aucs))
    auc_std = float(np.std(fold_aucs))
    auc_spread = max(fold_aucs) - min(fold_aucs)
    result = TrainingResult(
        configuration=configuration,
        folds=outcome.folds,
        auc_mean=auc_mean,
        auc_std=auc_std,
        auc_spread=auc_spread,
        oof_auc=outcome.oof_metrics.auc,
        oof_auc_ci_lower=outcome.oof_metrics.auc_ci_lower,
        oof_auc_ci_upper=outcome.oof_metrics.auc_ci_upper,
        oof_pr_auc=outcome.oof_metrics.pr_auc,
        oof_brier=outcome.oof_metrics.brier,
        oof_log_loss=outcome.oof_metrics.log_loss,
        oof_predictions=outcome.oof_predictions,
        feature_importance=outcome.feature_importance,
        mlflow_run_id="",
    )

    if auc_spread > FOLD_AUC_SPREAD_WARNING:
        logger.warning(
            "%s fold AUC spread %.4f exceeds %.4f",
            configuration,
            auc_spread,
            FOLD_AUC_SPREAD_WARNING,
        )
    if not (
        model_config.acceptance["holdout_auc_min"]
        <= result.auc_mean
        <= model_config.acceptance["holdout_auc_max"]
    ):
        logger.warning(
            "%s mean CV AUC %.4f is outside the expected range %.4f-%.4f",
            configuration,
            result.auc_mean,
            model_config.acceptance["holdout_auc_min"],
            model_config.acceptance["holdout_auc_max"],
        )

    leakage_alarm_auc = model_config.acceptance["leakage_alarm_auc"]
    if max(result.auc_mean, result.oof_auc) > leakage_alarm_auc:
        failure_message = (
            f"{configuration} AUC mean {result.auc_mean:.4f}, OOF AUC "
            f"{result.oof_auc:.4f}; at least one exceeds leakage alarm "
            f"{leakage_alarm_auc:.4f}"
        )
        _record_training_run(result, outcome, model_config, None, failure_message)
        raise LeakageAlarmError(failure_message)

    predictions_path = _write_oof_predictions(split, result.oof_predictions, configuration)
    run_id = _record_training_run(result, outcome, model_config, predictions_path, None)
    result = replace(result, mlflow_run_id=run_id)
    logger.info(
        "%s CV AUC %.4f (OOF %.4f, 95%% CI %.4f-%.4f)",
        configuration,
        result.auc_mean,
        result.oof_auc,
        result.oof_auc_ci_lower,
        result.oof_auc_ci_upper,
    )
    return result


def _record_training_run(
    result: TrainingResult,
    outcome: CrossValidationOutcome,
    model_config: ModelConfig,
    oof_path: Path | None,
    failure_message: str | None,
) -> str:
    return log_training_run(
        result,
        outcome.fold_selection,
        source_manifest_path=manifest_path(FEATURE_VERSION, result.configuration),
        model_config=model_config,
        lightgbm_parameters=_lightgbm_parameters(model_config),
        early_stopping_rounds=_early_stopping_rounds(model_config),
        oof_path=oof_path,
        failure_message=failure_message,
    )


def run() -> tuple[TrainingResult, TrainingResult]:
    """Train both configurations, compare them and run full-model ablation."""
    full_result = cross_validate("full")
    no_ext_result = cross_validate("no_ext_source")
    auc_delta = full_result.auc_mean - no_ext_result.auc_mean
    log_configuration_comparison(full_result, no_ext_result, auc_delta)

    model_config = load_model_config()
    feature_spec = load_feature_spec()
    full_split = load_training_split("full")
    folds = stratified_folds(full_split.labels, model_config.n_splits, model_config.random_seed)

    def evaluate_without_feature(
        features: pl.DataFrame,
        labels: pl.Series,
        shared_folds: Folds,
    ) -> tuple[float, ...]:
        outcome = evaluate_folds(
            features,
            labels,
            shared_folds,
            model_config,
            feature_spec.selection,
        )
        return tuple(fold.auc for fold in outcome.folds)

    from hcr.quality.leakage_checks import ABLATION_TOP_FEATURES, run_ablation

    ablation_results = run_ablation(
        frame=full_split.features,
        labels=full_split.labels,
        feature_importance=full_result.feature_importance,
        folds=folds,
        full_auc=full_result.auc_mean,
        evaluate_without_feature=evaluate_without_feature,
        top_n=ABLATION_TOP_FEATURES,
    )
    ablation_path = _write_ablation_results(ablation_results, "full")
    log_ablation_run(ablation_results, ablation_path, full_result, model_config)
    return full_result, no_ext_result


def main() -> None:
    """Run Task 9 and return a non-zero process status on a leakage alarm."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        run()
    except LeakageAlarmError as error:
        logger.exception("Training stopped by the leakage alarm")
        raise SystemExit(1) from error


def _to_lightgbm_frame(frame: pl.DataFrame) -> pd.DataFrame:
    boolean_columns = [column for column, dtype in frame.schema.items() if dtype == pl.Boolean]
    if boolean_columns:
        frame = frame.with_columns(pl.col(boolean_columns).cast(pl.Float64))
    return frame.to_pandas()


def evaluate_folds(
    features: pl.DataFrame,
    labels: pl.Series,
    folds: Folds,
    model_config: ModelConfig,
    selection_settings: Mapping[str, object],
) -> CrossValidationOutcome:
    """Fit all folds and collect train-only feature selection diagnostics."""
    oof_predictions = np.full(len(labels), np.nan, dtype=np.float64)
    assigned = np.zeros(len(labels), dtype=np.bool_)
    fold_results: list[FoldResult] = []
    selection_records: list[dict[str, object]] = []
    importance_totals: dict[str, float] = {}

    for fold_index, (train_positions, valid_positions) in enumerate(folds):
        train_rows = train_positions.tolist()
        valid_rows = valid_positions.tolist()
        train_raw = features[train_rows]
        valid_raw = features[valid_rows]
        selected_train, selection_report = apply_selection(
            train_raw,
            seed=model_config.random_seed,
            max_null_fraction=_numeric_setting(selection_settings, "max_null_fraction"),
            drop_constant_columns=_boolean_setting(selection_settings, "drop_constant_columns"),
            max_absolute_correlation=_numeric_setting(
                selection_settings, "max_absolute_correlation"
            ),
            correlation_sample_rows=_integer_setting(selection_settings, "correlation_sample_rows"),
        )
        if not selected_train.columns:
            raise ValueError(f"Feature selection removed every column in fold {fold_index + 1}")
        selected_valid = valid_raw.select(selected_train.columns)
        train_labels = labels[train_rows]
        valid_labels = labels[valid_rows]
        fold_result, probabilities, importance = train_single_fold(
            selected_train,
            train_labels,
            selected_valid,
            valid_labels,
            lightgbm_params=_lightgbm_parameters(model_config),
            early_stopping_rounds=_early_stopping_rounds(model_config),
            fold_index=fold_index,
        )
        if assigned[valid_positions].any():
            raise ValueError(f"Validation rows overlap at fold {fold_index + 1}")
        oof_predictions[valid_positions] = probabilities
        assigned[valid_positions] = True
        fold_results.append(fold_result)
        for column, value in importance.items():
            importance_totals[column] = importance_totals.get(column, 0.0) + value
        selection_records.append(
            {
                "fold": fold_index + 1,
                "selected_columns": selected_train.columns,
                "selection": asdict(selection_report),
            }
        )

    if not assigned.all() or not np.isfinite(oof_predictions).all():
        raise ValueError("Out-of-fold predictions are missing or non-finite")
    average_importance = {
        column: importance_totals[column] / len(fold_results)
        for column in sorted(importance_totals)
    }
    oof_metrics = compute_metrics(oof_predictions, labels.cast(pl.Int64).to_numpy())
    return CrossValidationOutcome(
        folds=tuple(fold_results),
        oof_predictions=oof_predictions,
        oof_metrics=oof_metrics,
        feature_importance=average_importance,
        fold_selection=tuple(selection_records),
    )


def _lightgbm_parameters(model_config: ModelConfig) -> dict[str, object]:
    """Return estimator parameters without callback-only configuration."""
    parameters = dict(model_config.lightgbm_params)
    parameters.pop(EARLY_STOPPING_PARAMETER, None)
    parameters["random_state"] = model_config.random_seed
    return parameters


def _early_stopping_rounds(model_config: ModelConfig) -> int:
    """Read and validate the callback-only early stopping setting."""
    value = model_config.lightgbm_params.get(EARLY_STOPPING_PARAMETER)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"LightGBM {EARLY_STOPPING_PARAMETER} must be an integer")
    if value < 1:
        raise ValueError(f"LightGBM {EARLY_STOPPING_PARAMETER} must be positive")
    return value


def _numeric_setting(settings: Mapping[str, object], name: str) -> float:
    """Read a numeric selection setting without accepting booleans as numbers."""
    value = settings.get(name)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"Feature selection setting {name} must be numeric")
    return float(value)


def _integer_setting(settings: Mapping[str, object], name: str) -> int:
    """Read an integer selection setting without accepting booleans."""
    value = settings.get(name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"Feature selection setting {name} must be an integer")
    return value


def _boolean_setting(settings: Mapping[str, object], name: str) -> bool:
    """Read a boolean selection setting."""
    value = settings.get(name)
    if not isinstance(value, bool):
        raise TypeError(f"Feature selection setting {name} must be boolean")
    return value


def _write_oof_predictions(
    split: TrainingSplit,
    probabilities: npt.NDArray[np.float64],
    configuration: str,
) -> Path:
    """Persist aligned identifiers, observed labels and OOF probabilities."""
    destination = ensure_parent(oof_predictions_path(FEATURE_VERSION, configuration))
    predictions = pl.DataFrame(
        {
            ID_COLUMN: split.identifiers,
            LABEL_COLUMN: split.labels,
            OOF_PROBABILITY_COLUMN: probabilities,
        }
    )
    predictions.write_parquet(destination, compression="zstd")
    logger.info("Wrote %s OOF predictions to %s", predictions.height, destination)
    return destination


def _write_ablation_results(
    results: tuple[AblationResult, ...],
    configuration: str,
) -> Path:
    """Persist the feature-ablation table under the models artifact directory."""
    destination = ensure_parent(ablation_results_path(FEATURE_VERSION, configuration))
    rows = [asdict(result) for result in results]
    pl.DataFrame(rows).write_parquet(destination, compression="zstd")
    logger.info("Wrote %s ablation results to %s", len(rows), destination)
    return destination


if __name__ == "__main__":
    main()
