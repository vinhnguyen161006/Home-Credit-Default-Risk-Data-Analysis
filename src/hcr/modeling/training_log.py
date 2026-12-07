"""Record cross-validated training in MLflow under fixed names.

The names of runs, tags, parameters and metrics are the contract between training and
everything downstream: calibration finds the passed run by its tags, the frozen model
reads its CV AUC by metric name, and the README generator reads runs by name. Keeping
them in one module means a rename breaks loudly at import rather than silently at the
next MLflow search.

A run that trips the leakage alarm is still logged, then ended by raising
LeakageAlarmError inside the run context, so MLflow marks it failed instead of leaving a
plausible-looking finished run behind.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from typing import TYPE_CHECKING, Final

import mlflow

from hcr.config import (
    FEATURE_VERSION,
    LABEL_COLUMN,
    mlflow_experiment_name,
    mlflow_tracking_uri,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from hcr.config import ModelConfig
    from hcr.modeling.train import TrainingResult
    from hcr.quality.leakage_checks import AblationResult

logger = logging.getLogger(__name__)

FEATURE_SELECTION_ARTIFACT: Final = "fold_feature_selection.json"
FOLD_METRICS_ARTIFACT: Final = "fold_metrics.json"
FEATURE_IMPORTANCE_ARTIFACT: Final = "feature_importance.json"
TRAINING_FEATURE_MANIFEST: Final = "training_feature_manifest.json"
TRAINING_ABLATION_ARTIFACT: Final = "ablation_results.json"
TAG_CONFIGURATION: Final = "model_configuration"
TAG_TRAINING_VERDICT: Final = "training_verdict"
PARAM_FEATURE_VERSION: Final = "feature_version"
PARAM_FOLD_COUNT: Final = "n_splits"
PARAM_RANDOM_SEED: Final = "random_seed"
METRIC_AUC_MEAN: Final = "auc_mean"
METRIC_AUC_STD: Final = "auc_std"
METRIC_AUC_SPREAD: Final = "auc_spread"
METRIC_OOF_AUC: Final = "oof_auc"
METRIC_OOF_AUC_CI_LOWER: Final = "oof_auc_ci_lower"
METRIC_OOF_AUC_CI_UPPER: Final = "oof_auc_ci_upper"
METRIC_OOF_PR_AUC: Final = "oof_pr_auc"
METRIC_OOF_BRIER: Final = "oof_brier"
METRIC_OOF_LOG_LOSS: Final = "oof_log_loss"
METRIC_CONFIGURATION_AUC_DELTA: Final = "full_minus_no_ext_source_auc"
TRAINING_RUN_PREFIX: Final = "lightgbm"
COMPARISON_RUN_NAME: Final = "lightgbm_configuration_comparison"
ABLATION_RUN_NAME: Final = "lightgbm_feature_ablation"
EARLY_STOPPING_PARAMETER: Final = "early_stopping_rounds"


class LeakageAlarmError(Exception):
    """Raised when cross-validated AUC exceeds the configured leakage alarm."""


def training_metrics(result: TrainingResult) -> dict[str, float]:
    """Return the scalar metrics recorded for one training run."""
    metrics = {
        METRIC_AUC_MEAN: result.auc_mean,
        METRIC_AUC_STD: result.auc_std,
        METRIC_AUC_SPREAD: result.auc_spread,
        METRIC_OOF_AUC: result.oof_auc,
        METRIC_OOF_AUC_CI_LOWER: result.oof_auc_ci_lower,
        METRIC_OOF_AUC_CI_UPPER: result.oof_auc_ci_upper,
        METRIC_OOF_PR_AUC: result.oof_pr_auc,
        METRIC_OOF_BRIER: result.oof_brier,
        METRIC_OOF_LOG_LOSS: result.oof_log_loss,
    }
    for fold in result.folds:
        metrics[f"auc_fold_{fold.fold_index}"] = fold.auc
        metrics[f"pr_auc_fold_{fold.fold_index}"] = fold.pr_auc
        metrics[f"brier_fold_{fold.fold_index}"] = fold.brier
        metrics[f"best_iteration_fold_{fold.fold_index}"] = float(fold.best_iteration)
    return metrics


def _use_project_experiment() -> None:
    mlflow.set_tracking_uri(mlflow_tracking_uri())
    mlflow.set_experiment(mlflow_experiment_name())


def log_training_run(
    result: TrainingResult,
    fold_selection: tuple[dict[str, object], ...],
    *,
    source_manifest_path: Path,
    model_config: ModelConfig,
    lightgbm_parameters: Mapping[str, object],
    early_stopping_rounds: int,
    oof_path: Path | None,
    failure_message: str | None = None,
) -> str:
    """Record the model, fold details and manifests in MLflow.

    Args:
        result: Cross-validated outcome of one configuration.
        fold_selection: Columns each training fold kept, for the feature manifest.
        source_manifest_path: Manifest of the feature matrix the folds were cut from.
        model_config: Seed and fold count, logged as parameters.
        lightgbm_parameters: Estimator parameters exactly as fitted.
        early_stopping_rounds: Callback setting, logged beside the estimator parameters.
        oof_path: Out-of-fold predictions to attach, or None for a failed run.
        failure_message: Set when the leakage alarm tripped; the run is then marked failed.

    Returns:
        The MLflow run id of a passed run.

    Raises:
        FileNotFoundError: If the feature manifest is missing.
        LeakageAlarmError: If failure_message is set, after the run has been recorded.
    """
    if not source_manifest_path.is_file():
        raise FileNotFoundError(f"Feature manifest is missing: {source_manifest_path}")
    _use_project_experiment()
    run_name = f"{TRAINING_RUN_PREFIX}_{result.configuration}"
    with mlflow.start_run(run_name=run_name) as active_run:
        mlflow.set_tags(
            {
                TAG_CONFIGURATION: result.configuration,
                TAG_TRAINING_VERDICT: "passed" if failure_message is None else "leakage_alarm",
                "sequence_step": "3",
                "validation_strategy": "stratified_kfold",
            }
        )
        parameters: dict[str, str | int | float | bool] = {
            PARAM_FEATURE_VERSION: FEATURE_VERSION,
            PARAM_FOLD_COUNT: model_config.n_splits,
            PARAM_RANDOM_SEED: model_config.random_seed,
            "feature_selection_scope": "training_fold_only",
        }
        parameters.update(
            {
                f"lightgbm.{name}": value
                for name, value in lightgbm_parameters.items()
                if isinstance(value, str | int | float | bool)
            }
        )
        parameters[EARLY_STOPPING_PARAMETER] = early_stopping_rounds
        mlflow.log_params(parameters)
        mlflow.log_metrics(training_metrics(result))
        mlflow.log_dict({"folds": [asdict(fold) for fold in result.folds]}, FOLD_METRICS_ARTIFACT)
        mlflow.log_dict({"folds": list(fold_selection)}, FEATURE_SELECTION_ARTIFACT)
        mlflow.log_dict(result.feature_importance, FEATURE_IMPORTANCE_ARTIFACT)
        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
        mlflow.log_dict(
            {
                "source_manifest": source_manifest,
                "excluded_metadata_columns": [LABEL_COLUMN],
                "selection_scope": "training_fold_only",
                "fold_selection": list(fold_selection),
            },
            TRAINING_FEATURE_MANIFEST,
        )
        if oof_path is not None:
            mlflow.log_artifact(str(oof_path), artifact_path="predictions")
        if failure_message is not None:
            raise LeakageAlarmError(
                f"{failure_message}; MLflow run {active_run.info.run_id} is marked failed"
            )
        run_id = active_run.info.run_id
    return str(run_id)


def log_configuration_comparison(
    full_result: TrainingResult,
    no_ext_result: TrainingResult,
    auc_delta: float,
) -> None:
    """Log the paired AUC difference as a separate MLflow comparison run."""
    _use_project_experiment()
    with mlflow.start_run(run_name=COMPARISON_RUN_NAME):
        mlflow.set_tags(
            {
                "comparison": "full_vs_no_ext_source",
                "full_run_id": full_result.mlflow_run_id,
                "no_ext_source_run_id": no_ext_result.mlflow_run_id,
            }
        )
        mlflow.log_metrics(
            {
                METRIC_CONFIGURATION_AUC_DELTA: auc_delta,
                "full_auc_mean": full_result.auc_mean,
                "no_ext_source_auc_mean": no_ext_result.auc_mean,
            }
        )
    logger.info("Full feature configuration adds %.4f AUC over no_ext_source", auc_delta)


def log_ablation_run(
    results: tuple[AblationResult, ...],
    results_path: Path,
    full_result: TrainingResult,
    model_config: ModelConfig,
) -> None:
    """Record ablation metrics and the result table in a dedicated MLflow run."""
    _use_project_experiment()
    rows = [asdict(result) for result in results]
    with mlflow.start_run(run_name=ABLATION_RUN_NAME) as active_run:
        mlflow.set_tags(
            {
                TAG_CONFIGURATION: "full",
                "parent_training_run_id": full_result.mlflow_run_id,
                "validation_strategy": "same_stratified_folds",
            }
        )
        mlflow.log_params(
            {
                PARAM_FEATURE_VERSION: FEATURE_VERSION,
                PARAM_FOLD_COUNT: model_config.n_splits,
                PARAM_RANDOM_SEED: model_config.random_seed,
                "ablated_feature_count": len(rows),
            }
        )
        mlflow.log_metrics(
            {f"auc_without_{row['removed_feature']}": float(row["auc_without"]) for row in rows}
        )
        mlflow.log_metrics(
            {f"auc_delta_{row['removed_feature']}": float(row["auc_delta"]) for row in rows}
        )
        mlflow.log_dict({"results": rows}, TRAINING_ABLATION_ARTIFACT)
        mlflow.log_artifact(str(results_path), artifact_path="ablation")
        logger.info("Logged feature ablation run %s", active_run.info.run_id)
