"""The frozen model: the one object that holdout evaluation is allowed to load.

Calibration and threshold selection (Task 10) write three artifacts per configuration:
the calibrated classifier with its feature schema, the cost-based threshold, and the
MLflow record of cross-validation. This module joins them into one FrozenModel so a
threshold chosen for one model can never be applied to another model's probabilities.
Holdout scoring, fairness and explanations load the result and tune nothing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import joblib
import mlflow
from mlflow.tracking import MlflowClient

from hcr.config import FEATURE_VERSION, mlflow_experiment_name, mlflow_tracking_uri
from hcr.modeling.calibrated_artifact import CalibratedModelArtifact
from hcr.modeling.pipeline import ESTIMATOR_STEP
from hcr.modeling.train import prepare_lightgbm_frame
from hcr.modeling.training_log import (
    METRIC_AUC_MEAN,
    PARAM_FEATURE_VERSION,
    TAG_CONFIGURATION,
    TAG_TRAINING_VERDICT,
)
from hcr.paths import calibrated_model_path, threshold_selection_path

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
    import pandas as pd
    import polars as pl
    from lightgbm import LGBMClassifier

TRAINING_VERDICT_PASSED: Final = "passed"
MAX_TRAINING_RUNS_SEARCHED: Final = 100


@dataclass(frozen=True)
class FrozenModel:
    """A calibrated model with its decision threshold, fixed for evaluation.

    Attributes:
        configuration: Feature configuration, full or no_ext_source.
        model_version: Version label written to Fact_Application.Model_Version.
        artifact: Calibrated classifier plus the feature schema it was fitted on.
        threshold: Approve when the calibrated probability is below this value.
        cv_auc: Cross-validated AUC, compared against the holdout AUC.
        training_run_id: MLflow run that produced the cross-validation result.
    """

    configuration: str
    model_version: str
    artifact: CalibratedModelArtifact
    threshold: float
    cv_auc: float
    training_run_id: str

    @property
    def estimator(self) -> LGBMClassifier:
        """Return the uncalibrated LightGBM estimator, used for explanations."""
        base = self.artifact.classifier.calibrated_classifiers_[0].estimator.estimator
        estimator: LGBMClassifier = base.named_steps[ESTIMATOR_STEP]
        return estimator

    def prepare(self, features: pl.DataFrame) -> pd.DataFrame:
        """Select the fitted columns and restore the training category lists.

        A category absent from training becomes missing, which LightGBM routes down the
        learned missing branch instead of failing.

        Raises:
            ValueError: If a fitted column is absent from the input.
        """
        return prepare_lightgbm_frame(
            features,
            self.artifact.feature_columns,
            self.artifact.categorical_categories,
        )

    def calibrated_probabilities(self, features: pl.DataFrame) -> npt.NDArray[np.float64]:
        """Return calibrated default probabilities, the figures every report uses."""
        return self.artifact.predict_proba(features)[:, 1]


def load_frozen_model(configuration: str) -> FrozenModel:
    """Join the Task 10 artifacts for one configuration into a FrozenModel.

    Raises:
        FileNotFoundError: If calibration or threshold selection has not run, or no
            successful training run exists in MLflow.
        TypeError: If the calibrated model file holds anything else.
    """
    model_path = calibrated_model_path(FEATURE_VERSION, configuration)
    threshold_path = threshold_selection_path(FEATURE_VERSION, configuration)
    for required in (model_path, threshold_path):
        if not required.is_file():
            raise FileNotFoundError(f"{required} is missing; run Task 10 first")
    artifact = joblib.load(model_path)
    if not isinstance(artifact, CalibratedModelArtifact):
        raise TypeError(f"{model_path} holds {type(artifact).__name__}")
    selection = json.loads(threshold_path.read_text(encoding="utf-8"))
    run_id, metrics = latest_training_run(configuration)
    return FrozenModel(
        configuration=configuration,
        model_version=FEATURE_VERSION,
        artifact=artifact,
        threshold=float(selection["selected"]["threshold"]),
        cv_auc=metrics[METRIC_AUC_MEAN],
        training_run_id=run_id,
    )


def latest_training_run(configuration: str) -> tuple[str, dict[str, float]]:
    """Return the id and metrics of the latest passed Task 9 training run.

    Raises:
        FileNotFoundError: If no passed run for the current feature version logged
            its mean CV AUC.
    """
    mlflow.set_tracking_uri(mlflow_tracking_uri())
    client = MlflowClient()
    experiment = client.get_experiment_by_name(mlflow_experiment_name())
    if experiment is None:
        raise FileNotFoundError("The Task 9 MLflow experiment does not exist")
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=(
            f"tags.{TAG_CONFIGURATION} = '{configuration}' "
            f"and tags.{TAG_TRAINING_VERDICT} = '{TRAINING_VERDICT_PASSED}'"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=MAX_TRAINING_RUNS_SEARCHED,
    )
    for run in runs:
        metrics = dict(run.data.metrics)
        is_current = run.data.params.get(PARAM_FEATURE_VERSION) == FEATURE_VERSION
        if is_current and METRIC_AUC_MEAN in metrics:
            return run.info.run_id, metrics
    raise FileNotFoundError(f"No passed training run with {METRIC_AUC_MEAN} for {configuration}")
