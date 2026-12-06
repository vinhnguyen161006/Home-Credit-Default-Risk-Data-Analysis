"""The frozen model: the one artifact that holdout evaluation is allowed to load.

Calibration (Task 10) fits the final estimator, its isotonic calibrator and the
cost-based threshold, then saves all three together as one FrozenModel. Holdout
scoring, fairness and explanations load that file and tune nothing. Keeping the three
decisions in a single artifact means a threshold chosen for one model can never be
applied to another model's probabilities by mistake.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np
import pandas as pd
import polars as pl

from hcr.paths import ensure_parent

if TYPE_CHECKING:
    from pathlib import Path

    import numpy.typing as npt


@dataclass(frozen=True)
class FrozenModel:
    """A fitted model with its calibrator and decision threshold, fixed for evaluation.

    Attributes:
        configuration: Feature configuration, full or no_ext_source.
        model_version: Version label written to Fact_Application.Model_Version.
        feature_columns: Columns the estimator was fitted on, in fitting order.
        categories: Category list per categorical column, as seen in training.
        estimator: Fitted LightGBM classifier, uncalibrated, used for explanations.
        calibrator: Fitted isotonic regression mapping raw to calibrated probability.
        threshold: Approve when the calibrated probability is below this value.
        cv_auc: Cross-validated AUC, compared against the holdout AUC.
        training_run_id: MLflow run that produced the estimator.
    """

    configuration: str
    model_version: str
    feature_columns: tuple[str, ...]
    categories: dict[str, tuple[str, ...]]
    estimator: Any
    calibrator: Any
    threshold: float
    cv_auc: float
    training_run_id: str

    def prepare(self, features: pl.DataFrame) -> pd.DataFrame:
        """Select the fitted columns and restore the training category lists.

        A category absent from training becomes missing, which LightGBM routes down the
        learned missing branch instead of failing.

        Raises:
            ValueError: If a fitted column is absent from the input.
        """
        missing = [column for column in self.feature_columns if column not in features.columns]
        if missing:
            raise ValueError(f"Features are missing fitted columns: {missing}")
        prepared = to_lightgbm_frame(features.select(self.feature_columns))
        for column, categories in self.categories.items():
            prepared[column] = pd.Categorical(prepared[column], categories=list(categories))
        return prepared

    def raw_probabilities(self, features: pl.DataFrame) -> npt.NDArray[np.float64]:
        """Return the uncalibrated estimator probabilities."""
        return np.asarray(
            self.estimator.predict_proba(self.prepare(features))[:, 1], dtype=np.float64
        )

    def calibrated_probabilities(self, features: pl.DataFrame) -> npt.NDArray[np.float64]:
        """Return calibrated default probabilities, the figures every report uses."""
        return np.asarray(
            self.calibrator.predict(self.raw_probabilities(features)), dtype=np.float64
        )


def to_lightgbm_frame(frame: pl.DataFrame) -> pd.DataFrame:
    """Convert a Polars feature frame to the pandas frame LightGBM consumes.

    Booleans become floats so LightGBM treats them as numeric splits rather than
    rejecting the object dtype pandas would otherwise assign when nulls are present.
    """
    boolean_columns = [column for column, dtype in frame.schema.items() if dtype == pl.Boolean]
    if boolean_columns:
        frame = frame.with_columns(pl.col(boolean_columns).cast(pl.Float64))
    return frame.to_pandas()


def save_frozen_model(model: FrozenModel, destination: Path) -> Path:
    """Write the frozen model and return its path."""
    joblib.dump(model, ensure_parent(destination))
    return destination


def load_frozen_model(source: Path) -> FrozenModel:
    """Read a frozen model written by save_frozen_model.

    Raises:
        FileNotFoundError: If calibration has not produced the artifact yet.
        TypeError: If the file holds anything other than a FrozenModel.
    """
    if not source.is_file():
        raise FileNotFoundError(f"{source} is missing; run Task 10 calibration first")
    loaded = joblib.load(source)
    if not isinstance(loaded, FrozenModel):
        raise TypeError(f"{source} holds {type(loaded).__name__}, expected FrozenModel")
    return loaded
