"""Inference wrapper for calibrated models and their fitted feature schemas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from sklearn.calibration import CalibratedClassifierCV

from hcr.modeling.train import prepare_lightgbm_frame

if TYPE_CHECKING:
    import numpy.typing as npt


@dataclass(frozen=True)
class CalibratedModelArtifact:
    """Fitted calibrated classifier plus the feature schema required at inference."""

    classifier: CalibratedClassifierCV
    feature_columns: tuple[str, ...]
    categorical_categories: dict[str, tuple[str, ...]]

    def predict_proba(self, features: pl.DataFrame) -> npt.NDArray[np.float64]:
        """Return calibrated class probabilities for an unmodified feature frame."""
        prepared = prepare_lightgbm_frame(
            features,
            self.feature_columns,
            self.categorical_categories,
        )
        return np.asarray(self.classifier.predict_proba(prepared), dtype=np.float64)
