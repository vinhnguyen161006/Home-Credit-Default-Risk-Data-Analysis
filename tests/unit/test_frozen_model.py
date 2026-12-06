"""The frozen model contract that holdout evaluation and explanations load."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import joblib
import numpy as np
import polars as pl
import pytest

from hcr.modeling.frozen import load_frozen_model, save_frozen_model

if TYPE_CHECKING:
    from pathlib import Path

    from conftest import FrozenCase

UNSEEN_CONTRACT_TYPE: Final = "Consumer loans"


def test_frozen_model_round_trips_through_disk(frozen_case: FrozenCase, tmp_path: Path) -> None:
    destination = save_frozen_model(frozen_case.model, tmp_path / "frozen.joblib")
    reloaded = load_frozen_model(destination)
    np.testing.assert_allclose(
        reloaded.calibrated_probabilities(frozen_case.features),
        frozen_case.model.calibrated_probabilities(frozen_case.features),
    )
    assert reloaded.threshold == frozen_case.model.threshold


def test_frozen_model_load_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Task 10"):
        load_frozen_model(tmp_path / "absent.joblib")


def test_frozen_model_load_rejects_other_objects(tmp_path: Path) -> None:
    destination = tmp_path / "other.joblib"
    joblib.dump({"threshold": 0.1}, destination)
    with pytest.raises(TypeError, match="FrozenModel"):
        load_frozen_model(destination)


def test_frozen_model_rejects_missing_feature_column(frozen_case: FrozenCase) -> None:
    with pytest.raises(ValueError, match="APP_NOISE"):
        frozen_case.model.calibrated_probabilities(frozen_case.features.drop("APP_NOISE"))


def test_frozen_model_scores_unseen_category_without_error(frozen_case: FrozenCase) -> None:
    unseen = frozen_case.features.head(1).with_columns(
        pl.lit(UNSEEN_CONTRACT_TYPE).alias("NAME_CONTRACT_TYPE")
    )
    assert np.isfinite(frozen_case.model.calibrated_probabilities(unseen)).all()


def test_frozen_model_calibrated_probabilities_lie_in_unit_interval(
    frozen_case: FrozenCase,
) -> None:
    probabilities = frozen_case.model.calibrated_probabilities(frozen_case.features)
    assert probabilities.min() >= 0.0
    assert probabilities.max() <= 1.0
