"""The frozen model contract that holdout evaluation and explanations load."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Final

import joblib
import numpy as np
import polars as pl
import pytest

from hcr.modeling import frozen
from hcr.modeling.frozen import load_frozen_model

if TYPE_CHECKING:
    from pathlib import Path

    from conftest import FrozenCase

UNSEEN_CONTRACT_TYPE: Final = "Consumer loans"
STORED_THRESHOLD: Final = 0.123
STORED_RUN_ID: Final = "run-1"
STORED_CV_AUC: Final = 0.79


@pytest.fixture
def stored_artifacts(
    frozen_case: FrozenCase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = tmp_path / "calibrated.joblib"
    threshold_path = tmp_path / "threshold.json"
    joblib.dump(frozen_case.model.artifact, model_path)
    threshold_path.write_text(json.dumps({"selected": {"threshold": STORED_THRESHOLD}}))
    monkeypatch.setattr(frozen, "calibrated_model_path", lambda *_: model_path)
    monkeypatch.setattr(frozen, "threshold_selection_path", lambda *_: threshold_path)
    monkeypatch.setattr(
        frozen,
        "latest_training_run",
        lambda _: (STORED_RUN_ID, {frozen.METRIC_AUC_MEAN: STORED_CV_AUC}),
    )


@pytest.mark.usefixtures("stored_artifacts")
def test_frozen_model_joins_task_10_artifacts(frozen_case: FrozenCase) -> None:
    loaded = load_frozen_model("full")
    np.testing.assert_allclose(
        loaded.calibrated_probabilities(frozen_case.features),
        frozen_case.model.calibrated_probabilities(frozen_case.features),
    )
    assert loaded.threshold == STORED_THRESHOLD
    assert loaded.training_run_id == STORED_RUN_ID
    assert loaded.cv_auc == STORED_CV_AUC


def test_frozen_model_load_rejects_missing_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(frozen, "calibrated_model_path", lambda *_: tmp_path / "absent.joblib")
    with pytest.raises(FileNotFoundError, match="Task 10"):
        load_frozen_model("full")


@pytest.mark.usefixtures("stored_artifacts")
def test_frozen_model_load_rejects_other_objects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = tmp_path / "other.joblib"
    joblib.dump({"threshold": 0.1}, other)
    monkeypatch.setattr(frozen, "calibrated_model_path", lambda *_: other)
    with pytest.raises(TypeError, match="dict"):
        load_frozen_model("full")


def test_frozen_model_exposes_lightgbm_estimator(frozen_case: FrozenCase) -> None:
    assert hasattr(frozen_case.model.estimator, "booster_")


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
