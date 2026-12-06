"""Focused tests for calibration behavior."""

from pathlib import Path

import joblib
import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from hcr.modeling.calibrate import fit_calibrator, reliability_curve, verify_calibration
from hcr.modeling.calibrated_artifact import CalibratedModelArtifact

ROW_COUNT = 400
POSITIVE_ROWS = 32
RELIABILITY_BINS = 20


def _calibration_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = np.array([0] * (ROW_COUNT - POSITIVE_ROWS) + [1] * POSITIVE_ROWS, dtype=np.int64)
    probabilities = np.where(labels == 1, 0.2, 0.1).astype(np.float64)
    identifiers = np.arange(ROW_COUNT, dtype=np.int64)
    return probabilities, labels, identifiers


def test_calibration_leaves_auc_unchanged() -> None:
    probabilities, labels, _ = _calibration_data()
    result = verify_calibration(
        probabilities,
        np.where(labels == 1, 1.0, 0.0),
        labels,
    )
    assert result.auc_before == result.auc_after == 1.0


def test_calibration_allows_small_auc_change_from_isotonic_ties() -> None:
    labels = np.array([0] * 368 + [1] * 32, dtype=np.int64)
    probabilities_before = np.array([0.01] * 368 + [0.02] * 32, dtype=np.float64)
    probabilities_after = np.array(
        [0.08] * 367 + [0.09, 0.09] + [0.9] * 31,
        dtype=np.float64,
    )

    result = verify_calibration(probabilities_before, probabilities_after, labels)

    assert 0 < abs(result.auc_before - result.auc_after) <= 0.001
    assert result.brier_after < result.brier_before


def test_calibration_improves_brier_score() -> None:
    probabilities, labels, _ = _calibration_data()
    result = verify_calibration(
        probabilities,
        np.where(labels == 1, 1.0, 0.0),
        labels,
    )
    assert result.brier_after < result.brier_before


def test_calibration_closes_gap_between_mean_prediction_and_base_rate() -> None:
    probabilities, labels, _ = _calibration_data()
    result = verify_calibration(
        probabilities,
        np.where(labels == 1, 1.0, 0.0),
        labels,
    )
    before_gap = abs(result.mean_predicted_before - result.observed_rate)
    after_gap = abs(result.mean_predicted_after - result.observed_rate)
    assert after_gap < before_gap


def test_calibration_fold_is_disjoint_from_training_rows() -> None:
    model = Pipeline([("classifier", LogisticRegression())])
    model.fit(np.array([[0.0], [1.0], [2.0], [3.0]]), np.array([0, 0, 1, 1]))
    with pytest.raises(ValueError, match="overlap"):
        fit_calibrator(
            model,
            np.array([[4.0], [5.0]]),
            np.array([0, 1]),
            np.array([1, 2, 3]),
            np.array([3, 4]),
        )


def test_calibrator_does_not_refit_the_base_model() -> None:
    model = Pipeline([("classifier", LogisticRegression())])
    train_x = np.array([[0.0], [1.0], [2.0], [3.0]])
    train_y = np.array([0, 0, 1, 1])
    model.fit(train_x, train_y)
    coefficients_before = model.named_steps["classifier"].coef_.copy()
    calibration_x = np.arange(100, dtype=np.float64).reshape(-1, 1)
    calibration_y = np.array([0, 1] * 50, dtype=np.int64)
    calibrated = fit_calibrator(
        model,
        calibration_x,
        calibration_y,
        np.arange(4, dtype=np.int64),
        np.arange(4, 104, dtype=np.int64),
    )
    np.testing.assert_array_equal(model.named_steps["classifier"].coef_, coefficients_before)
    assert calibrated.predict_proba(calibration_x).shape == (100, 2)


def test_calibrated_model_artifact_can_be_loaded_for_inference(tmp_path: Path) -> None:
    model = Pipeline([("classifier", LogisticRegression())])
    model.fit(np.array([[0.0], [1.0], [2.0], [3.0]]), np.array([0, 0, 1, 1]))
    calibration_x = np.arange(100, dtype=np.float64).reshape(-1, 1)
    calibration_y = np.array([0, 1] * 50, dtype=np.int64)
    calibrated_classifier = fit_calibrator(
        model,
        calibration_x,
        calibration_y,
        np.arange(4, dtype=np.int64),
        np.arange(4, 104, dtype=np.int64),
    )
    artifact = CalibratedModelArtifact(
        classifier=calibrated_classifier,
        feature_columns=("feature",),
        categorical_categories={},
    )
    artifact_path = tmp_path / "calibrated_model.joblib"
    joblib.dump(artifact, artifact_path)

    restored_artifact = joblib.load(artifact_path)
    probabilities = restored_artifact.predict_proba(pl.DataFrame({"feature": [0.2, 0.8]}))

    assert probabilities.shape == (2, 2)


def test_reliability_curve_uses_quantile_bins() -> None:
    probabilities = np.linspace(0.01, 0.99, ROW_COUNT)
    labels = np.tile(np.array([0, 1], dtype=np.int64), ROW_COUNT // 2)
    _, _, counts = reliability_curve(probabilities, labels, bins=RELIABILITY_BINS)
    assert counts.max() - counts.min() <= 1


def test_reliability_curve_returns_bin_counts() -> None:
    probabilities = np.linspace(0.01, 0.99, ROW_COUNT)
    labels = np.tile(np.array([0, 1], dtype=np.int64), ROW_COUNT // 2)
    mean_probability, observed_rate, counts = reliability_curve(
        probabilities, labels, bins=RELIABILITY_BINS
    )
    assert len(mean_probability) == len(observed_rate) == len(counts) == RELIABILITY_BINS
    assert int(counts.sum()) == ROW_COUNT


def test_calibrated_probabilities_stay_in_unit_interval() -> None:
    model = Pipeline([("classifier", LogisticRegression())])
    model.fit(np.array([[0.0], [1.0], [2.0], [3.0]]), np.array([0, 0, 1, 1]))
    calibration_x = np.arange(100, dtype=np.float64).reshape(-1, 1)
    calibration_y = np.array([0, 1] * 50, dtype=np.int64)
    calibrated = fit_calibrator(
        model,
        calibration_x,
        calibration_y,
        np.arange(4, dtype=np.int64),
        np.arange(4, 104, dtype=np.int64),
    )
    probabilities = calibrated.predict_proba(calibration_x)[:, 1]
    assert ((probabilities >= 0.0) & (probabilities <= 1.0)).all()


def test_fit_calibrator_rejects_small_calibration_sample() -> None:
    model = Pipeline([("classifier", LogisticRegression())])
    model.fit(np.array([[0.0], [1.0], [2.0], [3.0]]), np.array([0, 0, 1, 1]))
    with pytest.raises(ValueError, match="at least"):
        fit_calibrator(
            model,
            pl.DataFrame({"feature": [0.0, 1.0]}),
            pl.Series([0, 1]),
            np.array([0, 1, 2, 3]),
            np.array([4, 5]),
        )
