"""Fixture-based tests for the Task 9 training workflow."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hcr.config import load_feature_spec, load_model_config
from hcr.modeling import train
from hcr.quality.leakage_checks import run_ablation


def test_stratified_folds_preserve_class_rates_and_disjoint_identifiers() -> None:
    identifiers = pl.Series("SK_ID_CURR", range(1000, 1050))
    labels = pl.Series("TARGET", [int(index % 5 == 0) for index in range(50)])

    folds = train.stratified_folds(labels, n_splits=5, random_seed=42)

    validation_ids = []
    for train_positions, valid_positions in folds:
        train_ids = set(identifiers[train_positions.tolist()].to_list())
        valid = identifiers[valid_positions.tolist()]
        valid_labels = labels[valid_positions.tolist()]
        assert train_ids.isdisjoint(valid.to_list())
        assert valid.len() == 10
        assert int(valid_labels.sum()) == 2
        validation_ids.extend(valid.to_list())

    assert sorted(validation_ids) == identifiers.to_list()


def test_load_training_split_excludes_holdout_and_sorts_ids(
    tmp_path: Path,
    monkeypatch,
) -> None:
    feature_path = tmp_path / "features.parquet"
    application_path = tmp_path / "application.parquet"
    holdout_path = tmp_path / "holdout.parquet"
    identifiers = list(range(30, 0, -1))
    labels = [int(identifier % 3 == 0) for identifier in identifiers]
    pl.DataFrame(
        {
            "SK_ID_CURR": identifiers,
            "TARGET": [1 - label for label in labels],
            "APP_FEATURE": [float(identifier) for identifier in identifiers],
        }
    ).write_parquet(feature_path)
    pl.DataFrame({"SK_ID_CURR": identifiers, "TARGET": labels}).write_parquet(application_path)
    holdout_identifiers = [6, 18]
    pl.DataFrame({"SK_ID_CURR": holdout_identifiers}).write_parquet(holdout_path)
    monkeypatch.setattr(train, "features_path", lambda _version, _configuration: feature_path)
    monkeypatch.setattr(train, "silver_path", lambda _table: application_path)
    monkeypatch.setattr(train, "holdout_ids_path", lambda: holdout_path)

    split = train.load_training_split("full", expected_rows=28)

    assert split.identifiers.to_list() == sorted(set(identifiers) - set(holdout_identifiers))
    assert set(split.identifiers.to_list()).isdisjoint(holdout_identifiers)
    assert split.features.columns == ["APP_FEATURE"]
    assert split.labels.to_list() == [
        int(identifier % 3 == 0) for identifier in split.identifiers.to_list()
    ]


def test_train_single_fold_fits_categorical_features_and_returns_probabilities() -> None:
    labels = [int(index % 4 == 0) for index in range(60)]
    frame = pl.DataFrame(
        {
            "NUMERIC_FEATURE": [float(index) for index in range(60)],
            "CATEGORY_FEATURE": ["A" if index % 3 else "B" for index in range(60)],
            "BOOLEAN_FEATURE": [None if index % 7 == 0 else index % 2 == 0 for index in range(60)],
        }
    )
    train_positions = list(range(40))
    valid_positions = list(range(40, 60))

    fold, probabilities, importance = train.train_single_fold(
        frame[train_positions],
        pl.Series(labels[:40]),
        frame[valid_positions],
        pl.Series(labels[40:]),
        lightgbm_params={
            "objective": "binary",
            "metric": "auc",
            "n_estimators": 20,
            "num_leaves": 3,
            "min_child_samples": 2,
            "min_child_weight": 0.0,
            "verbosity": -1,
            "n_jobs": 1,
        },
        early_stopping_rounds=3,
        fold_index=0,
    )

    assert fold.fold_index == 0
    assert fold.train_rows == 40
    assert fold.valid_rows == 20
    assert fold.best_iteration >= 1
    assert probabilities.shape == (20,)
    assert np.isfinite(probabilities).all()
    assert set(importance) == set(frame.columns)
    assert sum(importance.values()) == pytest.approx(1.0)


def test_final_estimator_preserves_categorical_schema_for_inference() -> None:
    labels = pl.Series("TARGET", [int(index % 4 == 0) for index in range(80)])
    features = pl.DataFrame(
        {
            "NUMERIC_FEATURE": [float(index) for index in range(80)],
            "CATEGORY_FEATURE": ["A" if index % 3 else "B" for index in range(80)],
        }
    )
    model_config = replace(
        load_model_config(),
        lightgbm_params={
            "objective": "binary",
            "metric": "auc",
            "n_estimators": 10,
            "num_leaves": 3,
            "min_child_samples": 2,
            "min_child_weight": 0.0,
            "verbosity": -1,
            "n_jobs": 1,
        },
    )

    estimator, feature_columns, categorical_categories = train.fit_final_estimator(
        features,
        labels,
        model_config=model_config,
        selection_settings=load_feature_spec().selection,
        n_estimators=10,
    )
    inference_frame = train.prepare_lightgbm_frame(
        features.slice(0, 10),
        feature_columns,
        categorical_categories,
    )

    assert categorical_categories == {"CATEGORY_FEATURE": ("B", "A")}
    assert estimator.predict_proba(inference_frame).shape == (10, 2)


def test_run_ablation_uses_gain_ranked_features_and_the_same_folds() -> None:
    frame = pl.DataFrame(
        {
            "FEATURE_A": list(range(8)),
            "FEATURE_B": list(reversed(range(8))),
        }
    )
    labels = pl.Series([0, 1, 0, 1, 0, 1, 0, 1])
    folds = (
        (np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7])),
        (np.array([4, 5, 6, 7]), np.array([0, 1, 2, 3])),
    )
    calls = []

    def evaluate_without_feature(
        reduced_frame: pl.DataFrame,
        observed_labels: pl.Series,
        shared_folds: train.Folds,
    ) -> tuple[float, ...]:
        calls.append((reduced_frame.columns, observed_labels, shared_folds))
        return (0.65, 0.65) if "FEATURE_A" not in reduced_frame.columns else (0.71, 0.71)

    results = run_ablation(
        frame=frame,
        labels=labels,
        feature_importance={"FEATURE_B": 0.2, "FEATURE_A": 0.8},
        folds=folds,
        full_auc=0.72,
        evaluate_without_feature=evaluate_without_feature,
        top_n=2,
    )

    assert [result.removed_feature for result in results] == ["FEATURE_A", "FEATURE_B"]
    assert results[0].auc_delta == pytest.approx(0.07)
    assert results[0].review_required
    assert results[1].auc_delta == pytest.approx(0.01)
    assert not results[1].review_required
    assert all(call[2] is folds for call in calls)
    assert calls[0][0] == ["FEATURE_B"]
    assert calls[1][0] == ["FEATURE_A"]
