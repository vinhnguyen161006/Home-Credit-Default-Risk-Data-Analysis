"""SHAP explanations and their aggregation to source variable and feature family."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np
import pytest

from hcr.evaluation.explain import (
    aggregate_to_family,
    aggregate_to_source_variable,
    build_contributions,
    classify_family,
    compute_shap_values,
    explain_single_application,
)

if TYPE_CHECKING:
    from conftest import FrozenCase

SEED: Final = 42
SAMPLE_ROWS: Final = 300
TOP_N: Final = 2
HAND_SHAP: Final = ((1.0, -2.0, 0.5), (3.0, 0.0, -0.5))
HAND_COLUMNS: Final = (
    "BURO_AMT_CREDIT_SUM_MEAN",
    "APP_CREDIT_INCOME_RATIO",
    "BURO_AMT_CREDIT_SUM_MAX_12M",
)
MANIFEST: Final = (
    {
        "name": "BURO_AMT_CREDIT_SUM_MEAN",
        "source_table": "bureau",
        "source_column": "AMT_CREDIT_SUM",
        "aggregation": "mean",
        "window_months": None,
    },
    {
        "name": "APP_CREDIT_INCOME_RATIO",
        "source_table": "application_train",
        "source_column": "AMT_CREDIT / AMT_INCOME_TOTAL",
        "aggregation": "ratio",
        "window_months": None,
    },
    {
        "name": "BURO_AMT_CREDIT_SUM_MAX_12M",
        "source_table": "bureau",
        "source_column": "AMT_CREDIT_SUM",
        "aggregation": "max",
        "window_months": 12,
    },
)


def test_classify_family_reads_the_manifest_entry() -> None:
    passthrough = {**MANIFEST[0], "source_table": "application_train", "aggregation": "passthrough"}
    trend = {**MANIFEST[0], "aggregation": "regr_slope"}
    assert [classify_family(entry) for entry in (*MANIFEST, passthrough, trend)] == [
        "whole_history",
        "application_ratio",
        "time_window",
        "application",
        "trend",
    ]


def test_build_contributions_ranks_by_mean_absolute_shap() -> None:
    contributions = build_contributions(np.array(HAND_SHAP), HAND_COLUMNS, MANIFEST)
    assert [item.column for item in contributions] == [
        "BURO_AMT_CREDIT_SUM_MEAN",
        "APP_CREDIT_INCOME_RATIO",
        "BURO_AMT_CREDIT_SUM_MAX_12M",
    ]
    assert contributions[0].mean_absolute_shap == pytest.approx(2.0)
    assert contributions[1].mean_signed_shap == pytest.approx(-1.0)


def test_build_contributions_rejects_column_missing_from_manifest() -> None:
    with pytest.raises(ValueError, match="manifest"):
        build_contributions(np.array(HAND_SHAP), HAND_COLUMNS, MANIFEST[:2])


def test_aggregate_to_source_variable_sums_absolute_contributions() -> None:
    contributions = build_contributions(np.array(HAND_SHAP), HAND_COLUMNS, MANIFEST)
    totals = aggregate_to_source_variable(contributions)
    assert totals["bureau.AMT_CREDIT_SUM"] == pytest.approx(2.5)
    assert list(totals) == [
        "bureau.AMT_CREDIT_SUM",
        "application_train.AMT_CREDIT / AMT_INCOME_TOTAL",
    ]


def test_aggregate_to_family_reports_share_and_column_count() -> None:
    contributions = build_contributions(np.array(HAND_SHAP), HAND_COLUMNS, MANIFEST)
    families = {item.family: item for item in aggregate_to_family(contributions)}
    assert sum(item.share for item in families.values()) == pytest.approx(1.0)
    assert families["whole_history"].share == pytest.approx(2.0 / 3.5)
    assert families["time_window"].column_count == 1


def test_compute_shap_values_ranks_signal_above_noise(frozen_case: FrozenCase) -> None:
    values = compute_shap_values(
        frozen_case.model, frozen_case.features, frozen_case.labels, SAMPLE_ROWS, SEED
    )
    assert values.shape == (SAMPLE_ROWS, len(frozen_case.model.artifact.feature_columns))
    signal, noise = np.abs(values[:, :2]).mean(axis=0)
    assert signal > noise


def test_compute_shap_values_is_reproducible_under_one_seed(frozen_case: FrozenCase) -> None:
    first = compute_shap_values(
        frozen_case.model, frozen_case.features, frozen_case.labels, SAMPLE_ROWS, SEED
    )
    second = compute_shap_values(
        frozen_case.model, frozen_case.features, frozen_case.labels, SAMPLE_ROWS, SEED
    )
    np.testing.assert_array_equal(first, second)


def test_explain_single_application_returns_top_signed_contributions(
    frozen_case: FrozenCase,
) -> None:
    reasons = explain_single_application(frozen_case.model, frozen_case.features.head(1), TOP_N)
    assert len(reasons) == TOP_N
    magnitudes = [abs(value) for _, value in reasons]
    assert magnitudes == sorted(magnitudes, reverse=True)
