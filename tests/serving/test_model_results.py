"""Model result tables for the dashboard: metrics, threshold curve and local reasons."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np
import polars as pl
import pytest

from hcr.config import ID_COLUMN
from hcr.serving.model_results import (
    build_shap_global,
    dashboard_thresholds,
    format_feature_value,
    ks_statistic,
    local_reasons,
    protected_feature_columns,
    source_prefix,
    threshold_curve,
)

if TYPE_CHECKING:
    from conftest import FrozenCase

THRESHOLD_COUNT: Final = 60
REASON_ROWS: Final = 20


def test_ks_is_one_for_perfect_separation() -> None:
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    assert ks_statistic(probabilities, labels) == 1.0


def test_ks_matches_hand_computed_value() -> None:
    probabilities = np.array([0.1, 0.4, 0.3, 0.8])
    labels = np.array([0, 0, 1, 1])
    assert ks_statistic(probabilities, labels) == pytest.approx(0.5)


def test_ks_rejects_single_class() -> None:
    with pytest.raises(ValueError, match="both"):
        ks_statistic(np.array([0.1, 0.2]), np.array([0, 0]))


def test_threshold_curve_counts_and_cost_bases_by_hand() -> None:
    probabilities = np.array([0.05, 0.15, 0.25, 0.35])
    labels = np.array([0, 1, 0, 1])
    credit = np.array([100.0, 200.0, 300.0, 400.0])

    curve = threshold_curve(probabilities, labels, credit, np.array([0.2]))

    assert curve.row(0, named=True) == {
        "Threshold": 0.2,
        "TotalCount": 4,
        "ApprovedCount": 2,
        "ApprovedDefaultCount": 1,
        "ApprovedDefaultCredit": 200.0,
        "RejectedRepaidCredit": 300.0,
    }


def test_application_at_the_threshold_is_rejected() -> None:
    curve = threshold_curve(np.array([0.2]), np.array([0]), np.array([1.0]), np.array([0.2]))
    assert curve.get_column("ApprovedCount").item() == 0


def test_dashboard_thresholds_match_threshold_dimension() -> None:
    thresholds = dashboard_thresholds()
    assert len(thresholds) == THRESHOLD_COUNT
    assert thresholds[0] == 0.01
    assert thresholds[-1] == 0.6


def test_protected_columns_include_derived_ratios() -> None:
    manifest = [
        {"name": "CODE_GENDER", "source_column": "CODE_GENDER"},
        {"name": "APP_EMPLOYED_BIRTH_RATIO", "source_column": "DAYS_EMPLOYED / DAYS_BIRTH"},
        {"name": "AGE_YEARS", "source_column": "AGE_YEARS"},
        {"name": "AMT_CREDIT", "source_column": "AMT_CREDIT"},
    ]
    assert protected_feature_columns(manifest) == {
        "CODE_GENDER",
        "APP_EMPLOYED_BIRTH_RATIO",
        "AGE_YEARS",
    }


def test_source_prefix_maps_raw_columns_to_application() -> None:
    assert source_prefix("BURO_DAYS_CREDIT_MEAN") == "BURO"
    assert source_prefix("EXT_SOURCE_2") == "APP"
    assert source_prefix("AMT_ANNUITY") == "APP"


def test_shap_global_ranks_by_mean_absolute_value() -> None:
    shap_global = pl.DataFrame(
        {
            "column": ["AMT_ANNUITY", "BURO_DAYS_CREDIT_MEAN"],
            "mean_absolute_shap": [0.05, 0.08],
            "family": ["application", "whole_history"],
        }
    )
    ranked = build_shap_global(shap_global, "v1_no_ext_source")
    assert ranked.select("Feature", "SourcePrefix", "Rank").rows() == [
        ("BURO_DAYS_CREDIT_MEAN", "BURO", 1),
        ("AMT_ANNUITY", "APP", 2),
    ]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.24152631578947367, "0.2415"),
        (41301.0, "41,301"),
        (-679.0, "-679"),
        (3, "3"),
        ("Business Entity Type 3", "Business Entity Type 3"),
        (float("nan"), None),
        (None, None),
    ],
)
def test_feature_values_are_shortened_for_display(value: object, expected: str | None) -> None:
    assert format_feature_value(value) == expected


def test_local_reasons_return_top_n_in_descending_order(frozen_case: FrozenCase) -> None:
    features = frozen_case.features.head(REASON_ROWS)
    reasons = local_reasons(frozen_case.model, features, frozenset(), top_n=2)

    assert reasons.height == REASON_ROWS * 2
    for _, group in reasons.group_by(ID_COLUMN):
        shap = group.sort("Rank").get_column("SHAP").to_list()
        assert shap == sorted(shap, reverse=True)


def test_local_reasons_never_show_excluded_features(frozen_case: FrozenCase) -> None:
    features = frozen_case.features.head(REASON_ROWS)
    reasons = local_reasons(frozen_case.model, features, frozenset({"APP_SIGNAL"}), top_n=2)
    assert "APP_SIGNAL" not in reasons.get_column("Feature").to_list()
