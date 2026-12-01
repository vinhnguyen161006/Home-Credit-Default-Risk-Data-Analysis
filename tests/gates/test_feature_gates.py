"""Integration tests for the configured feature and leakage gates."""

from __future__ import annotations

import polars as pl
import pytest

from hcr.config import load_feature_spec, random_seed
from hcr.features.select import apply_selection
from hcr.quality.feature_gates import gate_no_infinite_values
from hcr.quality.leakage_checks import LeakageSuspicionError, run_univariate_gate

EXPECTED_MAX_NULL_FRACTION = 0.95
EXPECTED_MAX_ABSOLUTE_CORRELATION = 0.98
EXPECTED_CORRELATION_SAMPLE_ROWS = 50000
SYNTHETIC_ROWS = 100
EXT_SOURCE_MISSING_ROWS = 56
OWN_CAR_AGE_MISSING_ROWS = 66
LABEL_ROWS_PER_CLASS = 100


def test_feature_selection_uses_fixed_configuration_criteria() -> None:
    selection = load_feature_spec().selection

    assert selection["max_null_fraction"] == EXPECTED_MAX_NULL_FRACTION
    assert selection["drop_constant_columns"] is True
    assert selection["max_absolute_correlation"] == EXPECTED_MAX_ABSOLUTE_CORRELATION
    assert selection["correlation_sample_rows"] == EXPECTED_CORRELATION_SAMPLE_ROWS


def test_configured_selection_keeps_sparse_predictors() -> None:
    selection = load_feature_spec().selection
    sparse_columns = {
        "EXT_SOURCE_1": EXT_SOURCE_MISSING_ROWS,
        "OWN_CAR_AGE": OWN_CAR_AGE_MISSING_ROWS,
    }

    for column, null_rows in sparse_columns.items():
        frame = pl.DataFrame(
            {
                "SK_ID_CURR": range(SYNTHETIC_ROWS),
                "TARGET": [0, 1] * (SYNTHETIC_ROWS // 2),
                column: [None] * null_rows + list(range(SYNTHETIC_ROWS - null_rows)),
            }
        )
        selected, _ = apply_selection(
            frame,
            seed=random_seed(),
            max_null_fraction=selection["max_null_fraction"],
            drop_constant_columns=selection["drop_constant_columns"],
            max_absolute_correlation=selection["max_absolute_correlation"],
            correlation_sample_rows=selection["correlation_sample_rows"],
        )

        assert column in selected.columns


def test_target_copy_survives_correlation_filter_and_fails_auc_gate() -> None:
    labels = pl.Series(
        "TARGET",
        [0] * LABEL_ROWS_PER_CLASS + [1] * LABEL_ROWS_PER_CLASS,
    )
    frame = pl.DataFrame(
        {
            "SK_ID_CURR": range(2 * LABEL_ROWS_PER_CLASS),
            "TARGET": labels,
            "copied_target": labels,
        }
    )
    selection = load_feature_spec().selection
    selected, _ = apply_selection(
        frame,
        seed=random_seed(),
        max_null_fraction=selection["max_null_fraction"],
        drop_constant_columns=selection["drop_constant_columns"],
        max_absolute_correlation=selection["max_absolute_correlation"],
        correlation_sample_rows=selection["correlation_sample_rows"],
    )

    assert "copied_target" in selected.columns
    with pytest.raises(LeakageSuspicionError, match="copied_target"):
        run_univariate_gate(selected, labels)


def test_selection_preserves_infinity_for_the_structural_gate() -> None:
    frame = pl.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3, 4],
            "APP_RATIO": [0.1, float("inf"), 0.3, 0.4],
        }
    )
    selected, _ = apply_selection(frame, seed=random_seed())

    result = gate_no_infinite_values(selected)

    assert result.offenders == ("APP_RATIO",)
    assert selected.get_column("APP_RATIO")[1] == float("inf")
