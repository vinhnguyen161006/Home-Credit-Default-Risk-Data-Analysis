"""Structural feature gate checks on small in-memory frames."""

from __future__ import annotations

import polars as pl
import pytest

from hcr.quality import feature_gates
from hcr.quality.feature_gates import (
    FeatureGateError,
    GateResult,
    gate_correlation_ceiling,
    gate_no_all_null_columns,
    gate_no_constant_columns,
    gate_no_infinite_values,
    gate_row_count,
    run,
)

EXPECTED_SMALL_ROW_COUNT = 4
CORRELATION_CEILING = 0.98


def test_row_count_gate_accepts_unique_customer_rows() -> None:
    frame = pl.DataFrame({"SK_ID_CURR": [1, 2, 3, 4], "APP_RATIO": [0.1, 0.2, 0.3, 0.4]})

    result = gate_row_count(frame, expected_rows=EXPECTED_SMALL_ROW_COUNT)

    assert result.passed
    assert result.offenders == ()


def test_row_count_gate_reports_duplicate_customer_ids() -> None:
    frame = pl.DataFrame({"SK_ID_CURR": [1, 2, 2, 4], "APP_RATIO": [0.1, 0.2, 0.3, 0.4]})

    result = gate_row_count(frame, expected_rows=EXPECTED_SMALL_ROW_COUNT)

    assert not result.passed
    assert result.offenders == ("2",)
    assert "duplicate_ids=[2]" in result.detail


def test_all_null_gate_excludes_target_and_identifier() -> None:
    frame = pl.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3, 4],
            "TARGET": [0, 0, 1, 0],
            "BURO_EMPTY": [None, None, None, None],
            "APP_RATIO": [0.1, 0.2, 0.3, 0.4],
        }
    )

    result = gate_no_all_null_columns(frame)

    assert result.offenders == ("BURO_EMPTY",)
    assert result.action == "drop_column"


def test_constant_gate_reports_fully_observed_constant() -> None:
    frame = pl.DataFrame({"SK_ID_CURR": [1, 2, 3, 4], "APP_CONSTANT": [1, 1, 1, 1]})

    result = gate_no_constant_columns(frame)

    assert result.offenders == ("APP_CONSTANT",)


def test_constant_gate_keeps_informative_nulls_without_matching_flag() -> None:
    frame = pl.DataFrame({"SK_ID_CURR": [1, 2, 3, 4], "APP_VALUE": [1.0, None, 1.0, None]})

    result = gate_no_constant_columns(frame)

    assert result.passed
    assert result.offenders == ()


def test_constant_gate_reports_constant_when_matching_missing_flag_exists() -> None:
    frame = pl.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3, 4],
            "APP_VALUE": [1.0, None, 1.0, None],
            "FLAG_MISSING_APP_VALUE": [0, 1, 0, 1],
        }
    )

    result = gate_no_constant_columns(frame)

    assert result.offenders == ("APP_VALUE",)


def test_infinite_gate_reports_counts_without_mutating_frame() -> None:
    frame = pl.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3, 4],
            "APP_POSITIVE_INFINITY": [0.1, float("inf"), 0.3, 0.4],
            "APP_NEGATIVE_INFINITY": [0.1, 0.2, float("-inf"), 0.4],
        }
    )
    original = frame.clone()

    result = gate_no_infinite_values(frame)

    assert not result.passed
    assert result.offenders == ("APP_NEGATIVE_INFINITY", "APP_POSITIVE_INFINITY")
    assert "APP_NEGATIVE_INFINITY=1" in result.detail
    assert frame.equals(original)


def test_correlation_gate_detects_duplicate_feature_columns() -> None:
    frame = pl.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3, 4],
            "APP_FIRST": [1.0, 2.0, 3.0, 4.0],
            "APP_SECOND": [2.0, 4.0, 6.0, 8.0],
        }
    )

    result = gate_correlation_ceiling(frame, max_absolute=CORRELATION_CEILING)

    assert not result.passed
    assert len(result.offenders) == 1
    assert "APP_FIRST vs APP_SECOND (r=1.000000)" in result.offenders[0]


def test_correlation_gate_excludes_target() -> None:
    frame = pl.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3, 4],
            "TARGET": [0, 0, 1, 1],
            "APP_FEATURE": [0.0, 0.0, 1.0, 1.0],
        }
    )

    result = gate_correlation_ceiling(frame, max_absolute=CORRELATION_CEILING)

    assert result.passed
    assert result.offenders == ()


def test_correlation_gate_uses_a_reproducible_sample() -> None:
    frame = pl.DataFrame(
        {
            "SK_ID_CURR": list(range(1, 9)),
            "APP_FIRST": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "APP_SECOND": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0],
        }
    )

    first_result = gate_correlation_ceiling(frame, max_absolute=CORRELATION_CEILING)
    second_result = gate_correlation_ceiling(frame, max_absolute=CORRELATION_CEILING)

    assert first_result == second_result


def test_structural_runner_passes_selected_matrix(tmp_path, monkeypatch) -> None:
    matrix_path = tmp_path / "selected.parquet"
    pl.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3, 4],
            "APP_FEATURE": [0.1, 0.4, 0.2, 0.3],
        }
    ).write_parquet(matrix_path)
    monkeypatch.setattr(feature_gates, "EXPECTED_APPLICATION_ROWS", EXPECTED_SMALL_ROW_COUNT)
    monkeypatch.setattr(
        feature_gates,
        "selected_features_path",
        lambda version, configuration: matrix_path,
    )

    results = run("full")

    assert len(results) == 5
    assert all(result.passed for result in results)


def test_structural_runner_reports_every_failed_gate(tmp_path, monkeypatch) -> None:
    matrix_path = tmp_path / "selected.parquet"
    pl.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 3, 4],
            "APP_EMPTY": [None, None, None, None],
            "APP_CONSTANT": [1, 1, 1, 1],
            "APP_INFINITY": [0.1, float("inf"), 0.3, 0.4],
            "APP_FIRST": [1.0, 2.0, 3.0, 4.0],
            "APP_SECOND": [2.0, 4.0, 6.0, 8.0],
        }
    ).write_parquet(matrix_path)
    monkeypatch.setattr(feature_gates, "EXPECTED_APPLICATION_ROWS", EXPECTED_SMALL_ROW_COUNT)
    monkeypatch.setattr(
        feature_gates,
        "selected_features_path",
        lambda version, configuration: matrix_path,
    )

    with pytest.raises(FeatureGateError) as error:
        run("full")

    failed_gates = {result.gate for result in error.value.results}
    assert failed_gates == {
        "row_count",
        "all_null_columns",
        "constant_columns",
        "infinite_values",
        "correlation_ceiling",
    }


def test_structural_runner_checks_both_configurations_after_a_failure(monkeypatch) -> None:
    configurations = ("full", "no_ext_source")
    calls: list[str] = []
    failure = GateResult(
        gate="infinite_values",
        passed=False,
        action="stop",
        offenders=("APP_INFINITY",),
        detail="APP_INFINITY=1",
    )

    def run_configuration(configuration: str) -> tuple[GateResult, ...]:
        calls.append(configuration)
        if configuration == "full":
            raise FeatureGateError((failure,))
        return ()

    monkeypatch.setattr(feature_gates, "CONFIGURATIONS", configurations)
    monkeypatch.setattr(feature_gates, "run", run_configuration)

    with pytest.raises(SystemExit) as error:
        feature_gates.main()

    assert error.value.code == 1
    assert calls == list(configurations)
