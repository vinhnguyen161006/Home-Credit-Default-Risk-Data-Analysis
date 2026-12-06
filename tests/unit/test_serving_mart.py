"""Serving mart construction, dimensions, fact columns and SQL Server column sizing."""

from __future__ import annotations

import hashlib
from decimal import Decimal
from pathlib import Path

import duckdb
import polars as pl
import pytest

from hcr.serving.build_star import _copy_query_single_threaded, build_mart
from hcr.serving.dimensions import (
    EDUCATION_ORDER,
    build_dimension_frame,
    build_ext_source_band_frame,
    group_rare_categories,
    income_type_order,
)
from hcr.serving.load_sqlserver import NON_NULL_COLUMNS, infer_string_column_length
from serving_fixtures import (
    EXT_SOURCE_BAND_COUNT,
    FIRST_ID,
    FIXTURE_MODEL_VERSION,
    FIXTURE_PD,
    FIXTURE_RISK_BAND_KEY,
    FIXTURE_SCORE,
    OTHER_LABEL,
    THRESHOLD_ROW_COUNT,
    build,
    make_config,
    query_parquet,
    write_sources,
)


def test_dimension_keys_and_natural_sort_order_are_stable() -> None:
    dimension = build_dimension_frame(
        ["Secondary / secondary special", "Higher education", "Unknown"],
        "EducationKey",
        "NAME_EDUCATION_TYPE",
        EDUCATION_ORDER,
    )

    assert dimension["EducationKey"].to_list() == [-1, 1, 2]
    assert dimension["SortOrder"].to_list() == [0, 2, 4]
    assert dimension["NAME_EDUCATION_TYPE"][0] == "Unknown"


def test_string_column_length_uses_observed_characters() -> None:
    values = pl.Series("category", ["a", "Long label", None], dtype=pl.String)

    assert infer_string_column_length(values) == 12
    assert infer_string_column_length(pl.Series("empty", [None], dtype=pl.String)) == 1


def test_string_column_length_rejects_non_string_data() -> None:
    with pytest.raises(TypeError, match="string series"):
        infer_string_column_length(pl.Series("amount", [1, 2]))


def test_loader_marks_keys_non_nullable_and_model_fields_nullable() -> None:
    assert ("Dim_Gender", "GenderKey") in NON_NULL_COLUMNS
    assert ("Fact_Application", "GenderKey") in NON_NULL_COLUMNS
    assert ("Fact_Application", "IsHoldout") in NON_NULL_COLUMNS
    assert ("Fact_FairnessMetrics", "Group") in NON_NULL_COLUMNS
    assert ("Fact_Application", "Model_Version") not in NON_NULL_COLUMNS


def test_rare_income_types_collapse_into_other() -> None:
    mapping = group_rare_categories({"Working": 5000, "Student": 18}, 1000, OTHER_LABEL)

    assert mapping == {"Working": "Working", "Student": OTHER_LABEL}


def test_income_type_at_threshold_is_kept() -> None:
    mapping = group_rare_categories({"Pensioner": 1000, "Student": 999}, 1000, OTHER_LABEL)

    assert mapping["Pensioner"] == "Pensioner"
    assert mapping["Student"] == OTHER_LABEL


def test_income_type_sort_order_puts_other_last() -> None:
    counts = {"Working": 50, "Pensioner": 70, "Student": 1}
    mapping = group_rare_categories(counts, 10, OTHER_LABEL)

    assert income_type_order(counts, mapping, OTHER_LABEL) == ("Pensioner", "Working", OTHER_LABEL)


def test_ext_source_band_frame_has_ten_bands_and_unknown() -> None:
    frame = build_ext_source_band_frame([i / 10 for i in range(1, EXT_SOURCE_BAND_COUNT)])

    assert frame.height == EXT_SOURCE_BAND_COUNT + 1
    assert frame["ExtSourceBandKey"].to_list()[0] == -1
    assert frame["LowerBound"][1] is None
    assert frame["UpperBound"][EXT_SOURCE_BAND_COUNT] is None


def test_non_increasing_cut_points_raise() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        build_ext_source_band_frame([0.1, 0.1, *[0.2 + i / 100 for i in range(7)]])


def test_wrong_number_of_cut_points_raises() -> None:
    with pytest.raises(ValueError, match="Expected 9"):
        build_ext_source_band_frame([0.1, 0.2])


def test_mart_preserves_child_only_and_balance_only_keys(tmp_path: Path) -> None:
    row_counts, output_dir = build(tmp_path)

    assert row_counts["Fact_Application"] == 4
    assert row_counts["Fact_BureauLoan"] == 3
    assert row_counts["Fact_PreviousApplication"] == 3
    assert row_counts["Dim_RiskBand"] == 6

    bureau_rows = query_parquet(
        output_dir,
        "Fact_BureauLoan",
        "SK_ID_BUREAU, CustomerKey, FLAG_NO_BUREAU_BALANCE, BB_MONTH_COUNT",
        "SK_ID_BUREAU",
    )
    previous_keys = query_parquet(
        output_dir, "Fact_PreviousApplication", "SK_ID_PREV", "SK_ID_PREV"
    )
    assert bureau_rows[0] == (501, 1, 0, 2)
    assert bureau_rows[1] == (502, 2, 1, None)
    assert bureau_rows[2][:2] == (503, -1)
    assert [row[0] for row in previous_keys] == [701, 702, 703]


def test_mart_fills_model_columns_from_predictions(tmp_path: Path) -> None:
    _, output_dir = build(tmp_path)

    rows = query_parquet(
        output_dir,
        "Fact_Application",
        "PD_Predicted, CreditScore, Model_Version, RiskBandKey",
        "SK_ID_CURR",
    )

    expected = (FIXTURE_PD, FIXTURE_SCORE, FIXTURE_MODEL_VERSION, FIXTURE_RISK_BAND_KEY)
    assert rows
    assert all(row == expected for row in rows)


def test_mart_rejects_application_without_prediction(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="has no prediction"):
        build(tmp_path, scored_ids=[FIRST_ID])


def test_mart_build_is_byte_identical_across_runs(tmp_path: Path) -> None:
    sources = write_sources(tmp_path / "sources")
    first, second = tmp_path / "first", tmp_path / "second"

    build_mart(sources, first, make_config(), expected_application_rows=None)
    build_mart(sources, second, make_config(), expected_application_rows=None)

    for parquet in sorted(first.glob("*.parquet")):
        assert (
            hashlib.sha256(parquet.read_bytes()).hexdigest()
            == hashlib.sha256((second / parquet.name).read_bytes()).hexdigest()
        ), parquet.name


def test_gender_unknown_and_null_map_to_unknown_key(tmp_path: Path) -> None:
    _, output_dir = build(
        tmp_path,
        row_count=4,
        application_overrides={"CODE_GENDER": ["F", "M", "Unknown", None]},
    )

    rows = query_parquet(output_dir, "Fact_Application", "SK_ID_CURR, GenderKey", "SK_ID_CURR")

    assert [key for _, key in rows] == [1, 2, -1, -1]


def test_dim_gender_holds_female_male_and_unknown(tmp_path: Path) -> None:
    _, output_dir = build(
        tmp_path, application_overrides={"CODE_GENDER": ["F", "M", "Unknown", None]}
    )

    assert query_parquet(output_dir, "Dim_Gender", "GenderKey, CODE_GENDER", "GenderKey") == [
        (-1, "Unknown"),
        (1, "F"),
        (2, "M"),
    ]


def test_mart_groups_rare_income_types_into_other(tmp_path: Path) -> None:
    _, output_dir = build(
        tmp_path,
        application_overrides={"NAME_INCOME_TYPE": ["Working", "Working", "Pensioner", "Student"]},
    )

    dimension = query_parquet(output_dir, "Dim_IncomeType", "INCOME_TYPE_GROUP", "IncomeTypeKey")
    fact = query_parquet(output_dir, "Fact_Application", "IncomeTypeKey", "SK_ID_CURR")

    assert [row[0] for row in dimension] == ["Unknown", "Working", OTHER_LABEL]
    assert [row[0] for row in fact] == [1, 1, 2, 2]


def test_ext_source_mean_ignores_null_components(tmp_path: Path) -> None:
    _, output_dir = build(
        tmp_path,
        application_overrides={
            "EXT_SOURCE_1": [0.2, None, 0.5, 0.1],
            "EXT_SOURCE_2": [None, None, 0.5, 0.1],
            "EXT_SOURCE_3": [0.4, None, 0.5, 0.1],
        },
    )

    rows = query_parquet(output_dir, "Fact_Application", "EXT_SOURCE_MEAN", "SK_ID_CURR")

    assert rows[0][0] == pytest.approx(0.3)
    assert rows[2][0] == pytest.approx(0.5)


def test_ext_source_mean_is_null_when_all_missing(tmp_path: Path) -> None:
    _, output_dir = build(
        tmp_path,
        application_overrides={
            "EXT_SOURCE_1": [None, 0.2, 0.3, 0.4],
            "EXT_SOURCE_2": [None, 0.2, 0.3, 0.4],
            "EXT_SOURCE_3": [None, 0.2, 0.3, 0.4],
        },
    )

    rows = query_parquet(
        output_dir, "Fact_Application", "EXT_SOURCE_MEAN, ExtSourceBandKey", "SK_ID_CURR"
    )

    assert rows[0] == (None, -1)


def test_years_employed_stays_null_for_unemployed(tmp_path: Path) -> None:
    _, output_dir = build(
        tmp_path,
        application_overrides={
            "EMPLOYMENT_YEARS": [None, 3.0, 2.0, 1.0],
            "FLAG_NO_EMPLOYMENT": [1, 0, 0, 0],
        },
    )

    rows = query_parquet(
        output_dir, "Fact_Application", "YEARS_EMPLOYED, FLAG_NO_EMPLOYMENT", "SK_ID_CURR"
    )

    assert rows[0] == (None, 1)
    assert rows[1] == (3.0, 0)


def test_own_car_flag_maps_y_to_one_and_n_to_zero(tmp_path: Path) -> None:
    _, output_dir = build(tmp_path, application_overrides={"FLAG_OWN_CAR": ["Y", "N", None, "Y"]})

    rows = query_parquet(output_dir, "Fact_Application", "FLAG_OWN_CAR", "SK_ID_CURR")

    assert [row[0] for row in rows] == [1, 0, None, 1]


def test_is_holdout_marks_exactly_the_listed_identifiers(tmp_path: Path) -> None:
    _, output_dir = build(tmp_path, holdout_ids=[101, 103])

    rows = query_parquet(output_dir, "Fact_Application", "SK_ID_CURR, IsHoldout", "SK_ID_CURR")

    assert rows == [(100, 0), (101, 1), (102, 0), (103, 1)]


def test_holdout_id_missing_from_applications_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="999 is not an application"):
        build(tmp_path, holdout_ids=[100, 999])


def test_duplicate_holdout_id_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="repeats SK_ID_CURR"):
        build(tmp_path, holdout_ids=[100, 100])


def test_mart_build_does_not_write_holdout_usage_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage_log = tmp_path / "holdout_usage.json"
    monkeypatch.setattr("hcr.paths.holdout_usage_path", lambda: usage_log)

    build(tmp_path)

    assert not usage_log.exists()


def test_ext_source_cut_points_ignore_holdout_rows(tmp_path: Path) -> None:
    values = [i / 100 for i in range(20)]
    base = {"EXT_SOURCE_2": [None] * 20, "EXT_SOURCE_3": [None] * 20}
    changed_holdout = [*values[:-1], 5000.0]
    first = build(
        tmp_path / "a",
        row_count=20,
        application_overrides={**base, "EXT_SOURCE_1": values},
        holdout_ids=[FIRST_ID + 19],
    )[1]
    second = build(
        tmp_path / "b",
        row_count=20,
        application_overrides={**base, "EXT_SOURCE_1": changed_holdout},
        holdout_ids=[FIRST_ID + 19],
    )[1]

    columns = "LowerBound, UpperBound"
    assert query_parquet(first, "Dim_ExtSourceBand", columns, "SortOrder") == query_parquet(
        second, "Dim_ExtSourceBand", columns, "SortOrder"
    )


def test_ext_source_band_join_keeps_one_row_per_application(tmp_path: Path) -> None:
    row_count = 101
    values = [float(i) for i in range(row_count)]
    counts, output_dir = build(
        tmp_path,
        row_count=row_count,
        application_overrides={
            "EXT_SOURCE_1": values,
            "EXT_SOURCE_2": [None] * row_count,
            "EXT_SOURCE_3": [None] * row_count,
        },
        holdout_ids=[],
    )

    assert counts["Fact_Application"] == row_count
    assert counts["Dim_ExtSourceBand"] == EXT_SOURCE_BAND_COUNT + 1
    keys = [
        row[0]
        for row in query_parquet(output_dir, "Fact_Application", "ExtSourceBandKey", "SK_ID_CURR")
    ]
    assert min(keys) == 1
    assert max(keys) == EXT_SOURCE_BAND_COUNT


def test_value_on_cut_point_falls_in_upper_band(tmp_path: Path) -> None:
    row_count = 101
    values = [float(i) for i in range(row_count)]
    _, output_dir = build(
        tmp_path,
        row_count=row_count,
        application_overrides={
            "EXT_SOURCE_1": values,
            "EXT_SOURCE_2": [None] * row_count,
            "EXT_SOURCE_3": [None] * row_count,
        },
        holdout_ids=[],
    )
    bands = query_parquet(
        output_dir, "Dim_ExtSourceBand", "ExtSourceBandKey, LowerBound", "SortOrder"
    )
    keyed = dict(
        query_parquet(output_dir, "Fact_Application", "EXT_SOURCE_MEAN, ExtSourceBandKey", "1")
    )

    exact = [(key, bound) for key, bound in bands if bound is not None and bound in keyed]

    assert exact
    assert all(keyed[bound] == key for key, bound in exact)


def test_delinquency_band_separates_no_history_from_unknown(tmp_path: Path) -> None:
    _, output_dir = build(
        tmp_path,
        feature_overrides={
            "FLAG_NO_INSTALMENT_HISTORY": [0, 1, 0, 0],
            "INST_PAYMENT_DELAY_DAYS_MAX_MAX": [31.0, None, None, 0.0],
        },
    )

    rows = query_parquet(output_dir, "Fact_Application", "DelinquencyBandKey", "SK_ID_CURR")

    assert [row[0] for row in rows] == [4, 1, -1, 2]


def test_delinquency_band_edges_are_inclusive_upper(tmp_path: Path) -> None:
    delays = [0.0, 30.0, 31.0, 60.0, 61.0, 90.0, 91.0]
    _, output_dir = build(
        tmp_path,
        row_count=len(delays),
        feature_overrides={"INST_PAYMENT_DELAY_DAYS_MAX_MAX": delays},
        application_overrides={},
    )

    rows = query_parquet(output_dir, "Fact_Application", "DelinquencyBandKey", "SK_ID_CURR")

    assert [row[0] for row in rows] == [2, 3, 4, 4, 5, 5, 6]


def test_prev_refusal_band_assigns_counts(tmp_path: Path) -> None:
    refused = [None, 0.0, 1.0, 2.0, 5.0, None]
    no_previous = [1, 0, 0, 0, 0, 0]
    _, output_dir = build(
        tmp_path,
        row_count=len(refused),
        feature_overrides={
            "PREV_STATUS_IS_REFUSED_SUM": refused,
            "FLAG_NO_PREVIOUS_APPLICATION": no_previous,
        },
    )

    rows = query_parquet(output_dir, "Fact_Application", "PrevRefusalBandKey", "SK_ID_CURR")

    assert [row[0] for row in rows] == [1, 2, 3, 4, 4, -1]


def test_bureau_overdue_flag_is_null_without_bureau_history(tmp_path: Path) -> None:
    _, output_dir = build(
        tmp_path,
        row_count=3,
        feature_overrides={
            "FLAG_NO_BUREAU_HISTORY": [1, 0, 0],
            "BURO_CREDIT_DAY_OVERDUE_MAX": [None, 5.0, 0.0],
            "BURO_AMT_CREDIT_SUM_OVERDUE_MAX": [None, 0.0, 0.0],
        },
    )

    rows = query_parquet(output_dir, "Fact_Application", "FLAG_BURO_OVERDUE", "SK_ID_CURR")

    assert [row[0] for row in rows] == [None, 1, 0]


def test_missing_feature_column_raises(tmp_path: Path) -> None:
    sources = write_sources(tmp_path / "sources")
    pl.read_parquet(sources["features"]).drop("INST_IS_LATE_MEAN_MEAN").write_parquet(
        sources["features"]
    )

    with pytest.raises(ValueError, match="INST_IS_LATE_MEAN_MEAN"):
        build_mart(sources, tmp_path / "mart", make_config(), expected_application_rows=None)


def test_threshold_dimension_has_sixty_rows_from_001_to_060(tmp_path: Path) -> None:
    counts, output_dir = build(tmp_path)

    rows = query_parquet(output_dir, "Dim_Threshold", "Threshold", "Threshold")

    assert counts["Dim_Threshold"] == THRESHOLD_ROW_COUNT
    assert rows[0][0] == Decimal("0.01")
    assert rows[-1][0] == Decimal("0.60")


def test_threshold_dimension_has_no_unknown_member(tmp_path: Path) -> None:
    _, output_dir = build(tmp_path)

    rows = query_parquet(output_dir, "Dim_Threshold", "Threshold", "Threshold")

    assert all(row[0] > 0 for row in rows)


def test_mart_copies_independent_fact_tables(tmp_path: Path) -> None:
    counts, output_dir = build(tmp_path)

    assert counts["Fact_LeakageChecks"] == 3
    assert counts["Fact_FeatureIV"] == 1
    assert counts["Fact_FairnessMetrics"] == 3
    assert counts["Fact_ModelMetrics"] == 2
    assert counts["Fact_ThresholdCurve"] == 2
    assert counts["Fact_ShapGlobal"] == 1
    assert counts["Fact_ShapLocal"] == 2
    groups = query_parquet(output_dir, "Fact_FairnessMetrics", 'Dataset, "Group"', "Dataset")
    assert sorted(groups) == [("Holdout", "F"), ("Holdout", "Unknown"), ("TrainCV", "All")]


def test_ablation_rows_join_leakage_checks_with_delta(tmp_path: Path) -> None:
    _, output_dir = build(tmp_path)

    rows = query_parquet(
        output_dir, "Fact_LeakageChecks", "CheckType, Feature, Rank, DeltaAUC", "CheckType, Rank"
    )

    assert [row for row in rows if row[0] == "Ablation"] == [
        ("Ablation", "EXT_SOURCE_2", 1, 0.01),
        ("Ablation", "EXT_SOURCE_3", 2, 0.005),
    ]
    assert all(row[3] is None for row in rows if row[0] == "UnivariateAUC")


def test_single_class_fairness_group_stores_null_auc(tmp_path: Path) -> None:
    _, output_dir = build(tmp_path)

    rows = query_parquet(
        output_dir, "Fact_FairnessMetrics", '"Group", AUC, CI_Low, CI_High', '"Group"'
    )

    assert ("Unknown", None, None, None) in rows


def test_threshold_curve_keys_exist_in_threshold_dimension(tmp_path: Path) -> None:
    _, output_dir = build(tmp_path)
    connection = duckdb.connect()
    try:
        orphans = connection.execute(
            "SELECT COUNT(*) FROM read_parquet(?) AS curve "
            "LEFT JOIN read_parquet(?) AS dim ON curve.Threshold = dim.Threshold "
            "WHERE dim.Threshold IS NULL",
            [
                str(output_dir / "Fact_ThresholdCurve.parquet"),
                str(output_dir / "Dim_Threshold.parquet"),
            ],
        ).fetchone()
    finally:
        connection.close()

    assert orphans == (0,)


def test_suspicious_univariate_row_blocks_the_mart(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="EXT_SOURCE_3 exceeds"):
        build(tmp_path, suspicious=1)


def test_fact_carries_application_context_columns(tmp_path: Path) -> None:
    _, output_dir = build(
        tmp_path,
        application_overrides={
            "CNT_CHILDREN": [2, 0, 0, 0],
            "DEF_30_CNT_SOCIAL_CIRCLE": [1.0, 0.0, 0.0, 0.0],
            "AMT_REQ_CREDIT_BUREAU_YEAR": [None, 0.0, 0.0, 0.0],
            "REG_CITY_NOT_WORK_CITY": [1, 0, 0, 0],
            "HOUR_APPR_PROCESS_START": [9, 10, 10, 10],
            "WEEKDAY_APPR_PROCESS_START": ["SUNDAY", "MONDAY", "MONDAY", "MONDAY"],
        },
    )

    rows = query_parquet(
        output_dir,
        "Fact_Application",
        "CNT_CHILDREN, DEF_30_CNT_SOCIAL_CIRCLE, AMT_REQ_CREDIT_BUREAU_YEAR, "
        "REG_CITY_NOT_WORK_CITY, HOUR_APPR_PROCESS_START, WEEKDAY_ORDER",
        "SK_ID_CURR",
    )

    assert rows[0] == (2, 1.0, None, 1, 9, 7)
    assert rows[1][5] == 1


def test_credit_ratios_are_null_on_zero_or_missing_denominator(tmp_path: Path) -> None:
    _, output_dir = build(
        tmp_path,
        row_count=3,
        application_overrides={
            "AMT_CREDIT": [200000.0, 200000.0, 200000.0],
            "AMT_ANNUITY": [10000.0, 0.0, None],
            "AMT_GOODS_PRICE": [160000.0, None, 0.0],
        },
    )

    rows = query_parquet(
        output_dir,
        "Fact_Application",
        "CREDIT_ANNUITY_RATIO, CREDIT_GOODS_RATIO, CREDIT_ANNUITY_QUINTILE",
        "SK_ID_CURR",
    )

    assert [row[0] for row in rows] == [20.0, None, None]
    assert [row[1] for row in rows] == [1.25, None, None]
    assert rows[1][2] is None


def test_ratio_quintiles_split_non_null_rows_evenly(tmp_path: Path) -> None:
    _, output_dir = build(
        tmp_path,
        row_count=11,
        application_overrides={
            "AMT_INCOME_TOTAL": [100000.0] * 10 + [None],
            "AMT_CREDIT": [100000.0 * step for step in range(1, 12)],
        },
    )

    rows = query_parquet(output_dir, "Fact_Application", "CREDIT_INCOME_QUINTILE", "SK_ID_CURR")

    assert [row[0] for row in rows[:10]] == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    assert rows[10][0] is None


def _band_labels(output_dir: Path, key: str, dimension: str, label: str) -> list[str]:
    connection = duckdb.connect()
    try:
        rows = connection.execute(
            f"SELECT dim.{label} FROM read_parquet(?) AS fact "
            f"LEFT JOIN read_parquet(?) AS dim ON fact.{key} = dim.{key} ORDER BY fact.SK_ID_CURR",
            [
                str(output_dir / "Fact_Application.parquet"),
                str(output_dir / f"{dimension}.parquet"),
            ],
        ).fetchall()
    finally:
        connection.close()
    return [row[0] for row in rows]


def _utilization_bands(output_dir: Path) -> list[str]:
    return _band_labels(output_dir, "UtilizationBandKey", "Dim_UtilizationBand", "UTILIZATION_BAND")


def _payment_ratio_bands(output_dir: Path) -> list[str]:
    return _band_labels(
        output_dir, "PaymentRatioBandKey", "Dim_PaymentRatioBand", "PAYMENT_RATIO_BAND"
    )


def test_utilization_band_separates_no_card_from_unknown(tmp_path: Path) -> None:
    _, output_dir = build(
        tmp_path,
        feature_overrides={
            "FLAG_NO_CREDIT_CARD_HISTORY": [1.0, 0.0, 0.0, 0.0],
            "CC_UTILIZATION_MEAN_MEAN": [None, None, 0.1, 0.1],
        },
    )

    assert _utilization_bands(output_dir)[:2] == ["No credit card", "Unknown"]


def test_utilization_band_edges(tmp_path: Path) -> None:
    _, output_dir = build(
        tmp_path,
        row_count=6,
        feature_overrides={"CC_UTILIZATION_MEAN_MEAN": [0.0, 0.29, 0.3, 0.8, 1.0, 1.2]},
    )

    assert _utilization_bands(output_dir) == [
        "0%",
        "0-30%",
        "30-50%",
        "80-100%",
        "80-100%",
        "Over 100%",
    ]


def test_employment_band_puts_unemployed_in_own_band(tmp_path: Path) -> None:
    _, output_dir = build(
        tmp_path,
        application_overrides={
            "FLAG_NO_EMPLOYMENT": [1, 0, 0, 0],
            "EMPLOYMENT_YEARS": [None, None, 0.5, 20.0],
        },
    )

    bands = _band_labels(output_dir, "EmploymentBandKey", "Dim_EmploymentBand", "EMPLOYMENT_BAND")

    assert bands == ["Not employed", "Unknown", "<1 year", "20+ years"]


def test_payment_ratio_band_edges(tmp_path: Path) -> None:
    _, output_dir = build(
        tmp_path,
        row_count=5,
        feature_overrides={"INST_PAYMENT_RATIO_MEAN_MEAN": [0.49, 0.9, 0.99, 1.01, 1.02]},
    )

    assert _payment_ratio_bands(output_dir) == [
        "Under 50%",
        "90-99%",
        "Paid in full",
        "Paid in full",
        "Overpaid",
    ]


def test_payment_ratio_band_separates_no_history_from_unknown(tmp_path: Path) -> None:
    _, output_dir = build(
        tmp_path,
        feature_overrides={
            "FLAG_NO_INSTALMENT_HISTORY": [1.0, 0.0, 0.0, 0.0],
            "INST_PAYMENT_RATIO_MEAN_MEAN": [None, None, 1.0, 1.0],
        },
    )

    assert _payment_ratio_bands(output_dir)[:2] == ["No instalment history", "Unknown"]


def test_leakage_checks_split_feature_into_family_and_window(tmp_path: Path) -> None:
    _, output_dir = build(
        tmp_path,
        leakage_features=(
            "INST_IS_LATE_MEAN_MEAN",
            "INST_IS_LATE_MEAN_MEAN_3M",
            "INST_IS_LATE_MEAN_MEAN_24M",
        ),
    )

    rows = [
        row[1:]
        for row in query_parquet(
            output_dir,
            "Fact_LeakageChecks",
            "CheckType, Feature, MetricFamily, WindowMonths",
            "Feature",
        )
        if row[0] == "UnivariateAUC"
    ]

    assert rows == [
        ("INST_IS_LATE_MEAN_MEAN", "INST_IS_LATE_MEAN_MEAN", None),
        ("INST_IS_LATE_MEAN_MEAN_24M", "INST_IS_LATE_MEAN_MEAN", 24),
        ("INST_IS_LATE_MEAN_MEAN_3M", "INST_IS_LATE_MEAN_MEAN", 3),
    ]


def test_single_threaded_copy_restores_the_thread_setting(tmp_path: Path) -> None:
    connection = duckdb.connect()
    connection.execute("SET threads = 3")
    destination = tmp_path / "copied.parquet"

    _copy_query_single_threaded(connection, "SELECT 1 AS value", destination)

    assert connection.execute("SELECT current_setting('threads')").fetchone() == (3,)
    assert destination.is_file()
    connection.close()
