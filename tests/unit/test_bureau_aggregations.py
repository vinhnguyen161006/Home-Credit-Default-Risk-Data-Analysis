"""Bureau feature queries preserve loan and customer grain."""

from __future__ import annotations

from typing import TYPE_CHECKING

from hcr.config import load_feature_spec
from hcr.paths import sql_dir

if TYPE_CHECKING:
    import duckdb


def _read_query(filename: str) -> str:
    return (sql_dir() / filename).read_text(encoding="utf-8")


def _register_bureau_balance(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute("""
        CREATE TABLE source_bureau_balance AS
        SELECT *
        FROM (VALUES
            (11, -1, false, false),
            (11, -2, true, false),
            (13, -1, true, false)
        ) AS rows(SK_ID_BUREAU, MONTHS_BALANCE, STATUS_IS_DPD, STATUS_IS_CLOSED)
    """)
    connection.execute(
        "CREATE TEMP VIEW bureau_balance_at_loan_grain AS " + _read_query("bureau_balance_agg.sql")
    )


def test_bureau_balance_query_aggregates_months_and_trend(
    duckdb_connection: duckdb.DuckDBPyConnection,
) -> None:
    _register_bureau_balance(duckdb_connection)

    rows = duckdb_connection.execute(
        "SELECT * FROM bureau_balance_at_loan_grain ORDER BY SK_ID_BUREAU"
    ).fetchall()
    columns = [
        column[0]
        for column in duckdb_connection.execute(
            "SELECT * FROM bureau_balance_at_loan_grain LIMIT 0"
        ).description
    ]
    declaration = load_feature_spec().sources["bureau_balance"]
    expected_columns = {declaration["group_by"]}
    expected_columns.update(
        f"{declaration['prefix']}_{column}_{aggregation.upper()}"
        for column, aggregations in declaration["aggregations"].items()
        for aggregation in aggregations
    )
    expected_columns.update(
        f"{declaration['prefix']}_{column}_{function.removeprefix('regr_').upper()}"
        for column, function in declaration["trends"].items()
    )
    results = {
        row[columns.index("SK_ID_BUREAU")]: dict(zip(columns, row, strict=True)) for row in rows
    }

    assert set(columns) == expected_columns
    assert results[11]["BB_MONTHS_BALANCE_COUNT"] == 2
    assert results[11]["BB_STATUS_IS_DPD_SUM"] == 1
    assert results[11]["BB_STATUS_IS_DPD_MEAN"] == 0.5
    assert results[11]["BB_STATUS_IS_DPD_SLOPE"] == -1.0
    assert results[13]["BB_STATUS_IS_DPD_MEAN"] == 1.0
    assert results[13]["BB_STATUS_IS_DPD_SLOPE"] is None


def test_bureau_query_keeps_loan_without_balance_and_applies_day_windows(
    duckdb_connection: duckdb.DuckDBPyConnection,
) -> None:
    _register_bureau_balance(duckdb_connection)
    duckdb_connection.execute("""
        CREATE TABLE source_bureau AS
        SELECT *
        FROM (VALUES
            (100, 11, 1000.0, 500.0, 0.0, 100.0, 0, -80, -30.0, 0, 'Active'),
            (100, 12, 2000.0, 1000.0, 50.0, 200.0, 5, -100, -20.0, 1, 'Closed'),
            (101, 13, 3000.0, 1500.0, 0.0, 300.0, 0, -500, NULL, 0, 'Active'),
            (102, 14, 4000.0, 2000.0, 0.0, 400.0, 0, -200, -40.0, 0, 'Active')
        ) AS rows(
            SK_ID_CURR, SK_ID_BUREAU, AMT_CREDIT_SUM, AMT_CREDIT_SUM_DEBT,
            AMT_CREDIT_SUM_OVERDUE, AMT_CREDIT_SUM_LIMIT, CREDIT_DAY_OVERDUE,
            DAYS_CREDIT, DAYS_CREDIT_ENDDATE, CNT_CREDIT_PROLONG, CREDIT_ACTIVE
        )
    """)

    result = duckdb_connection.execute(_read_query("bureau_agg.sql"))
    columns = [column[0] for column in result.description]
    rows = result.fetchall()
    declaration = load_feature_spec().sources["bureau"]
    expected_columns = {declaration["group_by"]}
    for column, aggregations in declaration["aggregations"].items():
        for aggregation in aggregations:
            base_name = f"{declaration['prefix']}_{column}_{aggregation.upper()}"
            expected_columns.add(base_name)
            expected_columns.update(
                f"{base_name}_{window}M" for window in load_feature_spec().windows_months
            )
    customers = {
        row[columns.index("SK_ID_CURR")]: dict(zip(columns, row, strict=True)) for row in rows
    }

    assert set(columns) == expected_columns
    assert len(customers) == 3
    assert customers[100]["BURO_SK_ID_BUREAU_COUNT"] == 2
    assert customers[100]["BURO_SK_ID_BUREAU_COUNT_3M"] == 1
    assert customers[100]["BURO_AMT_CREDIT_SUM_SUM_3M"] == 1000.0
    assert customers[100]["BURO_AMT_CREDIT_SUM_SUM_6M"] == 3000.0
    assert customers[102]["BURO_SK_ID_BUREAU_COUNT"] == 1
    assert customers[102]["BURO_BB_STATUS_IS_DPD_MEAN_MEAN"] is None
