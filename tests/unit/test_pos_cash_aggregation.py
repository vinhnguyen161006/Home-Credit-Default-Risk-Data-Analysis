"""POS/Cash monthly history folds to one feature row per prior application."""

from __future__ import annotations

from typing import TYPE_CHECKING

from hcr.config import load_feature_spec
from hcr.paths import sql_dir

if TYPE_CHECKING:
    import duckdb


def test_pos_cash_query_aggregates_contract_history_and_windows(
    duckdb_connection: duckdb.DuckDBPyConnection,
) -> None:
    duckdb_connection.execute("""
        CREATE TABLE source_pos_cash (
            SK_ID_PREV BIGINT,
            MONTHS_BALANCE INTEGER,
            SK_DPD INTEGER,
            SK_DPD_DEF INTEGER,
            CNT_INSTALMENT DOUBLE,
            CNT_INSTALMENT_FUTURE DOUBLE,
            IS_DPD BOOLEAN
        )
    """)
    duckdb_connection.execute("""
        INSERT INTO source_pos_cash VALUES
            (701, 0, 0, 0, 12, 8, false),
            (701, -1, 5, 0, 12, 7, true),
            (701, -4, 0, 0, 12, 6, false),
            (701, -12, 0, 0, 12, 2, false),
            (701, -25, 10, 4, 12, 1, true),
            (702, -1, 0, 0, 6, 4, false)
    """)

    query = (sql_dir() / "pos_cash_agg.sql").read_text(encoding="utf-8")
    result = duckdb_connection.execute(query)
    columns = [column[0] for column in result.description]
    rows = result.fetchall()
    declaration = load_feature_spec().sources["pos_cash_balance"]
    expected_columns = {declaration["group_by"]}
    for column, aggregations in declaration["aggregations"].items():
        base_name = f"{declaration['prefix']}_{column}"
        expected_columns.update(
            f"{base_name}_{aggregation.upper()}" for aggregation in aggregations
        )
        expected_columns.update(
            f"{base_name}_{aggregation.upper()}_{window}M"
            for aggregation in aggregations
            for window in load_feature_spec().windows_months
        )
    expected_columns.add("POS_CNT_INSTALMENT_FUTURE_SLOPE")
    contracts = {
        row[columns.index("SK_ID_PREV")]: dict(zip(columns, row, strict=True)) for row in rows
    }

    assert set(columns) == expected_columns
    assert len(contracts) == 2
    assert contracts[701]["POS_MONTHS_BALANCE_COUNT"] == 5
    assert contracts[701]["POS_SK_DPD_SUM"] == 15
    assert contracts[701]["POS_IS_DPD_MEAN"] == 0.4
    assert contracts[701]["POS_MONTHS_BALANCE_COUNT_3M"] == 2
    assert contracts[701]["POS_SK_DPD_SUM_3M"] == 5
    assert contracts[701]["POS_MONTHS_BALANCE_COUNT_6M"] == 3
    assert contracts[701]["POS_MONTHS_BALANCE_COUNT_12M"] == 4
    assert contracts[701]["POS_MONTHS_BALANCE_COUNT_24M"] == 4
    assert contracts[702]["POS_MONTHS_BALANCE_COUNT"] == 1
    assert contracts[702]["POS_CNT_INSTALMENT_FUTURE_SLOPE"] is None
