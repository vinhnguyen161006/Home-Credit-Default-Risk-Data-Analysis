"""Step 8 gates: referential integrity and the fact row count.

Both failures produce a report that renders cleanly and states something false, which is why they
are gated at the database layer rather than trusted to the build step. A blank dimension row or a
truncated fact table looks like a data finding rather than a load defect.

Tests that need a live SQL Server are marked integration so the default suite runs without
Docker.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import duckdb
import polars as pl
import pyodbc
import pytest

from hcr.config import EXPECTED_APPLICATION_ROWS, ConfigError, mssql_connection_string
from hcr.paths import mart_dir
from hcr.serving import load_sqlserver
from hcr.serving.build_star import DIMENSION_TABLES, MART_TABLES
from hcr.serving.dimensions import DIMENSION_SPECS, FIXED_BAND_TABLES
from hcr.serving.load_sqlserver import (
    FOREIGN_KEYS,
    PRIMARY_KEYS,
    STAGING_PREFIX,
    LoadError,
    _parquet_schema,
    _sql_server_type,
    gate_fact_row_count,
    gate_referential_integrity,
)
from serving_fixtures import build, query_parquet

ROW_COUNT: Final = 6
HOLDOUT_IDS: Final = [101, 103]
TRUNCATED_ROW_COUNT: Final = EXPECTED_APPLICATION_ROWS - 11
ORPHAN_COUNT: Final = 3
ORPHAN_SAMPLE: Final = 999
UNKNOWN_KEY: Final = -1
THRESHOLD_TABLE: Final = "Dim_Threshold"
EXT_SOURCE_ROWS: Final = 11
THRESHOLD_ROWS: Final = 60
BLANKET_NVARCHAR: Final = "NVARCHAR(4000)"
ORDERED_DIMENSIONS: Final = (
    "Dim_AgeBand",
    "Dim_IncomeBand",
    "Dim_RiskBand",
    "Dim_Education",
    "Dim_ExtSourceBand",
    "Dim_DelinquencyBand",
    "Dim_UtilizationBand",
    "Dim_EmploymentBand",
    "Dim_PaymentRatioBand",
    "Dim_PrevRefusalBand",
    "Dim_IncomeType",
)
FACT_FOREIGN_KEYS: Final = tuple(fk for fk in FOREIGN_KEYS if fk[0] == "Fact_Application")


class FakeCursor:
    """Cursor returning one configured row and recording every statement."""

    def __init__(self, result: tuple[Any, ...]) -> None:
        """Store the row every query returns."""
        self.result = result
        self.statements: list[str] = []

    def execute(self, statement: str, *_: Any) -> None:
        """Record the statement without running it."""
        self.statements.append(statement)

    def fetchone(self) -> tuple[Any, ...]:
        """Return the configured row."""
        return self.result


class FakeConnection:
    """Connection handing out a FakeCursor."""

    def __init__(self, result: tuple[Any, ...]) -> None:
        """Create the cursor that answers every query."""
        self.cursor_instance = FakeCursor(result)

    def cursor(self) -> FakeCursor:
        """Return the shared cursor."""
        return self.cursor_instance


@pytest.fixture(scope="module")
def mart(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("star")
    overrides = {
        "CODE_GENDER": ["F", "M", "Unknown", None, "F", "M"],
        "OCCUPATION_TYPE": ["Managers", "Unknown", None, "Sales staff", "Managers", "Managers"],
    }
    _, output_dir = build(
        directory,
        row_count=ROW_COUNT,
        application_overrides=overrides,
        holdout_ids=HOLDOUT_IDS,
    )
    return output_dir


def _scalar(sql: str) -> Any:
    connection = duckdb.connect()
    try:
        row = connection.execute(sql).fetchone()
    finally:
        connection.close()
    assert row is not None
    return row[0]


def _parquet(output_dir: Path, table: str) -> str:
    return f"read_parquet('{(output_dir / f'{table}.parquet').as_posix()}')"


def test_fact_row_count_equals_application_count() -> None:
    connection = FakeConnection((EXPECTED_APPLICATION_ROWS,))

    assert gate_fact_row_count(connection) == EXPECTED_APPLICATION_ROWS  # type: ignore[arg-type]


def test_wrong_fact_row_count_raises() -> None:
    connection = FakeConnection((TRUNCATED_ROW_COUNT,))

    with pytest.raises(LoadError, match="difference -11"):
        gate_fact_row_count(connection)  # type: ignore[arg-type]


def test_every_foreign_key_exists_in_its_dimension(mart: Path) -> None:
    for table, column, dimension, dimension_key in FOREIGN_KEYS:
        orphans = _scalar(
            f"SELECT COUNT(*) FROM {_parquet(mart, table)} AS fact "
            f"LEFT JOIN {_parquet(mart, dimension)} AS dim "
            f"ON fact.{column} = dim.{dimension_key} WHERE dim.{dimension_key} IS NULL",
        )
        assert orphans == 0, f"{table}.{column}"


def test_orphan_foreign_key_raises() -> None:
    connection = FakeConnection((ORPHAN_COUNT, ORPHAN_SAMPLE))
    _, column, dimension, _ = FOREIGN_KEYS[0]

    with pytest.raises(LoadError, match=rf"{column}.*{dimension}.*{ORPHAN_SAMPLE}"):
        gate_referential_integrity(connection)  # type: ignore[arg-type]


def test_no_foreign_key_column_contains_null(mart: Path) -> None:
    for table, column, _, _ in FOREIGN_KEYS:
        nulls = _scalar(f"SELECT COUNT(*) FROM {_parquet(mart, table)} WHERE {column} IS NULL")
        assert nulls == 0, f"{table}.{column}"


def test_unmatched_source_value_maps_to_unknown_key(mart: Path) -> None:
    rows = query_parquet(mart, "Fact_Application", "OccupationKey, GenderKey", "SK_ID_CURR")

    assert rows[1][0] == UNKNOWN_KEY
    assert rows[2] == (UNKNOWN_KEY, UNKNOWN_KEY)
    assert rows[3][1] == UNKNOWN_KEY


def test_every_dimension_has_exactly_one_unknown_member(mart: Path) -> None:
    for table in DIMENSION_TABLES:
        if table == THRESHOLD_TABLE:
            continue
        (key,) = PRIMARY_KEYS[table]
        unknown_rows = _scalar(
            f"SELECT COUNT(*) FROM {_parquet(mart, table)} WHERE {key} = {UNKNOWN_KEY}"
        )
        assert unknown_rows == 1, table


def test_dimension_row_counts_match_the_specification(mart: Path) -> None:
    expected = {
        spec.table: spec.expected_rows
        for spec in DIMENSION_SPECS
        if spec.table in FIXED_BAND_TABLES or spec.table == "Dim_RiskBand"
    }
    expected["Dim_ExtSourceBand"] = EXT_SOURCE_ROWS
    expected[THRESHOLD_TABLE] = THRESHOLD_ROWS
    for table, rows in expected.items():
        assert _scalar(f"SELECT COUNT(*) FROM {_parquet(mart, table)}") == rows, table


def test_ordered_dimensions_have_sort_order(mart: Path) -> None:
    for table in ORDERED_DIMENSIONS:
        assert "SortOrder" in pl.read_parquet(mart / f"{table}.parquet").columns, table


def test_sort_order_is_unique_within_each_dimension(mart: Path) -> None:
    for table in ORDERED_DIMENSIONS:
        orders = pl.read_parquet(mart / f"{table}.parquet")["SortOrder"]
        assert orders.n_unique() == len(orders), table


def test_dimension_keys_are_integers(mart: Path) -> None:
    for table in DIMENSION_TABLES:
        (key,) = PRIMARY_KEYS[table]
        dtype = pl.read_parquet(mart / f"{table}.parquet").schema[key]
        expected_numeric = dtype.is_decimal() if table == THRESHOLD_TABLE else dtype.is_integer()
        assert expected_numeric, f"{table}.{key} is {dtype}"


def test_is_holdout_flag_matches_the_split_file(mart: Path) -> None:
    flagged = {
        row[0]
        for row in query_parquet(mart, "Fact_Application", "SK_ID_CURR, IsHoldout", "SK_ID_CURR")
        if row[1] == 1
    }

    assert flagged == set(HOLDOUT_IDS)


def test_pd_predicted_is_stored_as_a_fraction(mart: Path) -> None:
    """Passes trivially while PD_Predicted is empty; it starts to bite once a model fills it."""
    column = pl.read_parquet(mart / "Fact_Application.parquet")["PD_Predicted"]

    assert column.dtype == pl.Float64
    assert column.drop_nulls().is_between(0.0, 1.0).all()


def test_string_column_lengths_are_inferred_not_maximal(mart: Path) -> None:
    for table in MART_TABLES:
        path = mart / f"{table}.parquet"
        for name, dtype in _parquet_schema(path):
            sql_type = _sql_server_type(path, name, dtype)
            assert sql_type != BLANKET_NVARCHAR, f"{table}.{name}"
            assert "MAX" not in sql_type, f"{table}.{name}"


def _connect_or_skip() -> pyodbc.Connection:
    try:
        return pyodbc.connect(mssql_connection_string(), autocommit=False, timeout=5)
    except (pyodbc.Error, ConfigError) as error:
        pytest.skip(f"SQL Server is not reachable: {error}")


def _drop_staging_tables(connection: pyodbc.Connection) -> None:
    """Remove the empty staging tables a deliberately failed load leaves behind."""
    cursor = connection.cursor()
    for table in MART_TABLES:
        cursor.execute(f"DROP TABLE IF EXISTS dbo.[{STAGING_PREFIX}{table}]")
    connection.commit()


def _row_count(connection: pyodbc.Connection, table: str) -> int:
    cursor = connection.cursor()
    cursor.execute(f"SELECT COUNT(*) FROM dbo.{table}")
    return int(cursor.fetchone()[0])


@pytest.mark.integration
def test_target_table_is_never_partially_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    if not all((mart_dir() / f"{table}.parquet").is_file() for table in MART_TABLES):
        pytest.skip("The mart has not been built; run `make serve` first")
    connection = _connect_or_skip()
    before = _row_count(connection, "Fact_Application")
    calls: list[str] = []
    original = load_sqlserver.bulk_insert

    def fail_after_first_table(conn: pyodbc.Connection, table: str, path: Path) -> int:
        calls.append(table)
        if len(calls) > 1:
            raise LoadError("forced failure after the first staged table")
        return original(conn, table, path)

    monkeypatch.setattr(load_sqlserver, "bulk_insert", fail_after_first_table)

    with pytest.raises(LoadError, match="forced failure"):
        load_sqlserver.run()

    assert _row_count(connection, "Fact_Application") == before
    _drop_staging_tables(connection)
    connection.close()


@pytest.mark.integration
def test_constraints_exist_on_the_target_tables() -> None:
    connection = _connect_or_skip()
    cursor = connection.cursor()
    cursor.execute("SELECT COUNT(*) FROM sys.key_constraints WHERE type = 'PK'")
    primary_keys = int(cursor.fetchone()[0])
    cursor.execute(
        "SELECT COUNT(*) FROM sys.foreign_keys "
        "WHERE parent_object_id = OBJECT_ID('dbo.Fact_Application')"
    )
    fact_foreign_keys = int(cursor.fetchone()[0])
    connection.close()

    assert primary_keys >= len(PRIMARY_KEYS)
    assert fact_foreign_keys == len(FACT_FOREIGN_KEYS)
