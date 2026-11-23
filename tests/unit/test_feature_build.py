"""Feature generation preserves customer grain, null semantics and provenance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import polars as pl
import pytest

from hcr.config import load_feature_spec, load_silver_rules
from hcr.features.build import (
    SOURCE_TABLES,
    build_feature_matrices,
    feature_column_name,
    render_aggregation_sql,
)
from hcr.paths import sql_dir
from hcr.silver.clean_application import normalize_application
from hcr.silver.clean_history import (
    derive_bureau_balance_status,
    derive_delinquency_flags,
    derive_payment_behaviour,
    derive_utilization,
)
from hcr.silver.flags import build_presence_flags

if TYPE_CHECKING:
    from collections.abc import Mapping


def test_feature_column_name_adds_the_configured_window_suffix() -> None:
    assert feature_column_name("INST", "PAYMENT_DELAY_DAYS", "mean", 3) == (
        "INST_PAYMENT_DELAY_DAYS_MEAN_3M"
    )


def test_installment_query_computes_delays_and_uses_day_windows(
    duckdb_connection: duckdb.DuckDBPyConnection,
    installments_frame: pl.DataFrame,
) -> None:
    feature_spec = load_feature_spec()
    duckdb_connection.register("source_installments", installments_frame)
    query = render_aggregation_sql(
        "installments_payments",
        feature_spec.sources["installments_payments"],
        feature_spec.windows_months,
    )

    result = duckdb_connection.execute(query)
    values = dict(zip((item[0] for item in result.description), result.fetchone(), strict=True))

    assert values["INST_NUM_INSTALMENT_NUMBER_COUNT"] == len(installments_frame)
    assert values["INST_PAYMENT_DELAY_DAYS_MAX"] == 5
    assert values["INST_PAYMENT_DELAY_DAYS_MEAN_3M"] == pytest.approx(-5 / 3)
    assert values["INST_PAYMENT_RATIO_MEAN"] == pytest.approx(0.98)
    assert values["INST_PAYMENT_DELAY_DAYS_SLOPE"] is not None


def test_credit_card_query_keeps_zero_limit_utilization_null(
    duckdb_connection: duckdb.DuckDBPyConnection,
    credit_card_frame: pl.DataFrame,
) -> None:
    feature_spec = load_feature_spec()
    duckdb_connection.register("source_credit_card", credit_card_frame)
    query = render_aggregation_sql(
        "credit_card_balance",
        feature_spec.sources["credit_card_balance"],
        feature_spec.windows_months,
    )

    result = duckdb_connection.execute(f"SELECT * FROM ({query}) ORDER BY SK_ID_PREV")
    columns = [column[0] for column in result.description]
    row = result.fetchone()
    values = dict(zip(columns, row, strict=True))

    assert values["CC_UTILIZATION_MEAN"] == pytest.approx(5 / 12)
    assert values["CC_UTILIZATION_SLOPE"] is not None
    assert values["CC_MONTHS_BALANCE_COUNT_3M"] == 3


def test_application_ratios_return_null_for_zero_denominators(
    duckdb_connection: duckdb.DuckDBPyConnection,
) -> None:
    duckdb_connection.execute("""
        CREATE TABLE source_application AS
        SELECT 1 AS SK_ID_CURR, 100.0 AS AMT_CREDIT, 0.0 AS AMT_INCOME_TOTAL,
            0.0 AS AMT_ANNUITY, 0.0 AS AMT_GOODS_PRICE, 0.0 AS DAYS_EMPLOYED,
            0.0 AS DAYS_BIRTH, 0.0 AS CNT_FAM_MEMBERS
    """)
    query = (sql_dir() / "application_ratios.sql").read_text(encoding="utf-8")

    result = duckdb_connection.execute(query)
    columns = [column[0] for column in result.description]
    values = dict(zip(columns, result.fetchone(), strict=True))

    assert all(values[column] is None for column in columns if column != "SK_ID_CURR")


def test_feature_matrices_preserve_rows_nulls_and_manifest(
    tmp_path: Path,
    application_frame: pl.DataFrame,
    bureau_frame: pl.DataFrame,
    bureau_balance_frame: pl.DataFrame,
    previous_application_frame: pl.DataFrame,
    pos_cash_frame: pl.DataFrame,
    installments_frame: pl.DataFrame,
    credit_card_frame: pl.DataFrame,
) -> None:
    source_paths = _write_source_fixtures(
        tmp_path,
        application_frame,
        bureau_frame,
        bureau_balance_frame,
        previous_application_frame,
        pos_cash_frame,
        installments_frame,
        credit_card_frame,
    )
    holdout_path = tmp_path / "holdout_ids.parquet"
    holdout_path.write_bytes(b"fixture")
    output_paths = {
        configuration: tmp_path / f"features_{configuration}.parquet"
        for configuration in ("full", "no_ext_source")
    }

    build_feature_matrices(
        source_paths,
        tuple(output_paths),
        len(application_frame),
        load_feature_spec(),
        holdout_path,
        output_paths,
    )
    first_manifest = output_paths["full"].with_suffix(".manifest.json").read_bytes()
    build_feature_matrices(
        source_paths,
        tuple(output_paths),
        len(application_frame),
        load_feature_spec(),
        holdout_path,
        output_paths,
    )

    full_matrix = pl.read_parquet(output_paths["full"])
    no_external_matrix = pl.read_parquet(output_paths["no_ext_source"])
    rules = load_silver_rules()
    no_bureau_id = application_frame["SK_ID_CURR"][4]
    no_bureau = full_matrix.filter(pl.col("SK_ID_CURR") == no_bureau_id).row(0, named=True)
    manifest_path = output_paths["full"].with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert len(full_matrix) == len(application_frame)
    assert full_matrix["SK_ID_CURR"].n_unique() == len(application_frame)
    assert no_bureau["BURO_SK_ID_BUREAU_COUNT"] == 0
    assert no_bureau["BURO_AMT_CREDIT_SUM_MEAN"] is None
    assert no_bureau[rules.history_presence_flags["bureau"]] == 1
    assert "EXT_SOURCE_1" in full_matrix.columns
    assert not any(column.startswith("EXT_SOURCE_") for column in no_external_matrix.columns)
    assert not any(
        column.startswith("FLAG_MISSING_EXT_SOURCE_") for column in no_external_matrix.columns
    )
    assert set(manifest["columns"]) == set(full_matrix.columns)
    assert {item["column"] for item in manifest["provenance"]} == set(full_matrix.columns)
    assert output_paths["full"].with_suffix(".manifest.json").read_bytes() == first_manifest
    assert set(manifest["source_hashes"]) == set(SOURCE_TABLES)


def test_feature_generation_requires_the_holdout_artifact(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="Holdout IDs must be split"):
        build_feature_matrices({}, (), None, holdout_path=tmp_path / "missing.parquet")


def _write_source_fixtures(
    directory: Path,
    application: pl.DataFrame,
    bureau: pl.DataFrame,
    bureau_balance: pl.DataFrame,
    previous: pl.DataFrame,
    pos_cash: pl.DataFrame,
    installments: pl.DataFrame,
    credit_card: pl.DataFrame,
) -> Mapping[str, Path]:
    rules = load_silver_rules()
    source_frames = {
        "application_train": normalize_application(application, rules),
        "bureau": bureau,
        "bureau_balance": derive_bureau_balance_status(bureau_balance),
        "previous_application": previous,
        "pos_cash_balance": derive_delinquency_flags(pos_cash),
        "installments_payments": derive_payment_behaviour(installments),
        "credit_card_balance": derive_delinquency_flags(derive_utilization(credit_card)),
    }
    balance_ids = set(source_frames["bureau_balance"]["SK_ID_BUREAU"].to_list())
    bureau_customers = bureau.filter(pl.col("SK_ID_BUREAU").is_in(balance_ids))["SK_ID_CURR"]
    customers_by_source = {
        "bureau": bureau["SK_ID_CURR"].unique(),
        "bureau_balance": bureau_customers.unique(),
        "previous_application": previous["SK_ID_CURR"].unique(),
        "pos_cash_balance": pos_cash["SK_ID_CURR"].unique(),
        "installments_payments": installments["SK_ID_CURR"].unique(),
        "credit_card_balance": credit_card["SK_ID_CURR"].unique(),
    }
    flags = build_presence_flags(
        source_frames["application_train"]["SK_ID_CURR"],
        customers_by_source,
        rules.history_presence_flags,
    )
    source_frames["history_presence_flags"] = flags
    paths: dict[str, Path] = {}
    for source, frame in source_frames.items():
        path = directory / f"{source}.parquet"
        frame.write_parquet(path)
        paths[source] = path
    return paths
