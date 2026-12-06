"""Build compact Power BI facts and dimensions from the Silver Parquet layer."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Final

import duckdb

from hcr.config import (
    APPLICATION_TABLE,
    EXPECTED_APPLICATION_ROWS,
    FEATURE_CONFIGURATION,
    FEATURE_VERSION,
    ID_COLUMN,
    DashboardConfig,
    load_dashboard_config,
)
from hcr.paths import (
    ablation_results_path,
    fairness_results_path,
    feature_iv_path,
    features_path,
    gender_proxy_path,
    holdout_ids_path,
    mart_dir,
    model_metrics_path,
    scored_applications_path,
    serving_sql_dir,
    shap_global_report_path,
    shap_local_path,
    silver_path,
    threshold_report_path,
    univariate_auc_path,
)
from hcr.serving.dimensions import UNKNOWN_KEY, build_application_dimensions
from hcr.sql_quoting import quote_literal

logger = logging.getLogger(__name__)

HOLDOUT_SOURCE: Final = "holdout_ids"
FEATURES_SOURCE: Final = "features"
PREDICTIONS_SOURCE: Final = "predictions"
ANALYSIS_SOURCES: Final = ("univariate_auc", "feature_iv", "gender_proxy")
MODEL_RESULT_SOURCES: Final = (
    "ablation",
    "fairness_holdout",
    "model_metrics",
    "threshold_report",
    "shap_global",
    "shap_local",
)
SILVER_SOURCES: Final = (
    APPLICATION_TABLE,
    "bureau",
    "bureau_balance",
    "previous_application",
    "pos_cash_balance",
    "installments_payments",
    "credit_card_balance",
)
SOURCE_TABLES: Final = (
    APPLICATION_TABLE,
    "bureau",
    "bureau_balance",
    "previous_application",
    "pos_cash_balance",
    "installments_payments",
    "credit_card_balance",
    HOLDOUT_SOURCE,
    FEATURES_SOURCE,
    PREDICTIONS_SOURCE,
    *ANALYSIS_SOURCES,
    *MODEL_RESULT_SOURCES,
)
SOURCE_VIEWS: Final = {
    "application_train": "source_application",
    "bureau": "source_bureau",
    "bureau_balance": "source_bureau_balance",
    "previous_application": "source_previous_application",
    "pos_cash_balance": "source_pos_cash",
    "installments_payments": "source_installments",
    "credit_card_balance": "source_credit_card",
    HOLDOUT_SOURCE: "source_holdout_ids",
    FEATURES_SOURCE: "source_features",
    PREDICTIONS_SOURCE: "source_predictions",
    "univariate_auc": "source_univariate_auc",
    "feature_iv": "source_feature_iv",
    "gender_proxy": "source_gender_proxy",
    **{source: f"source_{source}" for source in MODEL_RESULT_SOURCES},
}
FEATURE_COLUMNS: Final = (
    "SK_ID_CURR",
    "FLAG_NO_BUREAU_HISTORY",
    "FLAG_NO_PREVIOUS_APPLICATION",
    "FLAG_NO_POS_CASH_HISTORY",
    "FLAG_NO_INSTALMENT_HISTORY",
    "FLAG_NO_CREDIT_CARD_HISTORY",
    "BURO_CREDIT_DAY_OVERDUE_MAX",
    "BURO_AMT_CREDIT_SUM_OVERDUE_MAX",
    "PREV_STATUS_IS_REFUSED_SUM",
    "INST_PAYMENT_DELAY_DAYS_MAX_MAX",
    "INST_IS_LATE_MEAN_MEAN",
    "CC_UTILIZATION_MEAN_MEAN",
    "INST_PAYMENT_RATIO_MEAN_MEAN",
)
INDEPENDENT_FACT_FILES: Final = {
    "Fact_LeakageChecks": "leakage_checks_fact.sql",
    "Fact_FeatureIV": "feature_iv_fact.sql",
    "Fact_FairnessMetrics": "fairness_fact.sql",
    "Fact_ModelMetrics": "model_metrics_fact.sql",
    "Fact_ThresholdCurve": "threshold_curve_fact.sql",
    "Fact_ShapGlobal": "shap_global_fact.sql",
    "Fact_ShapLocal": "shap_local_fact.sql",
}
DIMENSION_TABLES: Final = (
    "Dim_Customer",
    "Dim_Occupation",
    "Dim_Organization",
    "Dim_Education",
    "Dim_ContractType",
    "Dim_HousingType",
    "Dim_FamilyStatus",
    "Dim_AgeBand",
    "Dim_IncomeBand",
    "Dim_RiskBand",
    "Dim_Gender",
    "Dim_IncomeType",
    "Dim_ExtSourceBand",
    "Dim_DelinquencyBand",
    "Dim_PrevRefusalBand",
    "Dim_UtilizationBand",
    "Dim_EmploymentBand",
    "Dim_PaymentRatioBand",
    "Dim_Threshold",
)
FACT_TABLES: Final = (
    "Fact_Application",
    "Fact_BureauLoan",
    "Fact_PreviousApplication",
    *INDEPENDENT_FACT_FILES,
)
MART_TABLES: Final = (*DIMENSION_TABLES, *FACT_TABLES)
SINGLE_THREADED_FACTS: Final = frozenset({"Fact_PreviousApplication"})
DIMENSION_SQL_VIEWS: Final = {
    "Dim_Customer": "dim_customer",
    "Dim_Occupation": "dim_occupation",
    "Dim_Organization": "dim_organization",
    "Dim_Education": "dim_education",
    "Dim_ContractType": "dim_contract_type",
    "Dim_HousingType": "dim_housing_type",
    "Dim_FamilyStatus": "dim_family_status",
    "Dim_AgeBand": "dim_age_band",
    "Dim_IncomeBand": "dim_income_band",
    "Dim_RiskBand": "dim_risk_band",
    "Dim_Gender": "dim_gender",
    "Dim_IncomeType": "dim_income_type",
    "Dim_ExtSourceBand": "dim_ext_source_band",
    "Dim_DelinquencyBand": "dim_delinquency_band",
    "Dim_PrevRefusalBand": "dim_prev_refusal_band",
    "Dim_UtilizationBand": "dim_utilization_band",
    "Dim_EmploymentBand": "dim_employment_band",
    "Dim_PaymentRatioBand": "dim_payment_ratio_band",
    "Dim_Threshold": "dim_threshold",
}
APPLICATION_KEY_COUNT_SQL: Final = "SELECT COUNT(*) FROM source_application"
BUREAU_LOAN_KEY_COUNT_SQL: Final = """
    SELECT COUNT(*) FROM (
        SELECT SK_ID_BUREAU FROM source_bureau
        UNION
        SELECT SK_ID_BUREAU FROM source_bureau_balance
    )
"""
PREVIOUS_APPLICATION_KEY_COUNT_SQL: Final = """
    SELECT COUNT(*) FROM (
        SELECT SK_ID_PREV FROM source_previous_application
        UNION
        SELECT SK_ID_PREV FROM source_pos_cash
        UNION
        SELECT SK_ID_PREV FROM source_installments
        UNION
        SELECT SK_ID_PREV FROM source_credit_card
    )
"""
GRAIN_FACTS: Final = (
    ("Fact_Application", "application_fact.sql", ID_COLUMN, APPLICATION_KEY_COUNT_SQL),
    ("Fact_BureauLoan", "bureau_loan_fact.sql", "SK_ID_BUREAU", BUREAU_LOAN_KEY_COUNT_SQL),
    (
        "Fact_PreviousApplication",
        "previous_application_fact.sql",
        "SK_ID_PREV",
        PREVIOUS_APPLICATION_KEY_COUNT_SQL,
    ),
)


def _register_source_views(
    connection: duckdb.DuckDBPyConnection, source_paths: dict[str, Path]
) -> None:
    missing = set(SOURCE_TABLES).difference(source_paths)
    extra = set(source_paths).difference(SOURCE_TABLES)
    if missing or extra:
        raise ValueError(f"Source table mismatch; missing={sorted(missing)}, extra={sorted(extra)}")

    for table in SOURCE_TABLES:
        path = source_paths[table]
        if not path.is_file():
            raise FileNotFoundError(f"Source Parquet for {table} does not exist: {path}")
        source_view = SOURCE_VIEWS[table]
        connection.execute(
            f"CREATE VIEW {source_view} AS SELECT * FROM read_parquet({quote_literal(str(path))})"
        )


def _validate_unique_source_keys(connection: duckdb.DuckDBPyConnection) -> None:
    key_columns = {
        "source_application": "SK_ID_CURR",
        "source_bureau": "SK_ID_BUREAU",
        "source_previous_application": "SK_ID_PREV",
    }
    for table, key in key_columns.items():
        duplicate = connection.execute(
            f'SELECT "{key}" FROM {table} GROUP BY "{key}" ' f"HAVING COUNT(*) > 1 LIMIT 1"
        ).fetchone()
        if duplicate is not None:
            raise ValueError(f"{table} repeats {key} value {duplicate[0]}")


def _validate_feature_columns(connection: duckdb.DuckDBPyConnection) -> None:
    available = {row[0] for row in connection.execute("DESCRIBE source_features").fetchall()}
    missing = [column for column in FEATURE_COLUMNS if column not in available]
    if missing:
        raise ValueError(f"Feature matrix lacks columns the fact needs: {missing}")
    duplicate = connection.execute(
        "SELECT SK_ID_CURR FROM source_features GROUP BY SK_ID_CURR HAVING COUNT(*) > 1 LIMIT 1"
    ).fetchone()
    if duplicate is not None:
        raise ValueError(f"source_features repeats SK_ID_CURR value {duplicate[0]}")


def _validate_holdout_coverage(connection: duckdb.DuckDBPyConnection) -> None:
    duplicate = connection.execute(
        "SELECT SK_ID_CURR FROM source_holdout_ids GROUP BY SK_ID_CURR HAVING COUNT(*) > 1 LIMIT 1"
    ).fetchone()
    if duplicate is not None:
        raise ValueError(f"Holdout list repeats SK_ID_CURR value {duplicate[0]}")
    unknown = connection.execute(
        "SELECT SK_ID_CURR FROM source_holdout_ids "
        "WHERE SK_ID_CURR NOT IN (SELECT SK_ID_CURR FROM source_application) LIMIT 1"
    ).fetchone()
    if unknown is not None:
        raise ValueError(f"Holdout id {unknown[0]} is not an application")


def _validate_prediction_coverage(connection: duckdb.DuckDBPyConnection) -> None:
    """Require exactly one prediction per application, so PD_Predicted is never null."""
    duplicate = connection.execute(
        "SELECT SK_ID_CURR FROM source_predictions GROUP BY SK_ID_CURR HAVING COUNT(*) > 1 LIMIT 1"
    ).fetchone()
    if duplicate is not None:
        raise ValueError(f"Predictions repeat SK_ID_CURR value {duplicate[0]}")
    unscored = connection.execute(
        "SELECT SK_ID_CURR FROM source_application "
        "WHERE SK_ID_CURR NOT IN (SELECT SK_ID_CURR FROM source_predictions) LIMIT 1"
    ).fetchone()
    if unscored is not None:
        raise ValueError(f"Application {unscored[0]} has no prediction")


def _validate_no_suspicious_leakage(connection: duckdb.DuckDBPyConnection, path: Path) -> None:
    suspicious = connection.execute(
        f"SELECT Feature FROM read_parquet({quote_literal(str(path))}) "
        "WHERE IsSuspicious = 1 LIMIT 1"
    ).fetchone()
    if suspicious is not None:
        raise ValueError(f"Column {suspicious[0]} exceeds the univariate AUC ceiling")


def _register_derived_views(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(
        f"CREATE VIEW application_ext_source AS {_read_sql('application_ext_source.sql')}"
    )


def _write_independent_facts(
    connection: duckdb.DuckDBPyConnection, temporary_dir: Path
) -> dict[str, int]:
    row_counts: dict[str, int] = {}
    for table, filename in INDEPENDENT_FACT_FILES.items():
        destination = temporary_dir / f"{table}.parquet"
        _copy_query(connection, _read_sql(filename), destination)
        row_counts[table] = _count_rows(connection, destination)
    _validate_no_suspicious_leakage(connection, temporary_dir / "Fact_LeakageChecks.parquet")
    return row_counts


def _validate_previous_customer_keys(connection: duckdb.DuckDBPyConnection) -> None:
    mismatch = connection.execute(
        """
        WITH all_previous_rows AS (
            SELECT SK_ID_PREV, SK_ID_CURR FROM source_previous_application
            UNION ALL
            SELECT SK_ID_PREV, SK_ID_CURR FROM source_pos_cash
            UNION ALL
            SELECT SK_ID_PREV, SK_ID_CURR FROM source_installments
            UNION ALL
            SELECT SK_ID_PREV, SK_ID_CURR FROM source_credit_card
        )
        SELECT SK_ID_PREV
        FROM all_previous_rows
        GROUP BY SK_ID_PREV
        HAVING COUNT(DISTINCT SK_ID_CURR) > 1
        LIMIT 1
        """
    ).fetchone()
    if mismatch is not None:
        raise ValueError(f"SK_ID_PREV {mismatch[0]} maps to multiple SK_ID_CURR values")


def _copy_query(connection: duckdb.DuckDBPyConnection, query: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    sql = query.strip().removesuffix(";")
    connection.execute(
        f"COPY ({sql}) TO {quote_literal(str(destination))} " "(FORMAT PARQUET, COMPRESSION ZSTD)"
    )


def _copy_query_single_threaded(
    connection: duckdb.DuckDBPyConnection, query: str, destination: Path
) -> None:
    """Copy a query on one thread, so a rebuild writes byte-identical Parquet.

    Parallel floating-point SUM adds partial results in scheduling order, and the
    parallel Parquet writer cuts row groups in arrival order. Either one makes two
    builds of the same input differ, which breaks the byte-identical rerun rule.
    """
    setting = connection.execute("SELECT current_setting('threads')").fetchone()
    if setting is None:
        raise ValueError("DuckDB did not report its thread setting")
    connection.execute("SET threads = 1")
    try:
        _copy_query(connection, query, destination)
    finally:
        connection.execute(f"SET threads = {int(setting[0])}")


def _read_sql(filename: str) -> str:
    path = serving_sql_dir() / filename
    if not path.is_file():
        raise FileNotFoundError(f"Serving query does not exist: {path}")
    return path.read_text(encoding="utf-8")


def _register_customer_dimension(connection: duckdb.DuckDBPyConnection, path: Path) -> None:
    connection.execute(
        f"CREATE VIEW dim_customer AS SELECT * FROM read_parquet({quote_literal(str(path))})"
    )


def _register_category_dimensions(connection: duckdb.DuckDBPyConnection) -> None:
    registered_views = {row[0].casefold() for row in connection.execute("SHOW TABLES").fetchall()}
    for table in DIMENSION_TABLES:
        if table == "Dim_Customer":
            continue
        source_view = table.casefold()
        sql_view = DIMENSION_SQL_VIEWS[table]
        if source_view not in registered_views:
            raise ValueError(f"Dimension view {source_view} was not registered")
        if sql_view != source_view:
            connection.execute(f"CREATE VIEW {sql_view} AS SELECT * FROM {source_view}")


def _write_customer_dimension(connection: duckdb.DuckDBPyConnection, path: Path) -> int:
    _copy_query_single_threaded(connection, _read_sql("customer_dimension.sql"), path)
    _register_customer_dimension(connection, path)
    return _count_rows(connection, path)


def _count_rows(connection: duckdb.DuckDBPyConnection, path: Path) -> int:
    count = connection.execute(
        f"SELECT COUNT(*) FROM read_parquet({quote_literal(str(path))})"
    ).fetchone()
    if count is None:
        raise ValueError(f"Could not count rows in {path}")
    return int(count[0])


def _expected_union_count(connection: duckdb.DuckDBPyConnection, query: str) -> int:
    count = connection.execute(query).fetchone()
    if count is None:
        raise ValueError("A source-key count query returned no result")
    return int(count[0])


def _validate_fact_file(
    connection: duckdb.DuckDBPyConnection,
    table: str,
    path: Path,
    key_column: str,
    expected_rows: int,
) -> int:
    row_count = _count_rows(connection, path)
    if row_count != expected_rows:
        raise ValueError(f"{table} has {row_count} rows; expected {expected_rows}")
    duplicate = connection.execute(
        f'SELECT "{key_column}" FROM read_parquet({quote_literal(str(path))}) '
        f'GROUP BY "{key_column}" HAVING COUNT(*) > 1 LIMIT 1'
    ).fetchone()
    if duplicate is not None:
        raise ValueError(f"{table} repeats {key_column} value {duplicate[0]}")
    null_key = connection.execute(
        f"SELECT COUNT(*) FROM read_parquet({quote_literal(str(path))}) "
        f'WHERE "{key_column}" IS NULL'
    ).fetchone()
    if null_key is None or null_key[0]:
        raise ValueError(f"{table} contains null {key_column} values")
    return row_count


def _validate_customer_unknown_member(connection: duckdb.DuckDBPyConnection, path: Path) -> None:
    unknown_rows = connection.execute(
        f"SELECT COUNT(*) FROM read_parquet({quote_literal(str(path))}) "
        f"WHERE CustomerKey = {UNKNOWN_KEY}"
    ).fetchone()
    if unknown_rows is None or unknown_rows[0] != 1:
        raise ValueError("Dim_Customer must contain exactly one unknown member at key -1")


def _publish_files(temporary_dir: Path, output_dir: Path) -> None:
    for table in MART_TABLES:
        (temporary_dir / f"{table}.parquet").replace(output_dir / f"{table}.parquet")


def _validate_grain_facts(
    connection: duckdb.DuckDBPyConnection,
    temporary_dir: Path,
    expected_application_rows: int | None,
) -> dict[str, int]:
    application_rows = _expected_union_count(connection, APPLICATION_KEY_COUNT_SQL)
    if expected_application_rows is not None and application_rows != expected_application_rows:
        raise ValueError(
            f"Application source has {application_rows} rows; "
            f"expected {expected_application_rows}"
        )
    return {
        table: _validate_fact_file(
            connection,
            table,
            temporary_dir / f"{table}.parquet",
            key_column,
            _expected_union_count(connection, key_count_sql),
        )
        for table, _, key_column, key_count_sql in GRAIN_FACTS
    }


def build_mart(
    source_paths: dict[str, Path],
    output_dir: Path,
    dashboard_config: DashboardConfig,
    expected_application_rows: int | None = EXPECTED_APPLICATION_ROWS,
) -> dict[str, int]:
    """Build the serving mart from the seven Silver Parquet sources.

    The historical facts retain their parent keys. Monthly and event data are
    aggregated in DuckDB before writing, so SQL Server receives only compact
    application-, bureau-loan-, and previous-application-grain tables.
    """
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    row_counts: dict[str, int] = {}

    with tempfile.TemporaryDirectory(prefix="hcr-mart-", dir=output_dir.parent) as temp_name:
        temporary_dir = Path(temp_name)
        connection = duckdb.connect()
        try:
            _register_source_views(connection, source_paths)
            _validate_unique_source_keys(connection)
            _validate_previous_customer_keys(connection)
            _validate_feature_columns(connection)
            _validate_holdout_coverage(connection)
            _validate_prediction_coverage(connection)
            _register_derived_views(connection)

            customer_path = temporary_dir / "Dim_Customer.parquet"
            row_counts["Dim_Customer"] = _write_customer_dimension(connection, customer_path)
            _validate_customer_unknown_member(connection, customer_path)
            row_counts.update(
                build_application_dimensions(connection, temporary_dir, dashboard_config)
            )
            _register_category_dimensions(connection)

            for table, filename, _, _ in GRAIN_FACTS:
                copy = (
                    _copy_query_single_threaded if table in SINGLE_THREADED_FACTS else _copy_query
                )
                copy(connection, _read_sql(filename), temporary_dir / f"{table}.parquet")
            row_counts.update(
                _validate_grain_facts(connection, temporary_dir, expected_application_rows)
            )
            row_counts.update(_write_independent_facts(connection, temporary_dir))

            _publish_files(temporary_dir, output_dir)
        finally:
            connection.close()

    for table, rows in row_counts.items():
        logger.info("Built %s with %s rows", table, rows)
    return row_counts


def run() -> dict[str, int]:
    """Build the BI mart from the seven existing Silver Parquet files."""
    source_paths = {
        **{table: silver_path(table) for table in SILVER_SOURCES},
        HOLDOUT_SOURCE: holdout_ids_path(),
        FEATURES_SOURCE: features_path(FEATURE_VERSION, FEATURE_CONFIGURATION),
        PREDICTIONS_SOURCE: scored_applications_path(FEATURE_VERSION, FEATURE_CONFIGURATION),
        "univariate_auc": univariate_auc_path(FEATURE_CONFIGURATION),
        "feature_iv": feature_iv_path(),
        "gender_proxy": gender_proxy_path(),
        "ablation": ablation_results_path(FEATURE_VERSION, FEATURE_CONFIGURATION),
        "fairness_holdout": fairness_results_path(),
        "model_metrics": model_metrics_path(),
        "threshold_report": threshold_report_path(),
        "shap_global": shap_global_report_path(),
        "shap_local": shap_local_path(),
    }
    return build_mart(source_paths, mart_dir(), load_dashboard_config())


def main() -> None:
    """Build serving Parquet files for the SQL Server loader."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run()


if __name__ == "__main__":
    main()
