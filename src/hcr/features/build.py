"""Build reproducible customer-level feature matrices from the silver layer."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import duckdb
import pyarrow.parquet as parquet

from hcr.config import FeatureSpec, load_data_contract, load_feature_spec
from hcr.paths import (
    configs_dir,
    data_dir,
    ensure_parent,
    features_path,
    holdout_ids_path,
    manifest_path,
    silver_path,
    sql_dir,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

FEATURE_VERSION: Final = "v1"
CUSTOMER_KEY: Final = "SK_ID_CURR"
PREVIOUS_KEY: Final = "SK_ID_PREV"
SOURCE_TABLES: Final = (
    "application_train",
    "bureau",
    "bureau_balance",
    "previous_application",
    "pos_cash_balance",
    "installments_payments",
    "credit_card_balance",
    "history_presence_flags",
)
SOURCE_VIEWS: Final = {
    "application_train": "source_application",
    "bureau": "source_bureau",
    "bureau_balance": "source_bureau_balance",
    "previous_application": "source_previous_application",
    "pos_cash_balance": "source_pos_cash",
    "installments_payments": "source_installments",
    "credit_card_balance": "source_credit_card",
    "history_presence_flags": "source_history_presence_flags",
}
STAGE_ONE_RELATIONS: Final = {
    "bureau_balance": "bureau_balance_at_loan_grain",
    "pos_cash_balance": "pos_cash_at_contract_grain",
    "installments_payments": "installments_at_contract_grain",
    "credit_card_balance": "credit_card_at_contract_grain",
}
STAGE_TWO_RELATIONS: Final = {
    "bureau": "bureau_at_customer_grain",
    "previous_application": "previous_application_at_customer_grain",
}
SOURCE_SQL_FILES: Final = {
    "bureau_balance": "bureau_balance_agg.sql",
    "bureau": "bureau_agg.sql",
    "pos_cash_balance": "pos_cash_agg.sql",
    "installments_payments": "installments_agg.sql",
    "credit_card_balance": "credit_card_agg.sql",
    "previous_application": "previous_agg.sql",
}
AGGREGATIONS: Final = {
    "count": "COUNT",
    "sum": "SUM",
    "mean": "AVG",
    "max": "MAX",
    "min": "MIN",
    "std": "STDDEV_SAMP",
}
SQL_KEYWORDS: Final = frozenset(
    {"AND", "IN", "IS", "NOT", "NULL", "OR", "TRUE", "FALSE", "CASE", "WHEN", "THEN", "ELSE"}
)
IDENTIFIER_PATTERN: Final = re.compile(r"\b[A-Z][A-Z0-9_]*\b")
SIMPLE_DIVISION_PATTERN: Final = re.compile(r"^\s*([A-Z][A-Z0-9_]*)\s*/\s*([A-Z][A-Z0-9_]*)\s*$")
DUCKDB_MEMORY_LIMIT: Final = "8GB"
DUCKDB_THREADS: Final = 4


@dataclass(frozen=True)
class ColumnProvenance:
    """Source information for one generated matrix column."""

    column: str
    source_table: str
    source_column: str
    aggregation: str


def feature_column_name(
    prefix: str, column: str, aggregation: str, window_months: int | None = None
) -> str:
    """Return a feature name following the configured source naming contract."""
    feature_name = f"{prefix}_{column}_{aggregation.upper()}"
    if window_months is not None:
        feature_name = f"{feature_name}_{window_months}M"
    return feature_name


def render_aggregation_sql(
    source: str, source_spec: Mapping[str, Any], windows_months: Sequence[int]
) -> str:
    """Render a configured stage-one aggregation from its SQL template."""
    if source not in SOURCE_SQL_FILES:
        raise ValueError(f"No aggregation SQL template is registered for {source!r}")

    template = (sql_dir() / SOURCE_SQL_FILES[source]).read_text(encoding="utf-8")
    if "{{SELECT_LIST}}" not in template:
        return template

    prefix = _required_string(source_spec, "prefix", source)
    group_by = _required_string(source_spec, "group_by", source)
    time_column = _required_string(source_spec, "time_column", source)
    derived = _mapping(source_spec.get("derived", {}), f"sources.{source}.derived")
    aggregations = _aggregation_mapping(source_spec, source)
    columns = _source_columns(group_by, time_column, aggregations, derived)
    source_view = SOURCE_VIEWS[source]
    source_select = ",\n        ".join(_quote_identifier(column) for column in columns)
    derived_select = ",\n        ".join(
        f"{_render_expression(expression)} AS {_quote_identifier(name)}"
        for name, expression in derived.items()
    )
    source_projection = source_select
    if derived_select:
        source_projection = f"{source_projection},\n        {derived_select}"
    cte = (
        "WITH source_with_derived AS (\n"
        f"    SELECT\n        {source_projection}\n"
        f"    FROM {source_view}\n"
        ")"
    )
    select_list = _stage_one_select_list(
        prefix,
        group_by,
        aggregations,
        derived,
        _mapping(source_spec.get("trends", {}), f"sources.{source}.trends"),
        time_column,
        windows_months,
        bool(source_spec["windowed"]),
    )
    query = template.replace("{{SELECT_LIST}}", select_list).replace(
        "{{GROUP_BY}}", _quote_identifier(group_by)
    )
    return f"{cte}\n{query}"


def fold_stage_one(
    connection: duckdb.DuckDBPyConnection,
    source: str,
    feature_spec: FeatureSpec,
) -> str:
    """Fold one history table to its declared contract grain."""
    if source not in STAGE_ONE_RELATIONS:
        raise ValueError(f"Unknown stage-one source: {source}")
    source_spec = feature_spec.sources[source]
    query = render_aggregation_sql(source, source_spec, feature_spec.windows_months)
    relation = STAGE_ONE_RELATIONS[source]
    connection.execute(f"CREATE OR REPLACE TEMP VIEW {relation} AS {query}")
    _assert_unique_key(connection, relation, str(source_spec["group_by"]))
    logger.info("Created %s from %s", relation, source)
    return relation


def fold_stage_two(
    connection: duckdb.DuckDBPyConnection,
    source: str,
    feature_spec: FeatureSpec,
    stage_one_relations: Mapping[str, str],
) -> str:
    """Fold parent records and their stage-one summaries to customer grain."""
    if source not in STAGE_TWO_RELATIONS:
        raise ValueError(f"Unknown stage-two source: {source}")
    relation = STAGE_TWO_RELATIONS[source]
    if source == "bureau":
        query = (sql_dir() / SOURCE_SQL_FILES[source]).read_text(encoding="utf-8")
    else:
        query = _render_previous_aggregation(feature_spec, stage_one_relations)
    connection.execute(f"CREATE OR REPLACE TEMP VIEW {relation} AS {query}")
    _assert_unique_key(connection, relation, CUSTOMER_KEY)
    logger.info("Created %s from %s", relation, source)
    return relation


def assemble_matrix(
    connection: duckdb.DuckDBPyConnection,
    configuration: str,
    output_path: Path,
    expected_rows: int | None = None,
    feature_spec: FeatureSpec | None = None,
    input_paths: Sequence[Path] = (),
) -> tuple[tuple[str, ...], tuple[ColumnProvenance, ...]]:
    """Join customer-grain features to applications and write an immutable-layer output."""
    spec = feature_spec or load_feature_spec()
    if configuration not in spec.configurations:
        raise ValueError(f"Unknown feature configuration: {configuration}")
    if output_path.resolve() in {path.resolve() for path in input_paths}:
        raise ValueError("Feature output path must not overwrite one of its input files")

    matrix_columns, projection, joins = _matrix_projection(connection, configuration, spec)
    connection.execute(
        "CREATE OR REPLACE TEMP VIEW assembled_feature_matrix AS "
        f"SELECT {projection} FROM source_application AS application {joins}"
    )
    _assert_unique_key(connection, "assembled_feature_matrix", CUSTOMER_KEY)
    row_count_result = connection.execute(
        "SELECT COUNT(*) FROM assembled_feature_matrix"
    ).fetchone()
    if row_count_result is None:
        raise RuntimeError("DuckDB returned no row while counting the feature matrix")
    row_count = int(row_count_result[0])
    if expected_rows is not None and row_count != expected_rows:
        raise ValueError(f"Feature matrix has {row_count} rows, expected {expected_rows}")

    destination = ensure_parent(output_path)
    temporary_path = destination.with_name(f"{destination.name}.tmp")
    if temporary_path.exists():
        temporary_path.unlink()
    copy_path = _sql_string(str(temporary_path.resolve()))
    connection.execute(
        f"COPY (SELECT {', '.join(_quote_identifier(column) for column in matrix_columns)} "
        f"FROM assembled_feature_matrix ORDER BY {_quote_identifier(CUSTOMER_KEY)}) "
        f"TO '{copy_path}' "
        "(FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    temporary_path.replace(destination)
    provenance = _build_provenance(matrix_columns, connection, spec)
    logger.info("Wrote %s rows and %s columns to %s", row_count, len(matrix_columns), destination)
    return matrix_columns, provenance


def write_manifest(
    destination: Path,
    columns: Sequence[str],
    provenance: Sequence[ColumnProvenance],
    source_hashes: Mapping[str, str],
    feature_spec_hash: str,
) -> Path:
    """Write a deterministic manifest describing a feature matrix."""
    provenance_columns = [entry.column for entry in provenance]
    if set(columns) != set(provenance_columns) or len(provenance_columns) != len(
        set(provenance_columns)
    ):
        raise ValueError("Manifest provenance must describe every matrix column exactly once")
    manifest = {
        "feature_version": FEATURE_VERSION,
        "feature_spec_sha256": feature_spec_hash,
        "columns": list(columns),
        "provenance": [asdict(entry) for entry in sorted(provenance, key=lambda item: item.column)],
        "source_hashes": dict(sorted(source_hashes.items())),
    }
    manifest_destination = ensure_parent(destination)
    manifest_destination.write_text(
        json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest_destination


def build_feature_matrices(
    source_paths: Mapping[str, Path],
    configurations: Sequence[str],
    expected_rows: int | None,
    feature_spec: FeatureSpec | None = None,
    holdout_path: Path | None = None,
    output_paths: Mapping[str, Path] | None = None,
) -> dict[str, Path]:
    """Build configured matrices and manifests from explicit silver-layer inputs."""
    spec = feature_spec or load_feature_spec()
    required_holdout_path = holdout_path or holdout_ids_path()
    if not required_holdout_path.is_file():
        raise FileNotFoundError(
            f"Holdout IDs must be split before feature aggregation: {required_holdout_path}"
        )
    if not configurations or len(configurations) != len(set(configurations)):
        raise ValueError("Feature configurations must be non-empty and unique")
    unknown_configurations = set(configurations).difference(spec.configurations)
    if unknown_configurations:
        raise ValueError(f"Unknown feature configurations: {sorted(unknown_configurations)}")
    if output_paths is not None and set(output_paths) != set(configurations):
        raise ValueError("Output paths must be supplied for every requested configuration only")
    missing_sources = set(SOURCE_TABLES).difference(source_paths)
    if missing_sources:
        raise ValueError(f"Missing source paths: {sorted(missing_sources)}")
    for source, path in source_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required feature source does not exist: {path}")
        if source not in SOURCE_TABLES:
            raise ValueError(f"Unknown feature source: {source}")
    destinations = {
        configuration: (
            output_paths[configuration]
            if output_paths is not None
            else features_path(FEATURE_VERSION, configuration)
        )
        for configuration in configurations
    }
    if len({path.resolve() for path in destinations.values()}) != len(destinations):
        raise ValueError("Each feature configuration must have a distinct output path")
    source_locations = {path.resolve() for path in source_paths.values()}
    if source_locations.intersection(path.resolve() for path in destinations.values()):
        raise ValueError("Feature output paths must not overwrite source files")
    temporary_dir = data_dir() / "duckdb_tmp"
    temporary_dir.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect()
    try:
        connection.execute(f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}'")
        connection.execute(f"SET threads = {DUCKDB_THREADS}")
        connection.execute(f"SET temp_directory = '{_sql_string(str(temporary_dir.resolve()))}'")
        connection.execute("SET preserve_insertion_order = false")
        _register_sources(connection, source_paths)
        stage_one_relations = {
            source: fold_stage_one(connection, source, spec) for source in STAGE_ONE_RELATIONS
        }
        fold_stage_two(connection, "bureau", spec, stage_one_relations)
        previous_children = {
            source: stage_one_relations[source]
            for source in ("pos_cash_balance", "installments_payments", "credit_card_balance")
        }
        fold_stage_two(connection, "previous_application", spec, previous_children)
        connection.execute(
            "CREATE OR REPLACE TEMP VIEW application_ratios AS "
            + (sql_dir() / "application_ratios.sql").read_text(encoding="utf-8")
        )
        source_hashes = {source: _sha256_file(path) for source, path in source_paths.items()}
        feature_spec_hash = _sha256_file(configs_dir() / "features.yml")
        outputs: dict[str, Path] = {}
        for configuration in configurations:
            output_path = destinations[configuration]
            columns, provenance = assemble_matrix(
                connection,
                configuration,
                output_path,
                expected_rows,
                spec,
                tuple(source_paths.values()),
            )
            write_manifest(
                (
                    manifest_path(FEATURE_VERSION, configuration)
                    if output_paths is None
                    else output_path.with_suffix(".manifest.json")
                ),
                columns,
                provenance,
                source_hashes,
                feature_spec_hash,
            )
            outputs[configuration] = output_path
        return outputs
    finally:
        connection.close()


def run(configuration: str = "full") -> Path:
    """Build one feature matrix after the holdout split artifact exists."""
    if not holdout_ids_path().is_file():
        raise FileNotFoundError(
            f"Holdout IDs must be split before feature aggregation: {holdout_ids_path()}"
        )
    contract = load_data_contract()
    source_paths = {table: silver_path(table) for table in SOURCE_TABLES}
    expected_rows = contract.tables["application_train"].rows
    return build_feature_matrices(
        source_paths, (configuration,), expected_rows, load_feature_spec()
    )[configuration]


def main() -> None:
    """Build both feature configurations from the silver layer."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not holdout_ids_path().is_file():
        raise FileNotFoundError(
            f"Holdout IDs must be split before feature aggregation: {holdout_ids_path()}"
        )
    contract = load_data_contract()
    source_paths = {table: silver_path(table) for table in SOURCE_TABLES}
    feature_spec = load_feature_spec()
    build_feature_matrices(
        source_paths,
        tuple(feature_spec.configurations),
        contract.tables["application_train"].rows,
        feature_spec,
    )


def _render_previous_aggregation(
    feature_spec: FeatureSpec, stage_one_relations: Mapping[str, str]
) -> str:
    """Generate the previous-application customer fold with three child sources."""
    source = "previous_application"
    source_spec = feature_spec.sources[source]
    prefix = str(source_spec["prefix"])
    group_by = str(source_spec["group_by"])
    time_column = str(source_spec["time_column"])
    derived = _mapping(source_spec.get("derived", {}), f"sources.{source}.derived")
    aggregations = _aggregation_mapping(source_spec, source)
    parent_columns = _source_columns(
        group_by, time_column, aggregations, derived, extra=(PREVIOUS_KEY,)
    )
    projections = [
        f"parent.{_quote_identifier(column)}" for column in dict.fromkeys(parent_columns)
    ]
    projections.extend(
        f"{_render_expression(expression)} AS {_quote_identifier(name)}"
        for name, expression in derived.items()
    )
    joins: list[str] = []
    child_columns: list[str] = []
    for child_source in ("pos_cash_balance", "installments_payments", "credit_card_balance"):
        relation = stage_one_relations[child_source]
        child_spec = feature_spec.sources[child_source]
        child_prefix = str(child_spec["prefix"])
        child_key = str(child_spec["group_by"])
        feature_names = _stage_one_feature_names(child_spec, feature_spec.windows_months)
        alias = f"child_{child_prefix.lower()}"
        joins.append(
            f"LEFT JOIN {relation} AS {alias} "
            f"ON parent.{_quote_identifier(PREVIOUS_KEY)} = "
            f"{alias}.{_quote_identifier(child_key)}"
        )
        for feature in feature_names:
            projections.append(f"{alias}.{_quote_identifier(feature)}")
            child_columns.append(feature)
    joined_source = (
        "    SELECT\n        "
        + ",\n        ".join(projections)
        + "\n    FROM source_previous_application AS parent\n    "
        + "\n    ".join(joins)
    )
    select_expressions = _aggregate_expressions(
        prefix,
        aggregations,
        derived,
        time_column,
        feature_spec.windows_months,
        bool(source_spec["windowed"]),
    )
    select_expressions.insert(0, _quote_identifier(group_by))
    for child_feature in child_columns:
        select_expressions.extend(_child_rollup_expressions(child_feature))
    template = (sql_dir() / SOURCE_SQL_FILES[source]).read_text(encoding="utf-8")
    return (
        template.replace("{{JOINED_SOURCE}}", joined_source)
        .replace("{{SELECT_LIST}}", ",\n    ".join(select_expressions))
        .replace("{{GROUP_BY}}", _quote_identifier(group_by))
    )


def _stage_one_select_list(
    prefix: str,
    group_by: str,
    aggregations: Mapping[str, Sequence[str]],
    derived: Mapping[str, str],
    trends: Mapping[str, Any],
    time_column: str,
    windows_months: Sequence[int],
    windowed: bool,
) -> str:
    expressions = _aggregate_expressions(
        prefix, aggregations, derived, time_column, windows_months, windowed
    )
    for column, trend in trends.items():
        if trend != "regr_slope":
            raise ValueError(f"Unsupported trend aggregation: {trend}")
        expressions.append(
            f"REGR_SLOPE(CAST({_quote_identifier(column)} AS DOUBLE), "
            f"{_quote_identifier(time_column)}) AS "
            f"{_quote_identifier(feature_column_name(prefix, column, 'slope'))}"
        )
    return ",\n    ".join([_quote_identifier(group_by), *expressions])


def _aggregate_expressions(
    prefix: str,
    aggregations: Mapping[str, Sequence[str]],
    derived: Mapping[str, str],
    time_column: str,
    windows_months: Sequence[int],
    windowed: bool,
) -> list[str]:
    expressions: list[str] = []
    for column, functions in aggregations.items():
        is_boolean = column in derived and _is_boolean_expression(derived[column])
        for function in functions:
            expressions.append(
                _aggregate_expression(prefix, column, function, None, time_column, is_boolean)
            )
            if windowed:
                for months in windows_months:
                    expressions.append(
                        _aggregate_expression(
                            prefix, column, function, months, time_column, is_boolean
                        )
                    )
    return expressions


def _aggregate_expression(
    prefix: str,
    column: str,
    function: str,
    window_months: int | None,
    time_column: str,
    is_boolean: bool,
) -> str:
    if function not in AGGREGATIONS:
        raise ValueError(f"Unsupported aggregation: {function}")
    aggregate = AGGREGATIONS[function]
    value = _quote_identifier(column)
    if is_boolean and function in {"sum", "mean"}:
        target_type = "INTEGER" if function == "sum" else "DOUBLE"
        value = f"CAST({value} AS {target_type})"
    expression = f"{aggregate}({value})"
    if window_months is not None:
        threshold = _window_threshold(time_column, window_months)
        expression = f"{expression} FILTER (WHERE {_quote_identifier(time_column)} >= {threshold})"
    feature_name = feature_column_name(prefix, column, function, window_months)
    return f"{expression} AS {_quote_identifier(feature_name)}"


def _child_rollup_expressions(feature: str) -> list[str]:
    return [
        f"{AGGREGATIONS[function]}({_quote_identifier(feature)}) "
        f"AS {_quote_identifier(f'{feature}_{function.upper()}')}"
        for function in ("mean", "max")
    ]


def _stage_one_feature_names(
    source_spec: Mapping[str, Any], windows_months: Sequence[int]
) -> tuple[str, ...]:
    prefix = str(source_spec["prefix"])
    aggregations = _aggregation_mapping(source_spec, prefix)
    names: list[str] = []
    for column, functions in aggregations.items():
        for function in functions:
            names.append(feature_column_name(prefix, column, function))
            if bool(source_spec["windowed"]):
                names.extend(
                    feature_column_name(prefix, column, function, months)
                    for months in windows_months
                )
    trends = _mapping(source_spec.get("trends", {}), "source.trends")
    for column, trend in trends.items():
        if trend == "regr_slope":
            names.append(feature_column_name(prefix, column, "slope"))
    return tuple(names)


def _matrix_projection(
    connection: duckdb.DuckDBPyConnection, configuration: str, feature_spec: FeatureSpec
) -> tuple[tuple[str, ...], str, str]:
    config = feature_spec.configurations[configuration]
    excluded = set(config.get("excluded_columns", ()))
    application_columns = _relation_columns(connection, "source_application")
    ratio_columns = _relation_columns(connection, "application_ratios")
    flag_columns = _relation_columns(connection, "source_history_presence_flags")
    projections: list[str] = []
    joins = [
        "LEFT JOIN application_ratios AS ratios "
        f"ON application.{_quote_identifier(CUSTOMER_KEY)} = "
        f"ratios.{_quote_identifier(CUSTOMER_KEY)}",
        "LEFT JOIN source_history_presence_flags AS presence "
        f"ON application.{_quote_identifier(CUSTOMER_KEY)} = "
        f"presence.{_quote_identifier(CUSTOMER_KEY)}",
    ]
    columns: list[str] = []
    for column in application_columns:
        if column not in excluded:
            projections.append(f"application.{_quote_identifier(column)}")
            columns.append(column)
    for column in ratio_columns:
        if column != CUSTOMER_KEY and column not in excluded:
            projections.append(f"ratios.{_quote_identifier(column)}")
            columns.append(column)
    for column in flag_columns:
        if column != CUSTOMER_KEY and column not in excluded:
            projections.append(f"presence.{_quote_identifier(column)}")
            columns.append(column)

    for _, alias, relation in (
        ("bureau", "bureau", STAGE_TWO_RELATIONS["bureau"]),
        (
            "previous_application",
            "previous",
            STAGE_TWO_RELATIONS["previous_application"],
        ),
    ):
        relation_columns = _relation_columns(connection, relation)
        joins.append(
            f"LEFT JOIN {relation} AS {alias} "
            f"ON application.{_quote_identifier(CUSTOMER_KEY)} = "
            f"{alias}.{_quote_identifier(CUSTOMER_KEY)}"
        )
        for column in relation_columns:
            if column != CUSTOMER_KEY and column not in excluded:
                expression = f"{alias}.{_quote_identifier(column)}"
                if _is_count_feature(column):
                    expression = f"COALESCE({expression}, 0)"
                projections.append(f"{expression} AS {_quote_identifier(column)}")
                columns.append(column)
    if len(columns) != len(set(columns)):
        duplicates = sorted({column for column in columns if columns.count(column) > 1})
        raise ValueError(f"Feature matrix columns are not unique: {duplicates}")
    return tuple(columns), ", ".join(projections), "\n".join(joins)


def _is_count_feature(column: str) -> bool:
    return bool(re.search(r"_COUNT(?:_\d+M)?$", column))


def _build_provenance(
    columns: Sequence[str], connection: duckdb.DuckDBPyConnection, feature_spec: FeatureSpec
) -> tuple[ColumnProvenance, ...]:
    application_columns = set(_relation_columns(connection, "source_application"))
    flag_columns = set(_relation_columns(connection, "source_history_presence_flags"))
    ratio_columns = set(_relation_columns(connection, "application_ratios"))
    catalog = _aggregation_catalog(feature_spec)
    provenance: list[ColumnProvenance] = []
    for column in columns:
        if column in application_columns:
            provenance.append(ColumnProvenance(column, "application_train", column, "source"))
        elif column in flag_columns:
            provenance.append(ColumnProvenance(column, "history_presence_flags", column, "absence"))
        elif column in ratio_columns:
            ratio_name = column.removeprefix("APP_")
            expression = feature_spec.application_ratios[ratio_name]
            provenance.append(ColumnProvenance(column, "application_train", expression, "ratio"))
        else:
            try:
                source, source_column, aggregation = catalog[column]
            except KeyError as error:
                raise ValueError(
                    f"No aggregation provenance for feature column {column}"
                ) from error
            provenance.append(ColumnProvenance(column, source, source_column, aggregation))
    return tuple(provenance)


def _aggregation_catalog(feature_spec: FeatureSpec) -> dict[str, tuple[str, str, str]]:
    catalog: dict[str, tuple[str, str, str]] = {}
    for source, source_spec in feature_spec.sources.items():
        prefix = str(source_spec["prefix"])
        aggregations = _aggregation_mapping(source_spec, source)
        for column, functions in aggregations.items():
            for function in functions:
                catalog[feature_column_name(prefix, column, function)] = (
                    source,
                    column,
                    function,
                )
                if bool(source_spec["windowed"]):
                    for months in feature_spec.windows_months:
                        catalog[feature_column_name(prefix, column, function, months)] = (
                            source,
                            column,
                            f"{function}_{months}M",
                        )
        trends = _mapping(source_spec.get("trends", {}), f"sources.{source}.trends")
        for column, trend in trends.items():
            if trend == "regr_slope":
                catalog[feature_column_name(prefix, column, "slope")] = (
                    source,
                    column,
                    "slope",
                )
        if source == "previous_application":
            catalog.update(_child_aggregation_catalog(feature_spec))
    return catalog


def _child_aggregation_catalog(
    feature_spec: FeatureSpec,
) -> dict[str, tuple[str, str, str]]:
    catalog: dict[str, tuple[str, str, str]] = {}
    for source in ("pos_cash_balance", "installments_payments", "credit_card_balance"):
        child_spec = feature_spec.sources[source]
        for feature in _stage_one_feature_names(child_spec, feature_spec.windows_months):
            for function in ("mean", "max"):
                name = f"{feature}_{function.upper()}"
                catalog[name] = (
                    source,
                    feature,
                    f"{function}_by_previous_application",
                )
    return catalog


def _register_sources(
    connection: duckdb.DuckDBPyConnection, source_paths: Mapping[str, Path]
) -> None:
    for source, path in source_paths.items():
        columns = parquet.read_schema(path).names
        projection = ", ".join(_quote_identifier(column) for column in columns)
        view = SOURCE_VIEWS[source]
        connection.execute(
            f"CREATE VIEW {view} AS SELECT {projection} "
            f"FROM read_parquet('{_sql_string(str(path.resolve()))}')"
        )
    _assert_unique_key(connection, "source_application", CUSTOMER_KEY)
    _assert_unique_key(connection, "source_history_presence_flags", CUSTOMER_KEY)


def _relation_columns(connection: duckdb.DuckDBPyConnection, relation: str) -> tuple[str, ...]:
    return tuple(str(row[0]) for row in connection.execute(f"DESCRIBE {relation}").fetchall())


def _assert_unique_key(connection: duckdb.DuckDBPyConnection, relation: str, key: str) -> None:
    quoted_key = _quote_identifier(key)
    invalid = connection.execute(
        f"SELECT COUNT(*) - COUNT(DISTINCT {quoted_key}) FROM {relation}"
    ).fetchone()
    nulls = connection.execute(
        f"SELECT COUNT(*) FROM {relation} WHERE {quoted_key} IS NULL"
    ).fetchone()
    if invalid is None or nulls is None:
        raise RuntimeError(f"DuckDB returned no row while validating {relation}.{key}")
    if int(invalid[0]) or int(nulls[0]):
        raise ValueError(f"{relation}.{key} must be unique and non-null")


def _source_columns(
    group_by: str,
    time_column: str,
    aggregations: Mapping[str, Sequence[str]],
    derived: Mapping[str, str],
    extra: Sequence[str] = (),
) -> tuple[str, ...]:
    required = {group_by, time_column, *extra}
    for column in aggregations:
        if column not in derived:
            required.add(column)
    for expression in derived.values():
        required.update(_expression_identifiers(expression))
    return tuple(sorted(required))


def _render_expression(expression: str) -> str:
    division = SIMPLE_DIVISION_PATTERN.fullmatch(expression)
    if division:
        numerator, denominator = division.groups()
        return f"{_quote_identifier(numerator)} / " f"NULLIF({_quote_identifier(denominator)}, 0)"
    if "/" in expression:
        raise ValueError(f"Unsupported division expression: {expression}")
    return IDENTIFIER_PATTERN.sub(
        lambda match: (
            match.group(0) if match.group(0) in SQL_KEYWORDS else _quote_identifier(match.group(0))
        ),
        expression,
    )


def _expression_identifiers(expression: str) -> set[str]:
    return {token for token in IDENTIFIER_PATTERN.findall(expression) if token not in SQL_KEYWORDS}


def _is_boolean_expression(expression: str) -> bool:
    return bool(re.search(r"(?:=|<>|>=|<=|>|<|\bIN\b)", expression))


def _aggregation_mapping(source_spec: Mapping[str, Any], source: str) -> dict[str, tuple[str, ...]]:
    raw_aggregations = _mapping(
        source_spec.get("aggregations", {}), f"sources.{source}.aggregations"
    )
    return {
        column: tuple(str(function) for function in functions)
        for column, functions in raw_aggregations.items()
    }


def _window_threshold(time_column: str, window_months: int) -> int:
    multiplier = 30 if time_column.startswith("DAYS_") else 1
    return -(window_months * multiplier)


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping")
    return value


def _required_string(source_spec: Mapping[str, Any], key: str, source: str) -> str:
    value = source_spec.get(key)
    if not isinstance(value, str):
        raise TypeError(f"sources.{source}.{key} must be a string")
    return value


def _quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _sql_string(value: str) -> str:
    return value.replace("'", "''")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
