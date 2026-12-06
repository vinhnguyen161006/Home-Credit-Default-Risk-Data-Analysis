"""Build deterministic serving dimensions from the application source."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Final

import duckdb
import polars as pl

from hcr.config import load_model_config

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from hcr.config import DashboardConfig

logger = logging.getLogger(__name__)

UNKNOWN_LABEL: Final = "Unknown"
UNKNOWN_KEY: Final = -1
UNKNOWN_SORT_ORDER: Final = 0

AGE_BANDS: Final = ("<25", "25-34", "35-44", "45-54", "55-64", "65+")
AGE_BAND_BREAKS: Final = (25, 35, 45, 55, 65)
INCOME_BANDS: Final = ("<50K", "50K-<100K", "100K-<150K", "150K-<250K", "250K+")
EDUCATION_ORDER: Final = (
    "Lower secondary",
    "Secondary / secondary special",
    "Incomplete higher",
    "Higher education",
    "Academic degree",
)
DELINQUENCY_BANDS: Final = (
    "No instalment history",
    "Never late",
    "1-30 days",
    "31-60 days",
    "61-90 days",
    "90+ days",
)
PREV_REFUSAL_BANDS: Final = (
    "No previous application",
    "Never refused",
    "Refused once",
    "Refused 2+",
)
UTILIZATION_BANDS: Final = (
    "No credit card",
    "0%",
    "0-30%",
    "30-50%",
    "50-80%",
    "80-100%",
    "Over 100%",
)
EMPLOYMENT_BANDS: Final = (
    "Not employed",
    "<1 year",
    "1-3 years",
    "3-5 years",
    "5-10 years",
    "10-20 years",
    "20+ years",
)
PAYMENT_RATIO_BANDS: Final = (
    "No instalment history",
    "Under 50%",
    "50-90%",
    "90-99%",
    "Paid in full",
    "Overpaid",
)
FIXED_BAND_TABLES: Final = frozenset(
    {
        "Dim_AgeBand",
        "Dim_IncomeBand",
        "Dim_DelinquencyBand",
        "Dim_PrevRefusalBand",
        "Dim_UtilizationBand",
        "Dim_EmploymentBand",
        "Dim_PaymentRatioBand",
    }
)

EXT_SOURCE_BAND_COUNT: Final = 10
EXT_SOURCE_BAND_PREFIX: Final = "D"
EXT_SOURCE_TABLE: Final = "Dim_ExtSourceBand"
INCOME_TYPE_TABLE: Final = "Dim_IncomeType"
INCOME_TYPE_GROUP_VIEW: Final = "income_type_groups"
THRESHOLD_TABLE: Final = "Dim_Threshold"
THRESHOLD_PERCENT_MIN: Final = 1
THRESHOLD_PERCENT_MAX: Final = 60
THRESHOLD_SCALE: Final = 100


@dataclass(frozen=True)
class DimensionSpec:
    """Source and ordering rules for one application dimension."""

    table: str
    key: str
    value: str
    expected_rows: int
    ordered_values: tuple[str, ...] | None = None


DIMENSION_SPECS: Final = (
    DimensionSpec("Dim_Occupation", "OccupationKey", "OCCUPATION_TYPE", 19),
    DimensionSpec("Dim_Organization", "OrgKey", "ORGANIZATION_TYPE", 59),
    DimensionSpec("Dim_Education", "EducationKey", "NAME_EDUCATION_TYPE", 6, EDUCATION_ORDER),
    DimensionSpec("Dim_ContractType", "ContractKey", "NAME_CONTRACT_TYPE", 3),
    DimensionSpec("Dim_HousingType", "HousingKey", "NAME_HOUSING_TYPE", 7),
    DimensionSpec("Dim_FamilyStatus", "FamilyKey", "NAME_FAMILY_STATUS", 7),
    DimensionSpec("Dim_AgeBand", "AgeBandKey", "AGE_BAND", 7, AGE_BANDS),
    DimensionSpec("Dim_IncomeBand", "IncomeBandKey", "INCOME_BAND", 6, INCOME_BANDS),
    DimensionSpec("Dim_RiskBand", "RiskBandKey", "RISK_BAND", 6, ()),
    DimensionSpec("Dim_Gender", "GenderKey", "CODE_GENDER", 3),
    DimensionSpec(
        "Dim_DelinquencyBand", "DelinquencyBandKey", "DELINQUENCY_BAND", 7, DELINQUENCY_BANDS
    ),
    DimensionSpec(
        "Dim_PrevRefusalBand", "PrevRefusalBandKey", "PREV_REFUSAL_BAND", 5, PREV_REFUSAL_BANDS
    ),
    DimensionSpec(
        "Dim_UtilizationBand", "UtilizationBandKey", "UTILIZATION_BAND", 8, UTILIZATION_BANDS
    ),
    DimensionSpec(
        "Dim_EmploymentBand", "EmploymentBandKey", "EMPLOYMENT_BAND", 8, EMPLOYMENT_BANDS
    ),
    DimensionSpec(
        "Dim_PaymentRatioBand",
        "PaymentRatioBandKey",
        "PAYMENT_RATIO_BAND",
        7,
        PAYMENT_RATIO_BANDS,
    ),
)


def build_dimension_frame(
    values: Sequence[str],
    key_column: str,
    value_column: str,
    ordered_values: tuple[str, ...] | None = None,
) -> pl.DataFrame:
    """Assign stable integer keys and include one unknown member."""
    observed_values = {value for value in values if value and value != UNKNOWN_LABEL}
    if ordered_values is None:
        sorted_values = sorted(observed_values)
    else:
        unexpected = observed_values.difference(ordered_values)
        if unexpected:
            raise ValueError(f"Unexpected values in {value_column}: {sorted(unexpected)}")
        sorted_values = [value for value in ordered_values if value in observed_values]

    rows = [(UNKNOWN_KEY, UNKNOWN_LABEL, UNKNOWN_SORT_ORDER)]
    for index, value in enumerate(sorted_values, start=1):
        order = ordered_values.index(value) + 1 if ordered_values is not None else index
        rows.append((index, value, order))
    return pl.DataFrame(
        rows,
        schema={key_column: pl.Int32, value_column: pl.String, "SortOrder": pl.Int16},
        orient="row",
    )


def group_rare_categories(
    counts: Mapping[str, int], min_count: int, other_label: str
) -> dict[str, str]:
    """Map each category to itself, or to the other label when it has too few rows."""
    return {
        category: category if count >= min_count else other_label
        for category, count in counts.items()
    }


def income_type_order(
    counts: Mapping[str, int], mapping: Mapping[str, str], other_label: str
) -> tuple[str, ...]:
    """Order the grouped income types by application count, with the other group last."""
    totals: dict[str, int] = {}
    for category, count in counts.items():
        group = mapping[category]
        totals[group] = totals.get(group, 0) + count
    named = sorted(
        (group for group in totals if group != other_label), key=lambda g: (-totals[g], g)
    )
    return (*named, other_label) if other_label in totals else tuple(named)


def build_ext_source_band_frame(cut_points: Sequence[float]) -> pl.DataFrame:
    """Build the decile bands of the mean external score from nine cut points.

    The first band has no lower bound and the last no upper bound, stored as null because
    SQL Server cannot hold infinity. A value equal to a cut point belongs to the upper band.

    Raises:
        ValueError: If there are not exactly nine cut points or they do not strictly increase.
    """
    expected = EXT_SOURCE_BAND_COUNT - 1
    if len(cut_points) != expected:
        raise ValueError(f"Expected {expected} cut points, received {len(cut_points)}")
    if any(low >= high for low, high in pairwise(cut_points)):
        raise ValueError("Cut points must be strictly increasing")
    lower_bounds = [None, *cut_points]
    upper_bounds = [*cut_points, None]
    rows: list[tuple[int, str, float | None, float | None, int]] = [
        (UNKNOWN_KEY, UNKNOWN_LABEL, None, None, UNKNOWN_SORT_ORDER)
    ]
    for position, (low, high) in enumerate(zip(lower_bounds, upper_bounds, strict=True), start=1):
        rows.append((position, f"{EXT_SOURCE_BAND_PREFIX}{position:02d}", low, high, position))
    return pl.DataFrame(
        rows,
        schema={
            "ExtSourceBandKey": pl.Int32,
            "EXT_SOURCE_BAND": pl.String,
            "LowerBound": pl.Float64,
            "UpperBound": pl.Float64,
            "SortOrder": pl.Int16,
        },
        orient="row",
    )


def _source_values(connection: duckdb.DuckDBPyConnection, source_column: str) -> list[str]:
    result = connection.execute(
        f'SELECT DISTINCT "{source_column}" FROM source_application '
        f'WHERE "{source_column}" IS NOT NULL AND "{source_column}" <> ?',
        [UNKNOWN_LABEL],
    )
    return sorted(row[0] for row in result.fetchall())


def _publish_dimension(
    connection: duckdb.DuckDBPyConnection, output_dir: Path, table: str, frame: pl.DataFrame
) -> int:
    connection.register(table.casefold(), frame)
    frame.write_parquet(output_dir / f"{table}.parquet", compression="zstd")
    return len(frame)


def _write_dimension(
    connection: duckdb.DuckDBPyConnection,
    output_dir: Path,
    spec: DimensionSpec,
    values: Sequence[str],
    ordered_values: tuple[str, ...] | None,
) -> int:
    dimension = build_dimension_frame(values, spec.key, spec.value, ordered_values)
    if ordered_values is None:
        dimension = dimension.drop("SortOrder")
    if len(dimension) != spec.expected_rows:
        logger.warning(
            "%s has %s rows; the specification expects %s",
            spec.table,
            len(dimension),
            spec.expected_rows,
        )
    return _publish_dimension(connection, output_dir, spec.table, dimension)


def _income_type_dimension(
    connection: duckdb.DuckDBPyConnection, output_dir: Path, config: DashboardConfig
) -> int:
    rows = connection.execute(
        "SELECT NAME_INCOME_TYPE, COUNT(*) FROM source_application "
        "WHERE NAME_INCOME_TYPE IS NOT NULL GROUP BY NAME_INCOME_TYPE"
    ).fetchall()
    counts = {name: int(count) for name, count in rows}
    mapping = group_rare_categories(
        counts, config.min_income_type_applications, config.other_income_type_label
    )
    connection.register(
        INCOME_TYPE_GROUP_VIEW,
        pl.DataFrame(
            {"NAME_INCOME_TYPE": list(mapping), "INCOME_TYPE_GROUP": list(mapping.values())},
            schema={"NAME_INCOME_TYPE": pl.String, "INCOME_TYPE_GROUP": pl.String},
        ),
    )
    ordered = income_type_order(counts, mapping, config.other_income_type_label)
    spec = DimensionSpec(INCOME_TYPE_TABLE, "IncomeTypeKey", "INCOME_TYPE_GROUP", 6, ordered)
    return _write_dimension(connection, output_dir, spec, list(ordered), ordered)


def _ext_source_band_dimension(connection: duckdb.DuckDBPyConnection, output_dir: Path) -> int:
    levels = ", ".join(str(i / EXT_SOURCE_BAND_COUNT) for i in range(1, EXT_SOURCE_BAND_COUNT))
    row = connection.execute(
        f"SELECT quantile_cont(EXT_SOURCE_MEAN, [{levels}]) FROM application_ext_source "
        "WHERE EXT_SOURCE_MEAN IS NOT NULL "
        "AND SK_ID_CURR NOT IN (SELECT SK_ID_CURR FROM source_holdout_ids)"
    ).fetchone()
    if row is None or row[0] is None:
        raise ValueError("No training rows carry an external score")
    frame = build_ext_source_band_frame([float(point) for point in row[0]])
    return _publish_dimension(connection, output_dir, EXT_SOURCE_TABLE, frame)


def _threshold_dimension(connection: duckdb.DuckDBPyConnection, output_dir: Path) -> int:
    frame = connection.execute(
        f"SELECT CAST(percent / {THRESHOLD_SCALE}.0 AS DECIMAL(4, 2)) AS Threshold "
        f"FROM range({THRESHOLD_PERCENT_MIN}, {THRESHOLD_PERCENT_MAX + 1}) AS steps(percent) "
        "ORDER BY percent"
    ).pl()
    return _publish_dimension(connection, output_dir, THRESHOLD_TABLE, frame)


def build_application_dimensions(
    connection: duckdb.DuckDBPyConnection, output_dir: Path, config: DashboardConfig
) -> dict[str, int]:
    """Build and register every serving dimension, returning the row count of each."""
    row_counts: dict[str, int] = {}
    for spec in DIMENSION_SPECS:
        ordered_values = spec.ordered_values
        if spec.table in FIXED_BAND_TABLES:
            values = list(ordered_values or ())
        elif spec.table == "Dim_RiskBand":
            ordered_values = tuple(band.label for band in load_model_config().scorecard.bands)
            values = list(ordered_values)
        else:
            values = _source_values(connection, spec.value)
        row_counts[spec.table] = _write_dimension(
            connection, output_dir, spec, values, ordered_values
        )
    row_counts[INCOME_TYPE_TABLE] = _income_type_dimension(connection, output_dir, config)
    row_counts[EXT_SOURCE_TABLE] = _ext_source_band_dimension(connection, output_dir)
    row_counts[THRESHOLD_TABLE] = _threshold_dimension(connection, output_dir)
    return row_counts
