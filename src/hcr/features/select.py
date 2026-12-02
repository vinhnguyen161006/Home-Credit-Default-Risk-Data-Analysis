"""Filter the generated matrix down by criteria fixed before any result is seen.

Filling out four feature families across six tables produces thousands of
columns. Three rules bound that: declared aggregations only, the apartment column
group reduced at silver, and this post-generation filter.

The criteria are fixed in configs/features.yml and never tuned against AUC.
Adjusting a threshold after seeing the score turns a filter into a hyperparameter
fitted to the evaluation set, and the resulting matrix would look better than it
is on data nobody has measured.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, cast

import polars as pl

from hcr.config import FEATURE_VERSION, load_feature_spec, random_seed
from hcr.features.build import CONFIGURATIONS
from hcr.paths import (
    ensure_parent,
    features_path,
    manifest_path,
    selected_features_path,
    selected_manifest_path,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

logger = logging.getLogger(__name__)

MAX_NULL_FRACTION: Final = 0.95
MAX_ABSOLUTE_CORRELATION: Final = 0.98
CORRELATION_SAMPLE_ROWS: Final = 50000
FEATURE_METADATA_COLUMNS: Final = frozenset({"SK_ID_CURR", "TARGET"})
MISSING_FLAG_PREFIX: Final = "FLAG_MISSING_"
APPLICATION_TABLE: Final = "application_train"
SOURCE_TABLE_BY_PREFIX: Final = {
    "APP": APPLICATION_TABLE,
    "BURO": "bureau",
    "BB": "bureau_balance",
    "PREV": "previous_application",
    "POS": "pos_cash_balance",
    "INST": "installments_payments",
    "CC": "credit_card_balance",
}
HISTORY_FLAG_SOURCE_TABLES: Final = {
    "FLAG_NO_BUREAU_HISTORY": "bureau",
    "FLAG_NO_PREVIOUS_APPLICATION": "previous_application",
    "FLAG_NO_POS_CASH_HISTORY": "pos_cash_balance",
    "FLAG_NO_INSTALMENT_HISTORY": "installments_payments",
    "FLAG_NO_CREDIT_CARD_HISTORY": "credit_card_balance",
}


class FeatureSelectionError(Exception):
    """Raised when the source manifest cannot describe the feature matrix."""


@dataclass(frozen=True)
class SelectionReport:
    """Which columns were dropped and why.

    Attributes:
        dropped_all_null: Columns that were entirely null.
        dropped_constant: Columns holding a single distinct value.
        dropped_high_null: Columns above the null fraction ceiling.
        dropped_correlated: Pairs collapsed, as (kept, dropped).
        kept_count: Columns surviving.
    """

    dropped_all_null: tuple[str, ...]
    dropped_constant: tuple[str, ...]
    dropped_high_null: tuple[str, ...]
    dropped_correlated: tuple[tuple[str, str], ...]
    kept_count: int


def find_all_null_columns(frame: pl.DataFrame) -> tuple[str, ...]:
    """Return columns holding no value at all.

    An entirely null column means a declared aggregation never matched a row,
    usually a misspelled source column. It carries no information and its presence
    is a configuration defect worth logging rather than silently tolerating.

    """
    _require_nonempty_frame(frame)
    offenders = tuple(
        column
        for column in frame.columns
        if column not in FEATURE_METADATA_COLUMNS
        and frame.get_column(column).null_count() == frame.height
    )
    for column in offenders:
        logger.warning(
            "Dropped all-null feature column %s from source table %s",
            column,
            _source_table(column),
        )
    return offenders


def find_constant_columns(frame: pl.DataFrame) -> tuple[str, ...]:
    """Return columns holding a single distinct non-null value."""
    _require_nonempty_frame(frame)
    offenders: list[str] = []
    for column in frame.columns:
        if column in FEATURE_METADATA_COLUMNS:
            continue

        values = frame.get_column(column)
        non_null_values = values.drop_nulls()
        if non_null_values.is_empty() or non_null_values.n_unique() != 1:
            continue
        if values.null_count() == 0:
            offenders.append(column)
            continue

        missing_flag = f"{MISSING_FLAG_PREFIX}{column}"
        if missing_flag not in frame.columns:
            continue
        expected_flag = values.is_null().cast(pl.Int8)
        observed_flag = frame.get_column(missing_flag).cast(pl.Int8)
        if expected_flag.equals(observed_flag):
            offenders.append(column)

    return tuple(offenders)


def find_high_null_columns(frame: pl.DataFrame, max_fraction: float) -> tuple[str, ...]:
    """Return columns whose null fraction exceeds the ceiling.

    Args:
        frame: Feature matrix.
        max_fraction: Ceiling, 0.95.

    """
    _require_nonempty_frame(frame)
    if not math.isfinite(max_fraction) or not 0 <= max_fraction <= 1:
        raise ValueError("max_fraction must be between 0 and 1")
    return tuple(
        column
        for column in frame.columns
        if column not in FEATURE_METADATA_COLUMNS
        and frame.get_column(column).null_count() / frame.height > max_fraction
    )


def find_correlated_pairs(
    frame: pl.DataFrame,
    max_absolute: float,
    sample_rows: int,
    seed: int,
) -> tuple[tuple[str, str], ...]:
    """Return column pairs above the absolute correlation ceiling.

    Args:
        frame: Feature matrix.
        max_absolute: Ceiling, 0.98.
        sample_rows: Rows to sample for the correlation matrix.
        seed: Fixed seed making the sample repeatable across runs.

    Returns:
        Pairs as (kept, dropped).

        ValueError: If the threshold, sample size, or seed is invalid.
    """
    _require_nonempty_frame(frame)
    if not math.isfinite(max_absolute) or not 0 < max_absolute < 1:
        raise ValueError("max_absolute must be greater than 0 and less than 1")
    if sample_rows < 1:
        raise ValueError("sample_rows must be greater than 0")
    if seed < 0:
        raise ValueError("seed must be non-negative")

    numeric_columns = tuple(
        column
        for column, dtype in frame.schema.items()
        if column not in FEATURE_METADATA_COLUMNS and (dtype.is_numeric() or dtype == pl.Boolean)
    )
    if len(numeric_columns) < 2:
        return ()

    sample = frame.select([pl.col(column).cast(pl.Float64) for column in numeric_columns]).sample(
        n=min(sample_rows, frame.height),
        with_replacement=False,
        seed=seed,
    )
    correlation_matrix = sample.to_pandas().corr(min_periods=2)
    priority = {
        column: (
            frame.get_column(column).null_count(),
            len(column),
            column,
        )
        for column in numeric_columns
    }
    candidates = sorted(numeric_columns, key=priority.__getitem__)
    retained: list[str] = []
    dropped_pairs: list[tuple[str, str]] = []

    for candidate in candidates:
        correlated_retained = [
            retained_column
            for retained_column in retained
            if _exceeds_correlation(
                cast(float, correlation_matrix.loc[retained_column, candidate]),
                max_absolute,
            )
        ]
        if not correlated_retained:
            retained.append(candidate)
            continue

        kept_column = min(correlated_retained, key=priority.__getitem__)
        dropped_pairs.append((kept_column, candidate))

    return tuple(dropped_pairs)


def apply_selection(
    frame: pl.DataFrame,
    *,
    seed: int,
    max_null_fraction: float = MAX_NULL_FRACTION,
    drop_constant_columns: bool = True,
    max_absolute_correlation: float = MAX_ABSOLUTE_CORRELATION,
    correlation_sample_rows: int = CORRELATION_SAMPLE_ROWS,
) -> tuple[pl.DataFrame, SelectionReport]:
    """Apply all four criteria and return the filtered matrix.

    Returns:
        The filtered frame and the report of what was removed.

    """
    _require_nonempty_frame(frame)
    if not isinstance(drop_constant_columns, bool):
        raise TypeError("drop_constant_columns must be a boolean")

    current = frame
    dropped_all_null = find_all_null_columns(current)
    current = _drop_columns(current, dropped_all_null)

    dropped_constant = find_constant_columns(current) if drop_constant_columns else ()
    current = _drop_columns(current, dropped_constant)

    dropped_high_null = find_high_null_columns(current, max_null_fraction)
    current = _drop_columns(current, dropped_high_null)

    correlated_pairs = find_correlated_pairs(
        current,
        max_absolute=max_absolute_correlation,
        sample_rows=correlation_sample_rows,
        seed=seed,
    )
    dropped_correlated = tuple(dict.fromkeys(dropped for _, dropped in correlated_pairs))
    selected = _drop_columns(current, dropped_correlated)
    report = SelectionReport(
        dropped_all_null=dropped_all_null,
        dropped_constant=dropped_constant,
        dropped_high_null=dropped_high_null,
        dropped_correlated=correlated_pairs,
        kept_count=len(selected.columns),
    )
    return selected, report


def run(configuration: str = "full") -> SelectionReport:
    """Filter one feature matrix and write the result.

    Raises:
        FileNotFoundError: If the generated matrix or source manifest is missing.
        FeatureSelectionError: If the source manifest does not describe the matrix.
    """
    if configuration not in CONFIGURATIONS:
        raise ValueError(f"Unknown feature configuration: {configuration}")

    source_matrix_path = features_path(FEATURE_VERSION, configuration)
    source_manifest_path = manifest_path(FEATURE_VERSION, configuration)
    destination_matrix_path = selected_features_path(FEATURE_VERSION, configuration)
    destination_manifest_path = selected_manifest_path(FEATURE_VERSION, configuration)
    feature_spec = load_feature_spec()
    selection_settings = feature_spec.selection
    source_frame = pl.read_parquet(source_matrix_path)
    source_column_count = len(source_frame.columns)
    selected, report = apply_selection(
        source_frame,
        seed=random_seed(),
        max_null_fraction=_numeric_setting(selection_settings, "max_null_fraction"),
        drop_constant_columns=_boolean_setting(selection_settings, "drop_constant_columns"),
        max_absolute_correlation=_numeric_setting(selection_settings, "max_absolute_correlation"),
        correlation_sample_rows=_integer_setting(selection_settings, "correlation_sample_rows"),
    )
    del source_frame

    ensure_parent(destination_matrix_path)
    selected.write_parquet(destination_matrix_path)
    _write_selected_manifest(
        source_manifest_path,
        destination_manifest_path,
        source_matrix_path.name,
        destination_matrix_path.name,
        selected,
        report,
        selection_settings,
    )
    _log_selection_report(report, selection_settings)
    logger.info(
        "Selected %s columns from %s; wrote %s columns to %s",
        source_column_count,
        source_matrix_path,
        report.kept_count,
        destination_matrix_path,
    )
    return report


def main() -> None:
    """Entry point for `python -m hcr.features.select`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        for configuration in CONFIGURATIONS:
            run(configuration)
    except (FeatureSelectionError, FileNotFoundError, ValueError) as error:
        logger.exception("Feature selection failed")
        raise SystemExit(1) from error


def _require_nonempty_frame(frame: pl.DataFrame) -> None:
    if frame.height == 0:
        raise ValueError("Feature selection requires at least one row")


def _drop_columns(frame: pl.DataFrame, columns: tuple[str, ...]) -> pl.DataFrame:
    removable = tuple(column for column in columns if column in frame.columns)
    if not removable:
        return frame
    return frame.drop(removable)


def _exceeds_correlation(value: float, max_absolute: float) -> bool:
    return math.isfinite(value) and abs(value) > max_absolute


def _source_table(column: str) -> str:
    if column in HISTORY_FLAG_SOURCE_TABLES:
        return HISTORY_FLAG_SOURCE_TABLES[column]
    if column.startswith(MISSING_FLAG_PREFIX):
        column = column[len(MISSING_FLAG_PREFIX) :]
    prefix = column.split("_", maxsplit=1)[0]
    return SOURCE_TABLE_BY_PREFIX.get(prefix, APPLICATION_TABLE)


def _numeric_setting(settings: Mapping[str, object], name: str) -> float:
    value = settings.get(name)
    if isinstance(value, bool):
        raise TypeError(f"Feature selection setting {name} must be numeric")
    if isinstance(value, int):
        return float(value)
    if isinstance(value, float):
        return value
    raise TypeError(f"Feature selection setting {name} must be numeric")


def _integer_setting(settings: Mapping[str, object], name: str) -> int:
    value = settings.get(name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"Feature selection setting {name} must be an integer")
    return value


def _boolean_setting(settings: Mapping[str, object], name: str) -> bool:
    value = settings.get(name)
    if not isinstance(value, bool):
        raise TypeError(f"Feature selection setting {name} must be a boolean")
    return value


def _write_selected_manifest(
    source: Path,
    destination: Path,
    source_matrix_name: str,
    selected_matrix_name: str,
    selected: pl.DataFrame,
    report: SelectionReport,
    selection_settings: Mapping[str, object],
) -> None:
    try:
        manifest = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise FeatureSelectionError(f"Invalid source manifest: {source}") from error

    if not isinstance(manifest, dict):
        raise FeatureSelectionError(f"Source manifest has no column provenance list: {source}")

    provenance = _normalize_column_provenance(manifest, source)

    source_names = {column["name"] for column in provenance}
    if source_names != set(selected.columns).union(
        report.dropped_all_null,
        report.dropped_constant,
        report.dropped_high_null,
        (dropped for _, dropped in report.dropped_correlated),
    ):
        raise FeatureSelectionError(
            "Source manifest columns do not match the selected matrix and drop report"
        )

    retained_columns = set(selected.columns)
    manifest["columns"] = [column for column in provenance if column["name"] in retained_columns]
    manifest["column_count"] = len(manifest["columns"])
    manifest["selection"] = {
        "source_matrix": source_matrix_name,
        "selected_matrix": selected_matrix_name,
        "criteria": dict(selection_settings),
        **{
            name: list(value) if isinstance(value, tuple) else value
            for name, value in vars(report).items()
        },
    }
    ensure_parent(destination).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _normalize_column_provenance(
    manifest: dict[str, object],
    source: Path,
) -> list[dict[str, object]]:
    columns = manifest.get("columns")
    if not isinstance(columns, list):
        raise FeatureSelectionError(f"Source manifest has no column provenance list: {source}")

    if all(isinstance(column, dict) and isinstance(column.get("name"), str) for column in columns):
        return cast(list[dict[str, object]], columns)

    column_names: list[str] = []
    for column in columns:
        if not isinstance(column, str):
            raise FeatureSelectionError(
                f"Source manifest contains invalid column provenance: {source}"
            )
        column_names.append(column)

    legacy_provenance = manifest.get("provenance")
    if not isinstance(legacy_provenance, list) or not all(
        isinstance(column, dict) and isinstance(column.get("column"), str)
        for column in legacy_provenance
    ):
        raise FeatureSelectionError(f"Source manifest contains invalid column provenance: {source}")

    provenance_by_name: dict[str, dict[str, object]] = {}
    for column in legacy_provenance:
        name = column["column"]
        normalized = dict(column)
        normalized["name"] = normalized.pop("column")
        if "source_table" in normalized:
            normalized["source"] = normalized.pop("source_table")
        provenance_by_name[name] = normalized

    if len(provenance_by_name) != len(legacy_provenance) or set(provenance_by_name) != set(
        column_names
    ):
        raise FeatureSelectionError(
            f"Source manifest provenance does not match its columns: {source}"
        )

    normalized_provenance = [provenance_by_name[name] for name in column_names]
    manifest["columns"] = normalized_provenance
    manifest.pop("provenance", None)
    return normalized_provenance


def _log_selection_report(
    report: SelectionReport,
    settings: Mapping[str, object],
) -> None:
    for column in report.dropped_constant:
        logger.warning("Dropped %s: constant value", column)
    for column in report.dropped_high_null:
        logger.warning(
            "Dropped %s: null fraction exceeds %s",
            column,
            settings["max_null_fraction"],
        )
    for kept, dropped in report.dropped_correlated:
        logger.warning(
            "Dropped %s: correlated with %s above absolute threshold %s",
            dropped,
            kept,
            settings["max_absolute_correlation"],
        )


if __name__ == "__main__":
    main()
