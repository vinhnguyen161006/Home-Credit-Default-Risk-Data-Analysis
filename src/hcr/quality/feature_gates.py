"""Step 6: structural gates over selected feature matrices, before training.

The selector removes all-null, constant, high-null and correlated columns, and
records those decisions in the selected manifest. These gates independently
verify that output, along with customer grain and the absence of infinities.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Final

import polars as pl

from hcr.config import load_feature_spec, random_seed
from hcr.features.build import CONFIGURATIONS, FEATURE_VERSION
from hcr.features.select import CORRELATION_SAMPLE_ROWS
from hcr.paths import selected_features_path

logger = logging.getLogger(__name__)

EXPECTED_CUSTOMER_ROWS: Final = 307511
MAX_ABSOLUTE_CORRELATION: Final = 0.98
FEATURE_METADATA_COLUMNS: Final = frozenset({"SK_ID_CURR", "TARGET"})
MISSING_FLAG_PREFIX: Final = "FLAG_MISSING_"
MAX_DUPLICATE_ID_SAMPLES: Final = 5


class FeatureGateError(Exception):
    """Raised when the selected feature matrix fails one or more structural gates.

    Retains every failed result so the caller can see the full set of findings.
    """

    def __init__(self, results: tuple[GateResult, ...]) -> None:
        """Store the failed results and format their gate names and findings."""
        self.results = results
        details = "; ".join(f"{result.gate}: {result.detail}" for result in results)
        super().__init__(f"Structural feature gates failed: {details}")


@dataclass(frozen=True)
class GateResult:
    """Outcome of one gate.

    Attributes:
        gate: Gate name.
        passed: Whether the condition held.
        action: Either "stop" or "drop_column", matching the gate table.
        offenders: Columns that failed, empty when passed.
        detail: Observed value or message.
    """

    gate: str
    passed: bool
    action: str
    offenders: tuple[str, ...]
    detail: str


def gate_row_count(
    frame: pl.DataFrame,
    expected_rows: int = EXPECTED_CUSTOMER_ROWS,
) -> GateResult:
    """Check that the matrix has one row per application and unique customer ids.

    A different count means a join fanned out or dropped customers, and every
    per-customer metric computed afterwards would be wrong.
    """
    if "SK_ID_CURR" not in frame.columns:
        return GateResult(
            gate="row_count",
            passed=False,
            action="stop",
            offenders=("SK_ID_CURR",),
            detail="Feature matrix is missing its customer identifier",
        )

    identifiers = frame.get_column("SK_ID_CURR")
    duplicate_ids = (
        identifiers.filter(identifiers.is_duplicated())
        .unique()
        .head(MAX_DUPLICATE_ID_SAMPLES)
        .to_list()
    )
    null_ids = identifiers.null_count()
    row_count = frame.height
    passed = row_count == expected_rows and not duplicate_ids and null_ids == 0

    return GateResult(
        gate="row_count",
        passed=passed,
        action="stop",
        offenders=tuple(str(identifier) for identifier in duplicate_ids),
        detail=(
            f"rows={row_count}, expected={expected_rows}, "
            f"duplicate_ids={duplicate_ids}, null_ids={null_ids}"
        ),
    )


def gate_no_all_null_columns(frame: pl.DataFrame) -> GateResult:
    """Report feature columns that contain no non-null values.

    Action is drop, not stop. An all-null column usually means a declared
    aggregation never matched, which is a features.yml defect worth fixing but not
    worth discarding a completed aggregation run over.
    """
    feature_columns = [column for column in frame.columns if column not in FEATURE_METADATA_COLUMNS]
    offenders = tuple(
        column
        for column in feature_columns
        if frame.get_column(column).null_count() == frame.height
    )

    for column in offenders:
        source = column.split("_", maxsplit=1)[0]
        logger.warning("All-null feature column %s from source %s", column, source)

    return GateResult(
        gate="all_null_columns",
        passed=not offenders,
        action="drop_column",
        offenders=offenders,
        detail=f"Found {len(offenders)} all-null feature columns",
    )


def gate_no_constant_columns(frame: pl.DataFrame) -> GateResult:
    """Report constant features unless a missingness flag preserves their null pattern."""
    feature_columns = [column for column in frame.columns if column not in FEATURE_METADATA_COLUMNS]
    offenders: list[str] = []

    for column in feature_columns:
        values = frame.get_column(column).drop_nulls()
        if values.is_empty() or values.n_unique() != 1:
            continue

        if values.len() == frame.height:
            offenders.append(column)
            continue

        missing_flag = f"{MISSING_FLAG_PREFIX}{column}"
        if missing_flag not in frame.columns:
            continue

        expected_flag = frame.get_column(column).is_null().cast(pl.Int8)
        observed_flag = frame.get_column(missing_flag).cast(pl.Int8)
        if expected_flag.to_list() == observed_flag.to_list():
            offenders.append(column)

    for column in offenders:
        logger.warning("Constant feature column %s", column)

    return GateResult(
        gate="constant_columns",
        passed=not offenders,
        action="drop_column",
        offenders=tuple(offenders),
        detail=f"Found {len(offenders)} constant feature columns",
    )


def gate_no_infinite_values(frame: pl.DataFrame) -> GateResult:
    """Report floating-point feature columns containing positive or negative infinity.

    Action is stop. An infinity reaching LightGBM produces a split threshold that
    cannot be interpreted, and reaching the BI layer produces a measure that
    renders as blank with no indication why.

    Infinities enter through an unguarded division, so a failure here points back
    at a ratio in the feature SQL rather than at the data.
    """
    infinite_counts: dict[str, int] = {}

    for column, dtype in frame.schema.items():
        if column in FEATURE_METADATA_COLUMNS or not dtype.is_float():
            continue

        count = int(frame.select(pl.col(column).is_infinite().sum()).item())
        if count:
            infinite_counts[column] = count

    offenders = tuple(sorted(infinite_counts))
    if offenders:
        detail = ", ".join(f"{column}={infinite_counts[column]}" for column in offenders)
    else:
        detail = "No infinite values found"

    return GateResult(
        gate="infinite_values",
        passed=not offenders,
        action="stop",
        offenders=offenders,
        detail=detail,
    )


def gate_correlation_ceiling(
    frame: pl.DataFrame,
    max_absolute: float = MAX_ABSOLUTE_CORRELATION,
    sample_rows: int = CORRELATION_SAMPLE_ROWS,
    seed: int | None = None,
) -> GateResult:
    """Report numeric feature pairs whose absolute correlation exceeds the ceiling.

    A pair at absolute 1.0 is a duplicated or copied column, which is one of the
    five leakage sources. The selection step removes pairs above the same ceiling;
    this gate checks the resulting matrix and reports any pair it finds.

    Args:
        frame: Selected feature matrix.
        max_absolute: Absolute correlation ceiling.
        sample_rows: Maximum row count used to calculate correlations.
        seed: Fixed seed for reproducible row sampling.

    Raises:
        ValueError: If the threshold, sample size or seed is invalid.
    """
    if not 0 < max_absolute < 1:
        raise ValueError("max_absolute must be greater than 0 and less than 1")
    if sample_rows < 1:
        raise ValueError("sample_rows must be greater than 0")
    if seed is not None and seed < 0:
        raise ValueError("seed must be non-negative")

    numeric_columns = [
        column
        for column, dtype in frame.schema.items()
        if column not in FEATURE_METADATA_COLUMNS and (dtype.is_numeric() or dtype == pl.Boolean)
    ]
    if len(numeric_columns) < 2 or frame.is_empty():
        return GateResult(
            gate="correlation_ceiling",
            passed=True,
            action="stop",
            offenders=(),
            detail="Fewer than two numeric feature columns to compare",
        )

    sampled = frame.select([pl.col(column).cast(pl.Float64) for column in numeric_columns]).sample(
        n=min(sample_rows, frame.height),
        with_replacement=False,
        seed=random_seed() if seed is None else seed,
    )
    correlations = sampled.to_pandas().corr(min_periods=2).to_numpy()
    correlated_pairs: list[str] = []

    for left_index, left_column in enumerate(numeric_columns):
        for right_index in range(left_index + 1, len(numeric_columns)):
            coefficient = float(correlations[left_index, right_index])
            if not math.isfinite(coefficient) or abs(coefficient) <= max_absolute:
                continue

            right_column = numeric_columns[right_index]
            correlated_pairs.append(f"{left_column} vs {right_column} (r={coefficient:.6f})")

    for pair in correlated_pairs:
        logger.warning("Correlation gate found a redundant feature pair: %s", pair)

    return GateResult(
        gate="correlation_ceiling",
        passed=not correlated_pairs,
        action="stop",
        offenders=tuple(correlated_pairs),
        detail=f"Found {len(correlated_pairs)} pairs above |r|={max_absolute}",
    )


def run(configuration: str = "full") -> tuple[GateResult, ...]:
    """Run every structural gate over one feature matrix.

    The selector runs first and owns all column removal. This function validates
    its output; a residual drop-level finding indicates the selected artifact
    violates the selection contract and stops before training.

    Returns:
        One result per gate.

    Raises:
        FileNotFoundError: If the selected feature matrix is missing.
        FeatureGateError: If any structural gate fails.
    """
    if configuration not in CONFIGURATIONS:
        raise ValueError(f"Unknown feature configuration: {configuration}")

    feature_path = selected_features_path(FEATURE_VERSION, configuration)
    frame = pl.read_parquet(feature_path)
    selection_settings = load_feature_spec().selection
    max_absolute = selection_settings["max_absolute_correlation"]
    sample_rows = selection_settings["correlation_sample_rows"]
    if isinstance(max_absolute, bool) or not isinstance(max_absolute, int | float):
        raise TypeError("Feature selection max_absolute_correlation must be numeric")
    if isinstance(sample_rows, bool) or not isinstance(sample_rows, int):
        raise TypeError("Feature selection correlation_sample_rows must be an integer")

    results = (
        gate_row_count(frame, expected_rows=EXPECTED_CUSTOMER_ROWS),
        gate_no_all_null_columns(frame),
        gate_no_constant_columns(frame),
        gate_no_infinite_values(frame),
        gate_correlation_ceiling(
            frame,
            max_absolute=max_absolute,
            sample_rows=sample_rows,
            seed=random_seed(),
        ),
    )

    for result in results:
        logger.info(
            "Structural gate %s: passed=%s action=%s detail=%s",
            result.gate,
            result.passed,
            result.action,
            result.detail,
        )

    failures = tuple(result for result in results if not result.passed)
    if failures:
        raise FeatureGateError(failures)
    return results


def main() -> None:
    """Entry point for `python -m hcr.quality.feature_gates`.

    Raises:
        SystemExit: With status 1 when either configuration fails a gate.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    failed_configurations: list[str] = []

    for configuration in CONFIGURATIONS:
        try:
            run(configuration)
        except FeatureGateError:
            logger.exception("Structural feature gates failed for %s", configuration)
            failed_configurations.append(configuration)
        except (FileNotFoundError, ValueError) as error:
            logger.exception("Cannot run structural feature gates for %s", configuration)
            raise SystemExit(1) from error

    if failed_configurations:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
