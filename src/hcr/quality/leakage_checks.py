"""The two mandatory leakage checks: univariate AUC and feature ablation.

The source data is anchored at application time. Every DAYS_* and MONTHS_BALANCE
offset is negative, so the rows contain only past information. Leakage therefore
does not arrive through the data; it arrives through processing, and these two
checks are what catch it before a result gets believed.

The univariate AUC gate is the most important defence in the system. A single
column scoring above 0.95 on a credit risk problem is almost certainly leakage or
a label copy, not a discovery. For scale: all three EXT_SOURCE columns together
reach only about 0.70, and the final model is expected between 0.78 and 0.79.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

import polars as pl
from sklearn.metrics import roc_auc_score

from hcr.features.build import CONFIGURATIONS, FEATURE_VERSION
from hcr.paths import (
    REPORTS_DIR_NAME,
    ensure_parent,
    holdout_ids_path,
    project_root,
    selected_features_path,
    silver_path,
)
from hcr.split.make_holdout import (
    EXPECTED_HOLDOUT_ROWS,
    EXPECTED_TOTAL_APPLICATIONS,
    load_holdout_ids,
)

logger = logging.getLogger(__name__)

UNIVARIATE_AUC_CEILING: Final = 0.95
UNIVARIATE_AUC_WARNING: Final = 0.80
EXT_SOURCE_COMBINED_REFERENCE: Final = 0.70
ABLATION_TOP_FEATURES: Final = 5
MIN_UNIVARIATE_ROWS: Final = 200
TOP_UNIVARIATE_SCORES: Final = 20
IDENTIFIER_COLUMN: Final = "SK_ID_CURR"
LABEL_COLUMN: Final = "TARGET"
FEATURE_METADATA_COLUMNS: Final = frozenset({IDENTIFIER_COLUMN, LABEL_COLUMN})
APPLICATION_TABLE: Final = "application_train"
REPORT_FILENAME_TEMPLATE: Final = "univariate_auc_{configuration}.csv"


@dataclass(frozen=True)
class UnivariateScore:
    """One column scored against the label on its own.

    Attributes:
        column: Column name.
        auc: Univariate ROC AUC, oriented so values above 0.5 are informative.
        null_fraction: Share of rows where the column is null.
        suspicious: Whether the AUC exceeds the ceiling.
        scored: Whether a numeric AUC was calculated from enough valid rows.
        skip_reason: Why the column was not scored, if applicable.
    """

    column: str
    auc: float
    null_fraction: float
    suspicious: bool
    scored: bool = True
    skip_reason: str | None = None


class LeakageSuspicionError(Exception):
    """Raised when a column scores above the univariate ceiling.

    The message names every suspicious column and its AUC. The full score table
    remains available so the caller can persist the evidence before stopping.
    """

    def __init__(self, scores: tuple[UnivariateScore, ...]) -> None:
        """Store complete scores so a failed gate can still write its report."""
        self.scores = scores
        offenders = tuple(score for score in scores if score.suspicious)
        details = ", ".join(f"{score.column}={score.auc:.6f}" for score in offenders)
        super().__init__(f"Univariate AUC exceeded {UNIVARIATE_AUC_CEILING}: {details}")


@dataclass(frozen=True)
class AblationResult:
    """Model performance with one feature removed.

    Attributes:
        removed_feature: Feature dropped for this run.
        auc_without: Cross-validated AUC without it.
        auc_delta: Drop from the full-feature AUC, positive meaning it helped.
    """

    removed_feature: str
    auc_without: float
    auc_delta: float


def score_column_univariate(values: pl.Series, labels: pl.Series) -> float:
    """Score one column against the label with roc_auc_score.

    Args:
        values: Feature column, may contain nulls.
        labels: TARGET aligned positionally.

    Returns:
        ROC AUC, reflected above 0.5 so a perfectly inverted column scores the same
        as a perfectly aligned one.

    Raises:
        ValueError: If the feature is not numeric/boolean, the label is invalid, or
            the feature contains infinity.
    """
    auc, _, _ = _score_column_univariate(values, labels, labels_validated=False)
    return auc


def run_univariate_gate(
    frame: pl.DataFrame,
    labels: pl.Series,
) -> tuple[UnivariateScore, ...]:
    """Score every column and flag those above the ceiling.

    Returns:
        One score per column, sorted by AUC descending.

    Raises:
        ValueError: If labels are misaligned/invalid or the matrix has no features.
        LeakageSuspicionError: If any scored feature exceeds the AUC ceiling.
    """
    if len(frame) != len(labels):
        raise ValueError(f"{len(frame)} feature rows but {len(labels)} labels")
    if labels.null_count():
        raise ValueError(f"{LABEL_COLUMN} contains null labels")
    _validate_labels(labels)

    feature_columns = [column for column in frame.columns if column not in FEATURE_METADATA_COLUMNS]
    if not feature_columns:
        raise ValueError("Feature matrix has no columns to score")

    scores: list[UnivariateScore] = []
    for column in feature_columns:
        values = frame.get_column(column)
        if not _is_numeric_feature(values):
            scores.append(
                UnivariateScore(
                    column=column,
                    auc=0.5,
                    null_fraction=_null_fraction(values),
                    suspicious=False,
                    scored=False,
                    skip_reason=f"Unsupported univariate AUC dtype: {values.dtype}",
                )
            )
            continue

        auc, null_fraction, skip_reason = _score_column_univariate(
            values, labels, labels_validated=True
        )
        scores.append(
            UnivariateScore(
                column=column,
                auc=auc,
                null_fraction=null_fraction,
                suspicious=auc > UNIVARIATE_AUC_CEILING,
                scored=skip_reason is None,
                skip_reason=skip_reason,
            )
        )

    ordered_scores = tuple(sorted(scores, key=lambda score: (-score.auc, score.column)))
    skipped_columns = tuple(score.column for score in ordered_scores if not score.scored)
    if skipped_columns:
        logger.warning(
            "Univariate AUC was not calculated for %s categorical or undersampled columns: %s",
            len(skipped_columns),
            ", ".join(skipped_columns),
        )

    scored_features = tuple(score for score in ordered_scores if score.scored)
    for score in scored_features[:TOP_UNIVARIATE_SCORES]:
        logger.info("Univariate AUC %s=%.6f", score.column, score.auc)
    for score in ordered_scores:
        if score.scored and UNIVARIATE_AUC_WARNING < score.auc <= UNIVARIATE_AUC_CEILING:
            logger.warning(
                "Univariate AUC for %s is high but below the stop threshold: %.6f",
                score.column,
                score.auc,
            )

    if any(score.suspicious for score in ordered_scores):
        raise LeakageSuspicionError(ordered_scores)
    return ordered_scores


def run_ablation(
    frame: pl.DataFrame,
    labels: pl.Series,
    top_n: int,
) -> tuple[AblationResult, ...]:
    """Retrain without each of the top features in turn and record the AUC.

    Catches the case where one feature carries most of the performance, which is
    usually a leak or a label proxy rather than a strong predictor. Results go into
    the result document as a table.

    Args:
        frame: Training feature matrix.
        labels: TARGET.
        top_n: How many top-importance features to ablate, 5.

    Returns:
        One result per ablated feature.

    TODO:
        - Rank features by the full model importance first, then ablate the top
          top_n one at a time. Use gain, not split count: split count favours
          high-cardinality columns regardless of contribution.
        - Retrain with the same folds and seed each time, so the AUC difference
          reflects the removed feature and not a different partition.
        - Flag any single feature whose removal costs more than about 0.02 AUC as
          worth investigating, and say so in the returned detail rather than only
          in a log line.
        - This is the expensive check, five extra fits. Run it once per accepted
          model, not on every experiment, and cache against the matrix hash.
    """
    raise NotImplementedError


def run(configuration: str = "full") -> tuple[UnivariateScore, ...]:
    """Run the univariate gate over one feature matrix.

    Raises:
        FileNotFoundError: If the feature matrix, silver applications, or holdout
            identifier list is missing.
        LeakageSuspicionError: If any scored feature exceeds the AUC ceiling.
    """
    if configuration not in CONFIGURATIONS:
        raise ValueError(f"Unknown feature configuration: {configuration}")

    feature_path = selected_features_path(FEATURE_VERSION, configuration)
    feature_matrix = pl.read_parquet(feature_path)
    if IDENTIFIER_COLUMN not in feature_matrix.columns:
        raise ValueError(f"Feature matrix is missing {IDENTIFIER_COLUMN}")

    holdout_ids = load_holdout_ids(holdout_ids_path())
    holdout_frame = pl.DataFrame({IDENTIFIER_COLUMN: holdout_ids})
    training_applications = (
        pl.scan_parquet(silver_path(APPLICATION_TABLE))
        .join(holdout_frame.lazy(), on=IDENTIFIER_COLUMN, how="anti")
        .select(IDENTIFIER_COLUMN, LABEL_COLUMN)
        .collect()
        .sort(IDENTIFIER_COLUMN)
    )
    expected_training_rows = EXPECTED_TOTAL_APPLICATIONS - EXPECTED_HOLDOUT_ROWS
    if training_applications.height != expected_training_rows:
        raise ValueError(
            f"Training applications have {training_applications.height} rows; "
            f"expected {expected_training_rows}"
        )

    training_features = (
        feature_matrix.join(
            training_applications.select(IDENTIFIER_COLUMN),
            on=IDENTIFIER_COLUMN,
            how="inner",
            validate="1:1",
        )
        .sort(IDENTIFIER_COLUMN)
        .drop(IDENTIFIER_COLUMN)
    )
    if training_features.height != expected_training_rows:
        raise ValueError(
            f"Training features have {training_features.height} rows; "
            f"expected {expected_training_rows}"
        )

    labels = training_applications.get_column(LABEL_COLUMN)
    report_path = (
        project_root()
        / REPORTS_DIR_NAME
        / REPORT_FILENAME_TEMPLATE.format(configuration=configuration)
    )
    try:
        scores = run_univariate_gate(training_features, labels)
    except LeakageSuspicionError as error:
        _write_score_report(error.scores, report_path)
        raise

    _write_score_report(scores, report_path)
    return scores


def main() -> None:
    """Entry point for `python -m hcr.quality.leakage_checks`.

    Raises:
        SystemExit: With status 1 when the univariate AUC gate finds suspicious
            features in either feature configuration.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    failed_configurations: list[str] = []

    for configuration in CONFIGURATIONS:
        try:
            run(configuration)
        except LeakageSuspicionError:
            logger.exception("Univariate leakage gate failed for %s", configuration)
            failed_configurations.append(configuration)

    if failed_configurations:
        sys.exit(1)


def _score_column_univariate(
    values: pl.Series,
    labels: pl.Series,
    labels_validated: bool,
) -> tuple[float, float, str | None]:
    if len(values) != len(labels):
        raise ValueError(f"{len(values)} feature values but {len(labels)} labels")
    if not _is_numeric_feature(values):
        raise ValueError(f"Univariate AUC requires numeric or boolean values, got {values.dtype}")
    if not labels_validated:
        if labels.null_count():
            raise ValueError(f"{LABEL_COLUMN} contains null labels")
        _validate_labels(labels)
    if values.is_empty():
        raise ValueError("Cannot score an empty feature series")

    valid_mask = values.is_not_null()
    if values.dtype.is_float():
        valid_mask = valid_mask & ~values.is_nan()
    valid_values = values.filter(valid_mask)
    valid_labels = labels.filter(valid_mask)
    null_fraction = 1 - (valid_values.len() / values.len())
    if valid_values.is_empty():
        return 0.5, null_fraction, "No non-null feature values"
    if valid_values.dtype.is_float() and valid_values.is_infinite().any():
        raise ValueError("Feature values contain infinity")
    if valid_values.len() < MIN_UNIVARIATE_ROWS:
        return 0.5, null_fraction, f"Fewer than {MIN_UNIVARIATE_ROWS} valid rows"
    if valid_labels.n_unique() < 2:
        return 0.5, null_fraction, "Only one label class remains after dropping missing values"

    raw_auc = float(roc_auc_score(valid_labels.to_numpy(), valid_values.to_numpy()))
    return max(raw_auc, 1 - raw_auc), null_fraction, None


def _validate_labels(labels: pl.Series) -> None:
    unexpected_labels = set(labels.unique().to_list()) - {0, 1}
    if unexpected_labels:
        raise ValueError(f"{LABEL_COLUMN} contains values outside {{0, 1}}: {unexpected_labels}")


def _is_numeric_feature(values: pl.Series) -> bool:
    return values.dtype == pl.Boolean or values.dtype.is_numeric()


def _null_fraction(values: pl.Series) -> float:
    if values.is_empty():
        return 1.0
    missing_mask = values.is_null()
    if values.dtype.is_float():
        missing_mask = missing_mask | values.is_nan()
    return float(missing_mask.sum()) / values.len()


def _write_score_report(scores: tuple[UnivariateScore, ...], destination: Path) -> None:
    report = pl.DataFrame(
        [asdict(score) for score in scores],
        schema={
            "column": pl.String,
            "auc": pl.Float64,
            "null_fraction": pl.Float64,
            "suspicious": pl.Boolean,
            "scored": pl.Boolean,
            "skip_reason": pl.String,
        },
    )
    ensure_parent(destination)
    report.write_csv(destination)


if __name__ == "__main__":
    main()
