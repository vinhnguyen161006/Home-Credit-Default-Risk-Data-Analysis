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
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import polars as pl
from sklearn.metrics import roc_auc_score

from hcr.config import APPLICATION_TABLE, FEATURE_VERSION, ID_COLUMN, LABEL_COLUMN
from hcr.features.build import CONFIGURATIONS
from hcr.modeling.baselines import exclude_holdout
from hcr.paths import (
    ensure_parent,
    holdout_ids_path,
    selected_features_path,
    silver_path,
    univariate_auc_path,
)
from hcr.split.make_holdout import load_holdout_ids

logger = logging.getLogger(__name__)

UNIVARIATE_AUC_CEILING: Final = 0.95
EXT_SOURCE_COMBINED_REFERENCE: Final = 0.70
ABLATION_TOP_FEATURES: Final = 5
UNIVARIATE_AUC_WARNING: Final = 0.80
MIN_SCORED_ROWS: Final = 500
MIN_CLASS_COUNT: Final = 2
NEUTRAL_AUC: Final = 0.5
TOP_SCORES_LOGGED: Final = 20
UNIVARIATE_CHECK_TYPE: Final = "UnivariateAUC"
EXCLUDED_COLUMNS: Final = frozenset({ID_COLUMN, LABEL_COLUMN})


class LeakageSuspicionError(Exception):
    """Raised when a column scores above the univariate ceiling.

    The message names the column and its AUC. Treat it as a finding to
    investigate, not a bug to suppress: the resolution is to understand what the
    column is, and only then to decide whether it stays.
    """


@dataclass(frozen=True)
class UnivariateScore:
    """One column scored against the label on its own.

    Attributes:
        column: Column name.
        auc: Univariate ROC AUC, oriented so values above 0.5 are informative.
        null_fraction: Share of rows where the column is null.
        suspicious: Whether the AUC exceeds the ceiling.
    """

    column: str
    auc: float
    null_fraction: float
    suspicious: bool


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

    Null and NaN rows are dropped rather than imputed: mean imputation pulls the score
    toward 0.5 and would mask a leaking column that is mostly absent. String and
    categorical columns are encoded by the training default rate of each category, which
    gives an upper bound on what the column can rank, so a leaking category cannot slip
    through unexamined.

    Args:
        values: Feature column, may contain nulls.
        labels: TARGET aligned positionally.

    Returns:
        ROC AUC reflected above 0.5, so a perfectly inverted column scores the same as a
        perfectly aligned one. Returns NEUTRAL_AUC when fewer than MIN_SCORED_ROWS rows
        remain or one class vanishes, because a score from a handful of rows is noise.
    """
    if values.dtype.is_float():
        values = values.fill_nan(None)
    pair = pl.DataFrame({"value": values, "label": labels.cast(pl.Int64)}).drop_nulls()
    if pair.height < MIN_SCORED_ROWS or pair["label"].n_unique() < MIN_CLASS_COUNT:
        return NEUTRAL_AUC
    if pair["value"].dtype in (pl.String, pl.Categorical, pl.Enum):
        pair = pair.with_columns(pl.col("label").mean().over("value").alias("value"))
    elif pair["value"].dtype == pl.Boolean:
        pair = pair.with_columns(pl.col("value").cast(pl.Int8))
    auc = float(roc_auc_score(pair["label"].to_numpy(), pair["value"].to_numpy()))
    return max(auc, 1.0 - auc)


def score_all_columns(frame: pl.DataFrame, labels: pl.Series) -> tuple[UnivariateScore, ...]:
    """Score every feature column without raising, sorted by AUC descending.

    Ties break on the column name so two runs write identical files.
    """
    feature_columns = [name for name in frame.columns if name not in EXCLUDED_COLUMNS]
    scores = []
    for name in feature_columns:
        column = frame.get_column(name)
        auc = score_column_univariate(column, labels)
        scores.append(
            UnivariateScore(
                column=name,
                auc=auc,
                null_fraction=column.null_count() / max(len(column), 1),
                suspicious=auc > UNIVARIATE_AUC_CEILING,
            )
        )
    return tuple(sorted(scores, key=lambda score: (-score.auc, score.column)))


def log_score_distribution(scores: tuple[UnivariateScore, ...]) -> None:
    """Log the top scores at INFO and warn on every column in the review band.

    The distribution is the diagnostic: a healthy matrix has its best single column near
    0.60, and seeing that is worth more than a bare pass.
    """
    for score in scores[:TOP_SCORES_LOGGED]:
        logger.info("Univariate AUC %.4f  %s", score.auc, score.column)
    for score in scores:
        if UNIVARIATE_AUC_WARNING <= score.auc <= UNIVARIATE_AUC_CEILING:
            logger.warning("Univariate AUC %.4f is unusually high for %s", score.auc, score.column)


def assert_no_suspicious_scores(scores: tuple[UnivariateScore, ...]) -> None:
    """Raise listing every column above the ceiling, not just the first.

    Raises:
        LeakageSuspicionError: If any score is flagged suspicious.
    """
    offenders = [score for score in scores if score.suspicious]
    if not offenders:
        return
    listing = ", ".join(f"{score.column} ({score.auc:.4f})" for score in offenders)
    raise LeakageSuspicionError(
        f"{len(offenders)} column(s) exceed the univariate AUC ceiling "
        f"{UNIVARIATE_AUC_CEILING}: {listing}"
    )


def run_univariate_gate(
    frame: pl.DataFrame,
    labels: pl.Series,
) -> tuple[UnivariateScore, ...]:
    """Score every column and flag those above the ceiling.

    The caller passes the training rows only. Scoring the holdout here would read it
    before its single permitted use.

    Returns:
        One score per column, sorted by AUC descending.

    Raises:
        LeakageSuspicionError: If any column exceeds UNIVARIATE_AUC_CEILING.
    """
    scores = score_all_columns(frame, labels)
    log_score_distribution(scores)
    assert_no_suspicious_scores(scores)
    return scores


def write_score_table(scores: tuple[UnivariateScore, ...], configuration: str) -> Path:
    """Write the full score table as the Fact_LeakageChecks input and return its path."""
    table = pl.DataFrame(
        {
            "CheckType": [UNIVARIATE_CHECK_TYPE] * len(scores),
            "Configuration": [configuration] * len(scores),
            "Feature": [score.column for score in scores],
            "AUC": [score.auc for score in scores],
            "NullFraction": [score.null_fraction for score in scores],
            "IsSuspicious": [int(score.suspicious) for score in scores],
            "Rank": list(range(1, len(scores) + 1)),
        },
        schema={
            "CheckType": pl.String,
            "Configuration": pl.String,
            "Feature": pl.String,
            "AUC": pl.Float64,
            "NullFraction": pl.Float64,
            "IsSuspicious": pl.Int8,
            "Rank": pl.Int32,
        },
    )
    destination = ensure_parent(univariate_auc_path(configuration))
    table.write_parquet(destination, compression="zstd")
    logger.info("Wrote %s univariate scores to %s", len(scores), destination)
    return destination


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
    """Run the univariate gate over the training rows of one selected feature matrix.

    Scores the matrix that training will read, after column selection, so a leaking
    column cannot reach the model unscored. The score table is written before the gate
    raises, so the result document can cite the distribution even when the verdict is a
    failure. The ablation runs separately, from the modelling step where a trained model
    already exists.

    Raises:
        LeakageSuspicionError: If any column exceeds the ceiling.
    """
    features = pl.read_parquet(selected_features_path(FEATURE_VERSION, configuration))
    applications = pl.read_parquet(
        silver_path(APPLICATION_TABLE), columns=[ID_COLUMN, LABEL_COLUMN]
    )
    training = exclude_holdout(features, load_holdout_ids(holdout_ids_path()))
    training = training.join(applications, on=ID_COLUMN, how="left")
    scores = score_all_columns(training, training.get_column(LABEL_COLUMN))
    log_score_distribution(scores)
    write_score_table(scores, configuration)
    assert_no_suspicious_scores(scores)
    return scores


def main() -> None:
    """Entry point for `python -m hcr.quality.leakage_checks`.

    Scores every configuration before exiting, so one failure does not hide another.
    Exits 1 after logging every offending column when any configuration fails.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    failed_configurations = []
    for configuration in CONFIGURATIONS:
        try:
            run(configuration)
        except LeakageSuspicionError:
            logger.exception("Univariate gate failed for %s", configuration)
            failed_configurations.append(configuration)
    if failed_configurations:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
