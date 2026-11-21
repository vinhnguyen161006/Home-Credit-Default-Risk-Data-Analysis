"""How well the features alone predict gender, a measure of proxy leakage.

Dropping CODE_GENDER from a model does not remove gender from it when other columns carry
the same information. A high out-of-fold AUC here means a model could reconstruct gender
without ever seeing the column, so excluding it is not enough to remove gender bias.

Computed on the training rows only, with the imputer and scaler inside the Pipeline so
they fit within each fold. Measurement only: remediation is out of scope.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Final

import polars as pl
import polars.selectors as cs
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from hcr.config import load_model_config
from hcr.evaluation.confidence import AucInterval, auc_interval
from hcr.modeling.baselines import exclude_holdout
from hcr.modeling.pipeline import build_logistic_pipeline, categorical_columns, numeric_columns
from hcr.modeling.train import stratified_folds
from hcr.paths import (
    ensure_parent,
    features_path,
    gender_proxy_path,
    holdout_ids_path,
    manifest_path,
)
from hcr.split.make_holdout import load_holdout_ids

logger = logging.getLogger(__name__)

ID_COLUMN: Final = "SK_ID_CURR"
GENDER_COLUMN: Final = "CODE_GENDER"
FEMALE_CODE: Final = "F"
MALE_CODE: Final = "M"
FEATURE_VERSION: Final = "v1"
FEATURE_CONFIGURATION: Final = "full"
PROXY_ATTRIBUTE: Final = "GenderProxy"
PROXY_GROUP: Final = "All"
PROXY_DATASET: Final = "TrainCV"
OUTPUT_SCHEMA: Final = {
    "Attribute": pl.String,
    "Group": pl.String,
    "Dataset": pl.String,
    "N": pl.Int64,
    "Positives": pl.Int64,
    "AUC": pl.Float64,
    "CI_Low": pl.Float64,
    "CI_High": pl.Float64,
}


def keep_known_gender_rows(frame: pl.DataFrame) -> pl.DataFrame:
    """Drop rows whose gender is not F or M, so Unknown and null never become a class."""
    return frame.filter(pl.col(GENDER_COLUMN).is_in([FEMALE_CODE, MALE_CODE]))


def columns_derived_from(manifest_file: Path, source_column: str) -> tuple[str, ...]:
    """Return every matrix column the manifest traces back to one source column."""
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    return tuple(
        entry["name"] for entry in manifest["columns"] if entry["source_column"] == source_column
    )


def proxy_feature_frame(frame: pl.DataFrame, excluded: tuple[str, ...]) -> pl.DataFrame:
    """Return the feature columns, without the id, gender or any column derived from it.

    Numeric columns are narrowed to float32. The imputer and its missing-value indicators
    multiply the matrix several times over, and single precision is ample for a ranking
    measure while halving the peak memory.
    """
    features = frame.drop(sorted({ID_COLUMN, GENDER_COLUMN, *excluded}), strict=False)
    return features.with_columns(cs.numeric().cast(pl.Float32))


def gender_proxy_auc(
    features: pl.DataFrame,
    is_female: pl.Series,
    n_splits: int,
    random_seed: int,
) -> AucInterval:
    """Cross-validated AUC of a logistic regression predicting gender from the features.

    Args:
        features: Feature columns only, already stripped of gender and its derivatives.
        is_female: 1 for F, 0 for M, aligned with the rows of features.
        n_splits: Number of stratified folds.
        random_seed: Seed fixing the folds across runs.

    Returns:
        Out-of-fold AUC with its 95 percent interval.
    """
    labels = is_female.cast(pl.Int64).to_numpy()
    pipeline = build_logistic_pipeline(
        numeric=numeric_columns(features.schema),
        categorical=categorical_columns(features.schema),
    )
    folds = stratified_folds(is_female, n_splits, random_seed)
    probabilities = cross_val_predict(
        pipeline, features.to_pandas(), labels, cv=folds, method="predict_proba"
    )[:, 1]
    auc = float(roc_auc_score(labels, probabilities))
    positives = int(labels.sum())
    return auc_interval(auc, positives, len(labels) - positives)


def proxy_table(interval: AucInterval) -> pl.DataFrame:
    """Format one proxy result as a Fact_FairnessMetrics row."""
    return pl.DataFrame(
        {
            "Attribute": [PROXY_ATTRIBUTE],
            "Group": [PROXY_GROUP],
            "Dataset": [PROXY_DATASET],
            "N": [interval.positives + interval.negatives],
            "Positives": [interval.positives],
            "AUC": [interval.auc],
            "CI_Low": [interval.lower],
            "CI_High": [interval.upper],
        },
        schema=OUTPUT_SCHEMA,
    )


def run() -> Path:
    """Measure the gender proxy on the training rows and write the result.

    Returns:
        Path of the written Parquet file.
    """
    model_config = load_model_config()
    matrix = pl.read_parquet(features_path(FEATURE_VERSION, FEATURE_CONFIGURATION))
    training = keep_known_gender_rows(exclude_holdout(matrix, load_holdout_ids(holdout_ids_path())))
    excluded = columns_derived_from(
        manifest_path(FEATURE_VERSION, FEATURE_CONFIGURATION), GENDER_COLUMN
    )
    logger.info("Excluding gender and its derivatives: %s", excluded)
    interval = gender_proxy_auc(
        proxy_feature_frame(training, excluded),
        training.get_column(GENDER_COLUMN) == FEMALE_CODE,
        model_config.n_splits,
        model_config.random_seed,
    )
    destination = ensure_parent(gender_proxy_path())
    proxy_table(interval).write_parquet(destination, compression="zstd")
    logger.info(
        "Gender proxy AUC %.4f (%.4f to %.4f) on %s rows, written to %s",
        interval.auc,
        interval.lower,
        interval.upper,
        interval.positives + interval.negatives,
        destination,
    )
    return destination


def main() -> None:
    """Entry point for `python -m hcr.evaluation.gender_proxy`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run()


if __name__ == "__main__":
    main()
