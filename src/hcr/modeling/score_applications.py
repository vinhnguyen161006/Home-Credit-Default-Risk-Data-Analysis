"""Score every application once, for the PD_Predicted column of Fact_Application.

Training rows keep their out-of-fold score from Task 10: each was predicted by a model
that never saw it. Holdout rows are scored by the frozen model. Scoring reads holdout
features only, never holdout labels, so it does not consume the single holdout read.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Final

import numpy as np
import polars as pl

from hcr.config import FEATURE_CONFIGURATION, FEATURE_VERSION, ID_COLUMN
from hcr.evaluation.holdout_report import select_holdout_rows
from hcr.modeling.frozen import FrozenModel, load_frozen_model
from hcr.modeling.scorecard import score_probabilities
from hcr.paths import (
    ensure_parent,
    features_path,
    holdout_ids_path,
    scored_applications_path,
    scored_oof_path,
)
from hcr.split.make_holdout import EXPECTED_HOLDOUT_ROWS, load_holdout_ids

if TYPE_CHECKING:
    from pathlib import Path

    import numpy.typing as npt

logger = logging.getLogger(__name__)

DECILE_COUNT: Final = 10

PREDICTION_SCHEMA: Final = pl.Schema(
    {
        ID_COLUMN: pl.Int64,
        "PD_Predicted": pl.Float64,
        "CreditScore": pl.Int64,
        "RiskBandKey": pl.Int64,
        "Model_Version": pl.String,
    }
)


def score_holdout(model: FrozenModel, holdout_features: pl.DataFrame) -> pl.DataFrame:
    """Return calibrated probability, credit score and risk band for each holdout row."""
    probabilities = model.calibrated_probabilities(holdout_features)
    scores, band_keys = score_probabilities(probabilities)
    return pl.DataFrame(
        {
            ID_COLUMN: holdout_features.get_column(ID_COLUMN),
            "PD_Predicted": probabilities,
            "CreditScore": scores,
            "RiskBandKey": band_keys,
            "Model_Version": f"{model.model_version}_{model.configuration}",
        },
        schema=PREDICTION_SCHEMA,
    )


def combine_predictions(training: pl.DataFrame, holdout: pl.DataFrame) -> pl.DataFrame:
    """Stack training and holdout predictions into one row per application.

    Raises:
        ValueError: If an application appears in both sets, which would mean the
            holdout leaked into training.
    """
    typed = [pl.col(column).cast(dtype) for column, dtype in PREDICTION_SCHEMA.items()]
    combined = pl.concat([training.select(typed), holdout.select(typed)]).sort(ID_COLUMN)
    if combined.get_column(ID_COLUMN).n_unique() != combined.height:
        raise ValueError("An application is scored in both the training and holdout sets")
    return combined


def assign_deciles(
    probabilities: npt.NDArray[np.float64], reference: npt.NDArray[np.float64]
) -> npt.NDArray[np.int64]:
    """Return the risk decile of each probability, 1 for the riskiest tenth.

    Cut points come from the reference probabilities, the out-of-fold training scores,
    so the holdout never shapes its own decile boundaries. Isotonic calibration maps
    many applicants to the same probability, so deciles can hold unequal counts.
    """
    if reference.size == 0:
        raise ValueError("Decile cut points need at least one reference probability")
    quantiles = np.arange(1, DECILE_COUNT) / DECILE_COUNT
    cut_points = np.quantile(reference, quantiles)
    ascending_bucket = np.searchsorted(cut_points, probabilities, side="right")
    return (DECILE_COUNT - ascending_bucket).astype(np.int64)


def run(configuration: str = FEATURE_CONFIGURATION) -> Path:
    """Write the scored applications file that build_star joins into Fact_Application."""
    model = load_frozen_model(configuration)
    holdout_features = select_holdout_rows(
        pl.read_parquet(features_path(FEATURE_VERSION, configuration)),
        load_holdout_ids(holdout_ids_path()),
        EXPECTED_HOLDOUT_ROWS,
    )
    training = pl.read_parquet(scored_oof_path(FEATURE_VERSION, configuration))
    combined = combine_predictions(training, score_holdout(model, holdout_features))
    reference = training.get_column("PD_Predicted").to_numpy()
    deciles = assign_deciles(combined.get_column("PD_Predicted").to_numpy(), reference)
    combined = combined.with_columns(pl.Series("DecileKey", deciles))
    destination = ensure_parent(scored_applications_path(FEATURE_VERSION, configuration))
    combined.write_parquet(destination, compression="zstd")
    logger.info("Wrote %s scored applications to %s", combined.height, destination)
    return destination


def main() -> None:
    """Entry point for `python -m hcr.modeling.score_applications`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run()


if __name__ == "__main__":
    main()
