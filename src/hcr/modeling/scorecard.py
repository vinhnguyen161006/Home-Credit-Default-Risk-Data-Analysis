"""Convert calibrated default probabilities into a score and ordered risk band."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import mlflow
import numpy as np
import polars as pl

from hcr.config import (
    FEATURE_VERSION,
    ID_COLUMN,
    LABEL_COLUMN,
    load_model_config,
    mlflow_experiment_name,
    mlflow_tracking_uri,
)
from hcr.modeling.calibrate import CALIBRATED_PROBABILITY_COLUMN
from hcr.paths import calibrated_oof_path, ensure_parent, scored_oof_path

if TYPE_CHECKING:
    import numpy.typing as npt

logger = logging.getLogger(__name__)

ANCHOR_SCORE: Final = 600
ANCHOR_ODDS: Final = 19.0
POINTS_TO_DOUBLE_ODDS: Final = 20
PROBABILITY_CLIP: Final = 1e-6
BAND_LABELS: Final = ("A", "B", "C", "D", "E")
UNKNOWN_BAND_KEY: Final = -1


@dataclass(frozen=True)
class ScorecardParameters:
    """Constants defining the monotonic log-odds score transform.

    Attributes:
        factor: Score points per natural-log unit of odds.
        offset: Constant anchoring the chosen odds at ANCHOR_SCORE.
    """

    factor: float
    offset: float


@dataclass(frozen=True)
class RiskBand:
    """One row in the risk-band dimension.

    Attributes:
        key: Integer surrogate key.
        label: Ordered band label A through E, or Unknown.
        min_score: Inclusive lower bound, or None for an unbounded interval.
        max_score: Exclusive upper bound, or None for an unbounded interval.
        sort_order: Explicit visual order.
    """

    key: int
    label: str
    min_score: int | None
    max_score: int | None
    sort_order: int


def derive_parameters(
    anchor_score: int = ANCHOR_SCORE,
    anchor_odds: float = ANCHOR_ODDS,
    points_to_double: int = POINTS_TO_DOUBLE_ODDS,
) -> ScorecardParameters:
    """Derive score transform parameters from the anchor and odds scale.

    Args:
        anchor_score: Score at the anchor odds.
        anchor_odds: Non-default to default odds at the anchor.
        points_to_double: Score increase for each doubling of non-default odds.

    Raises:
        ValueError: If any scorecard parameter is invalid.
    """
    if not isinstance(anchor_score, int) or isinstance(anchor_score, bool):
        raise TypeError("Anchor score must be an integer")
    if not np.isfinite(anchor_odds) or anchor_odds <= 0:
        raise ValueError("Anchor odds must be finite and greater than zero")
    if not isinstance(points_to_double, int) or isinstance(points_to_double, bool):
        raise TypeError("Points to double odds must be an integer")
    if points_to_double <= 0:
        raise ValueError("Points to double odds must be greater than zero")

    factor = points_to_double / np.log(2.0)
    offset = anchor_score - factor * np.log(anchor_odds)
    parameters = ScorecardParameters(factor=float(factor), offset=float(offset))
    anchor_probability = 1.0 / (1.0 + anchor_odds)
    anchor_value = probability_to_score(
        np.array([anchor_probability], dtype=np.float64), parameters
    )[0]
    if not np.isclose(anchor_value, anchor_score, rtol=0.0, atol=1e-10):
        raise ValueError("Scorecard parameters do not reproduce the configured anchor")
    return parameters


def probability_to_score(
    probabilities: npt.NDArray[np.float64],
    parameters: ScorecardParameters,
) -> npt.NDArray[np.float64]:
    """Convert default probabilities to integer display scores.

    Probabilities are clipped only at the mathematical endpoints so finite model
    outputs retain their ordering and precision.
    """
    scores = np.asarray(probabilities, dtype=np.float64)
    if scores.ndim != 1:
        raise ValueError("Scorecard probabilities must be one-dimensional")
    if not np.isfinite(scores).all():
        raise ValueError("Scorecard probabilities must be finite")
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Scorecard probabilities must lie in [0, 1]")
    if not np.isfinite(parameters.factor) or parameters.factor <= 0:
        raise ValueError("Scorecard factor must be finite and greater than zero")
    if not np.isfinite(parameters.offset):
        raise ValueError("Scorecard offset must be finite")

    clipped = np.clip(scores, PROBABILITY_CLIP, 1.0 - PROBABILITY_CLIP)
    log_default_odds = np.log(clipped / (1.0 - clipped))
    return np.asarray(
        np.rint(parameters.offset - parameters.factor * log_default_odds),
        dtype=np.float64,
    )


def assign_bands(
    scores: npt.NDArray[np.float64], bands: tuple[RiskBand, ...]
) -> npt.NDArray[np.int64]:
    """Assign scores to half-open bands, using the unknown key for non-finite scores."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("Scores must be one-dimensional")
    if not bands:
        raise ValueError("At least one risk band is required")
    if len({band.key for band in bands}) != len(bands):
        raise ValueError("Risk band keys must be unique")
    unknown_bands = [band for band in bands if band.key == UNKNOWN_BAND_KEY]
    if len(unknown_bands) != 1:
        raise ValueError("Risk bands must contain exactly one unknown key")

    band_keys = np.full(values.shape, UNKNOWN_BAND_KEY, dtype=np.int64)
    finite = np.isfinite(values)
    for band in bands:
        if band.key == UNKNOWN_BAND_KEY:
            continue
        lower = (
            np.ones(values.shape, dtype=np.bool_)
            if band.min_score is None
            else values >= band.min_score
        )
        upper = (
            np.ones(values.shape, dtype=np.bool_)
            if band.max_score is None
            else values < band.max_score
        )
        matches = finite & lower & upper
        if (band_keys[matches] != UNKNOWN_BAND_KEY).any():
            raise ValueError("Risk band intervals overlap")
        band_keys[matches] = band.key
    if (band_keys[finite] == UNKNOWN_BAND_KEY).any():
        raise ValueError("At least one finite score falls outside the configured risk bands")
    return band_keys


def build_risk_band_dimension() -> tuple[RiskBand, ...]:
    """Build the unknown row and configured ordered score bands A through E."""
    model_config = load_model_config()
    definitions = model_config.scorecard.bands
    labels = tuple(band.label for band in definitions)
    if labels != BAND_LABELS:
        raise ValueError(f"Scorecard bands must be ordered as {BAND_LABELS}")
    if definitions[-1].min_score is not None:
        raise ValueError("The final scorecard band must have no lower bound")

    bands = [RiskBand(UNKNOWN_BAND_KEY, "Unknown", None, None, 0)]
    for index, definition in enumerate(definitions):
        upper_bound = None if index == 0 else definitions[index - 1].min_score
        bands.append(
            RiskBand(
                key=index + 1,
                label=definition.label,
                min_score=definition.min_score,
                max_score=upper_bound,
                sort_order=index + 1,
            )
        )
    return tuple(bands)


def score_probabilities(
    probabilities: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Return the configured credit score and risk band key for each probability.

    Shared by the scored OOF file and the holdout scoring step, so training and holdout
    rows in Fact_Application use one scale and one set of band boundaries.
    """
    scorecard_config = load_model_config().scorecard
    parameters = derive_parameters(
        anchor_score=scorecard_config.anchor_score,
        anchor_odds=scorecard_config.anchor_odds,
        points_to_double=scorecard_config.points_to_double_odds,
    )
    scores = probability_to_score(probabilities, parameters)
    keys = assign_bands(scores, build_risk_band_dimension())
    return scores.astype(np.int64), np.asarray(keys, dtype=np.int64)


def run(configuration: str = "full") -> tuple[RiskBand, ...]:
    """Write a separate scored OOF artifact for downstream serving joins."""
    source_path = calibrated_oof_path(FEATURE_VERSION, configuration)
    if not source_path.is_file():
        raise FileNotFoundError(f"Calibrated OOF predictions are missing: {source_path}")
    predictions = pl.read_parquet(source_path)
    required = {ID_COLUMN, LABEL_COLUMN, CALIBRATED_PROBABILITY_COLUMN}
    if not required.issubset(predictions.columns):
        missing_columns = sorted(required - set(predictions.columns))
        raise ValueError(f"Calibrated OOF file lacks required columns: {missing_columns}")
    if predictions.get_column(ID_COLUMN).null_count():
        raise ValueError("Calibrated OOF predictions contain null identifiers")
    if predictions.get_column(ID_COLUMN).n_unique() != predictions.height:
        raise ValueError("Calibrated OOF predictions contain duplicate identifiers")

    scorecard_config = load_model_config().scorecard
    probabilities = predictions.get_column(CALIBRATED_PROBABILITY_COLUMN).to_numpy()
    scores, risk_band_keys = score_probabilities(probabilities)
    bands = build_risk_band_dimension()
    scored = predictions.with_columns(
        pl.col(CALIBRATED_PROBABILITY_COLUMN).alias("PD_Predicted"),
        pl.Series("CreditScore", scores.astype(np.int64)),
        pl.Series("RiskBandKey", risk_band_keys),
        pl.lit(f"{FEATURE_VERSION}_{configuration}").alias("Model_Version"),
    )
    destination = ensure_parent(scored_oof_path(FEATURE_VERSION, configuration))
    scored.write_parquet(destination, compression="zstd")

    mlflow.set_tracking_uri(mlflow_tracking_uri())
    mlflow.set_experiment(mlflow_experiment_name())
    with mlflow.start_run(run_name=f"scorecard_{configuration}"):
        mlflow.set_tags({"model_configuration": configuration})
        mlflow.log_params(
            {
                "feature_version": FEATURE_VERSION,
                "anchor_score": scorecard_config.anchor_score,
                "anchor_odds": scorecard_config.anchor_odds,
                "points_to_double_odds": scorecard_config.points_to_double_odds,
            }
        )
        mlflow.log_metrics(
            {
                f"risk_band_count_{band.label}": int(
                    (scored.get_column("RiskBandKey") == band.key).sum()
                )
                for band in bands
                if band.key != UNKNOWN_BAND_KEY
            }
        )
        mlflow.log_artifact(str(destination), artifact_path="scorecard")
    logger.info("Wrote %s scored OOF rows for %s to %s", scored.height, configuration, destination)
    return bands


def main() -> None:
    """Entry point for `python -m hcr.modeling.scorecard`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        for configuration in ("full", "no_ext_source"):
            bands = run(configuration)
            logger.info("Wrote %s risk bands for %s", len(bands) - 1, configuration)
    except (FileNotFoundError, ValueError) as error:
        logger.exception("Scorecard generation failed")
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
