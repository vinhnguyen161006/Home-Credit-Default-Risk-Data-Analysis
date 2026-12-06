"""Scoring every application once for Fact_Application."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np
import polars as pl
import pytest

from hcr.config import ID_COLUMN
from hcr.modeling.score_applications import assign_deciles, combine_predictions, score_holdout

if TYPE_CHECKING:
    from conftest import FrozenCase

HOLDOUT_ROWS: Final = 50
UNKNOWN_BAND_KEY: Final = -1


def _training_predictions(ids: list[int]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            ID_COLUMN: ids,
            "TARGET": [0] * len(ids),
            "PD_Predicted": [0.1] * len(ids),
            "CreditScore": [650] * len(ids),
            "RiskBandKey": [2] * len(ids),
            "Model_Version": ["v1_full"] * len(ids),
        },
        schema_overrides={ID_COLUMN: pl.Int32, "RiskBandKey": pl.Int8},
    )


def test_score_holdout_matches_frozen_model_probabilities(frozen_case: FrozenCase) -> None:
    holdout = frozen_case.features.head(HOLDOUT_ROWS)
    scored = score_holdout(frozen_case.model, holdout)
    np.testing.assert_allclose(
        scored.get_column("PD_Predicted").to_numpy(),
        frozen_case.model.calibrated_probabilities(holdout),
    )
    assert scored.get_column(ID_COLUMN).to_list() == holdout.get_column(ID_COLUMN).to_list()
    assert (scored.get_column("RiskBandKey") != UNKNOWN_BAND_KEY).all()
    assert scored.get_column("Model_Version").unique().to_list() == ["test_full"]


def test_higher_probability_never_gets_a_higher_score(frozen_case: FrozenCase) -> None:
    scored = score_holdout(frozen_case.model, frozen_case.features).sort("PD_Predicted")
    assert (scored.get_column("CreditScore").diff().drop_nulls() <= 0).all()


def test_combine_predictions_keeps_one_row_per_application(frozen_case: FrozenCase) -> None:
    holdout = score_holdout(frozen_case.model, frozen_case.features.head(2))
    combined = combine_predictions(_training_predictions([900, 901]), holdout)
    assert combined.height == 4
    assert combined.get_column(ID_COLUMN).is_sorted()
    assert "TARGET" not in combined.columns


def test_combine_predictions_rejects_overlap(frozen_case: FrozenCase) -> None:
    holdout = score_holdout(frozen_case.model, frozen_case.features.head(2))
    overlapping = holdout.get_column(ID_COLUMN).to_list()
    with pytest.raises(ValueError, match="both"):
        combine_predictions(_training_predictions(overlapping), holdout)


def test_assign_deciles_puts_highest_probability_in_decile_one() -> None:
    reference = np.linspace(0.01, 0.5, 100)
    deciles = assign_deciles(np.array([0.5, 0.01]), reference)
    assert deciles.tolist() == [1, 10]


def test_assign_deciles_splits_reference_into_ten_equal_groups() -> None:
    reference = np.linspace(0.01, 0.5, 1000)
    counts = np.bincount(assign_deciles(reference, reference), minlength=11)[1:]
    assert counts.tolist() == [100] * 10
