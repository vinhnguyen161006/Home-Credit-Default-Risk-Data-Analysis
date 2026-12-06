"""Focused tests for scorecard transformations and risk bands."""

import numpy as np

from hcr.modeling.scorecard import (
    UNKNOWN_BAND_KEY,
    assign_bands,
    build_risk_band_dimension,
    derive_parameters,
    probability_to_score,
)

ANCHOR_ODDS = 19.0
ANCHOR_PROBABILITY = 1.0 / (1.0 + ANCHOR_ODDS)
POINTS_TO_DOUBLE_ODDS = 20


def test_anchor_odds_maps_to_anchor_score() -> None:
    parameters = derive_parameters()
    score = probability_to_score(np.array([ANCHOR_PROBABILITY]), parameters)[0]
    assert score == 600


def test_odds_double_every_twenty_points() -> None:
    parameters = derive_parameters()
    probabilities = np.array([1.0 / 20.0, 1.0 / 39.0])
    scores = probability_to_score(probabilities, parameters)
    assert scores[1] - scores[0] == POINTS_TO_DOUBLE_ODDS


def test_higher_default_probability_yields_lower_score() -> None:
    scores = probability_to_score(np.array([0.01, 0.1, 0.5, 0.9]), derive_parameters())
    assert np.all(np.diff(scores) < 0)


def test_score_is_monotonic_in_probability() -> None:
    probabilities = np.linspace(0.01, 0.99, 100)
    scores = probability_to_score(probabilities, derive_parameters())
    assert np.all(np.diff(scores) < 0)


def test_score_transform_is_finite_at_probability_extremes() -> None:
    scores = probability_to_score(np.array([0.0, 1.0]), derive_parameters())
    assert np.isfinite(scores).all()


def test_every_band_receives_at_least_one_application() -> None:
    bands = build_risk_band_dimension()
    scores = np.array([680.0, 640.0, 600.0, 560.0, 520.0])
    keys = assign_bands(scores, bands)
    assert set(keys) == {1, 2, 3, 4, 5}


def test_band_boundaries_are_half_open() -> None:
    bands = build_risk_band_dimension()
    scores = np.array([660.0, 620.0, 580.0, 540.0])
    keys = assign_bands(scores, bands)
    np.testing.assert_array_equal(keys, np.array([1, 2, 3, 4]))


def test_null_score_receives_unknown_band_key() -> None:
    bands = build_risk_band_dimension()
    keys = assign_bands(np.array([np.nan]), bands)
    np.testing.assert_array_equal(keys, np.array([UNKNOWN_BAND_KEY]))


def test_risk_band_dimension_has_sort_order() -> None:
    bands = build_risk_band_dimension()
    assert [band.sort_order for band in bands] == [0, 1, 2, 3, 4, 5]


def test_risk_band_keys_are_integers_not_labels() -> None:
    bands = build_risk_band_dimension()
    assert all(isinstance(band.key, int) for band in bands)
    assert [band.key for band in bands[1:]] == [1, 2, 3, 4, 5]


def test_scorecard_is_deterministic_across_runs() -> None:
    probabilities = np.array([0.01, 0.1, 0.5, 0.9])
    parameters = derive_parameters()
    np.testing.assert_array_equal(
        probability_to_score(probabilities, parameters),
        probability_to_score(probabilities, parameters),
    )
