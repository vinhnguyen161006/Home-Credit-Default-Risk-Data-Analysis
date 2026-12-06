"""Focused tests for cost-based thresholding and risk deciles."""

import numpy as np

from hcr.modeling.threshold import build_decile_table, cost_at_threshold, search_threshold

PROFIT_MARGIN = 0.15
LOSS_GIVEN_DEFAULT = 0.60
THRESHOLD_GRID = {"min": 0.1, "max": 0.9, "step": 0.1}


def test_cost_at_threshold_weights_each_error_by_credit_amount() -> None:
    point = cost_at_threshold(
        probabilities=np.array([0.9, 0.1, 0.8, 0.2]),
        labels=np.array([0, 1, 1, 0]),
        credit_amounts=np.array([100.0, 200.0, 300.0, 400.0]),
        threshold=0.5,
        profit_margin=PROFIT_MARGIN,
        loss_given_default=LOSS_GIVEN_DEFAULT,
    )
    assert point.false_positive_cost == 15.0
    assert point.false_negative_cost == 120.0
    assert point.total_cost == 135.0
    assert point.approval_rate == 0.5
    assert point.default_rate_approved == 0.5


def test_higher_default_loss_selects_a_more_restrictive_threshold() -> None:
    probabilities = np.array([0.2, 0.4, 0.6, 0.8])
    labels = np.array([0, 1, 0, 1])
    amounts = np.full(4, 100.0)
    high_default_loss, _ = search_threshold(
        probabilities,
        labels,
        amounts,
        THRESHOLD_GRID,
        profit_margin=PROFIT_MARGIN,
        loss_given_default=LOSS_GIVEN_DEFAULT,
    )
    low_default_loss, _ = search_threshold(
        probabilities,
        labels,
        amounts,
        THRESHOLD_GRID,
        profit_margin=PROFIT_MARGIN,
        loss_given_default=0.01,
    )
    assert high_default_loss.threshold < low_default_loss.threshold


def test_higher_lost_margin_selects_a_more_permissive_threshold() -> None:
    probabilities = np.array([0.2, 0.4, 0.6, 0.8])
    labels = np.array([0, 1, 0, 1])
    amounts = np.full(4, 100.0)
    low_lost_margin, _ = search_threshold(
        probabilities,
        labels,
        amounts,
        THRESHOLD_GRID,
        profit_margin=PROFIT_MARGIN,
        loss_given_default=LOSS_GIVEN_DEFAULT,
    )
    high_lost_margin, _ = search_threshold(
        probabilities,
        labels,
        amounts,
        THRESHOLD_GRID,
        profit_margin=0.9,
        loss_given_default=0.01,
    )
    assert high_lost_margin.threshold > low_lost_margin.threshold


def test_search_returns_ordered_cost_curve_and_minimum() -> None:
    probabilities = np.array([0.2, 0.4, 0.6, 0.8])
    labels = np.array([0, 1, 0, 1])
    amounts = np.full(4, 100.0)
    optimum, curve = search_threshold(
        probabilities,
        labels,
        amounts,
        THRESHOLD_GRID,
        profit_margin=PROFIT_MARGIN,
        loss_given_default=LOSS_GIVEN_DEFAULT,
    )
    assert tuple(point.threshold for point in curve) == tuple(np.arange(0.1, 1.0, 0.1).round(1))
    assert optimum.total_cost == min(point.total_cost for point in curve)


def test_decile_table_orders_highest_risk_first() -> None:
    probabilities = np.linspace(0.99, 0.01, 100)
    labels = np.concatenate([np.ones(50, dtype=np.int64), np.zeros(50, dtype=np.int64)])
    rows = build_decile_table(probabilities, labels)
    assert len(rows) == 10
    assert rows[0].mean_predicted_probability > rows[-1].mean_predicted_probability
    assert rows[0].observed_default_rate == 1.0
    assert rows[-1].observed_default_rate == 0.0
    assert rows[-1].cumulative_default_share == 1.0
