"""The three fairness measures on hand-built groups whose answers are known in advance."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

import numpy as np
import polars as pl
import pytest

from hcr.evaluation.fairness import (
    UNKNOWN_GROUP,
    build_age_bands,
    measure_attribute,
    measure_group,
    write_fairness_table,
)

if TYPE_CHECKING:
    from pathlib import Path

SEED: Final = 42
THRESHOLD: Final = 0.5
HAND_PROBABILITIES: Final = (0.1, 0.2, 0.6, 0.8)
HAND_LABELS: Final = (0, 0, 1, 1)
HAND_APPROVAL_RATE: Final = 0.5
HAND_CALIBRATION_GAP: Final = -0.075
AGES: Final = (20.0, 25.0, 34.9, 70.0, None)
EXPECTED_AGE_BANDS: Final = ("<25", "25-34", "25-34", "65+", UNKNOWN_GROUP)
OVERSTATED_ROWS: Final = 600
OVERSTATED_POSITIVES: Final = 120
OVERSTATED_POSITIVE_PD: Final = 0.6
OVERSTATED_NEGATIVE_PD: Final = 0.35
OVERSTATED_GAP: Final = 0.2
OVERSTATED_APPROVAL: Final = 0.8
ACCURATE_ROWS: Final = 400
ACCURATE_POSITIVES: Final = 100
ACCURATE_POSITIVE_PD: Final = 0.4
ACCURATE_NEGATIVE_PD: Final = 0.2
UNKNOWN_ROWS: Final = 2
UNKNOWN_PD: Final = 0.1


def _group(
    name: str | None, rows: int, positives: int, positive_pd: float, negative_pd: float
) -> tuple[list[str | None], list[int], list[float]]:
    labels = [1] * positives + [0] * (rows - positives)
    probabilities = [positive_pd] * positives + [negative_pd] * (rows - positives)
    return [name] * rows, labels, probabilities


def _two_known_groups() -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    parts = (
        _group(
            "F",
            OVERSTATED_ROWS,
            OVERSTATED_POSITIVES,
            OVERSTATED_POSITIVE_PD,
            OVERSTATED_NEGATIVE_PD,
        ),
        _group("M", ACCURATE_ROWS, ACCURATE_POSITIVES, ACCURATE_POSITIVE_PD, ACCURATE_NEGATIVE_PD),
        _group(None, UNKNOWN_ROWS, 0, UNKNOWN_PD, UNKNOWN_PD),
    )
    genders = [value for part in parts for value in part[0]]
    labels = np.array([value for part in parts for value in part[1]], dtype=np.int64)
    probabilities = np.array([value for part in parts for value in part[2]])
    return pl.DataFrame({"CODE_GENDER": genders}), probabilities, labels


def test_age_bands_follow_dashboard_boundaries() -> None:
    bands = build_age_bands(pl.Series("AGE_YEARS", AGES))
    assert tuple(bands.to_list()) == EXPECTED_AGE_BANDS


def test_measure_group_matches_hand_calculation() -> None:
    measurement = measure_group(
        np.array(HAND_PROBABILITIES),
        np.array(HAND_LABELS),
        THRESHOLD,
        "CODE_GENDER",
        "F",
        seed=SEED,
    )
    assert measurement.approval_rate == pytest.approx(HAND_APPROVAL_RATE)
    assert measurement.auc == pytest.approx(1.0)
    assert measurement.calibration_gap == pytest.approx(HAND_CALIBRATION_GAP)


def test_measure_group_flags_small_group_as_unreliable() -> None:
    measurement = measure_group(
        np.array(HAND_PROBABILITIES),
        np.array(HAND_LABELS),
        THRESHOLD,
        "CODE_GENDER",
        "F",
        seed=SEED,
    )
    assert measurement.reliable is False


def test_measure_group_reports_single_class_group_without_auc() -> None:
    measurement = measure_group(
        np.full(UNKNOWN_ROWS, UNKNOWN_PD),
        np.zeros(UNKNOWN_ROWS, dtype=np.int64),
        THRESHOLD,
        "CODE_GENDER",
        UNKNOWN_GROUP,
        seed=SEED,
    )
    assert math.isnan(measurement.auc)
    assert measurement.rows == UNKNOWN_ROWS


def test_measure_attribute_orders_groups_largest_first() -> None:
    frame, probabilities, labels = _two_known_groups()
    groups = measure_attribute(frame, probabilities, labels, THRESHOLD, "CODE_GENDER", seed=SEED)
    assert [group.group for group in groups] == ["F", "M", UNKNOWN_GROUP]


def test_measure_attribute_finds_the_overstated_group() -> None:
    frame, probabilities, labels = _two_known_groups()
    overstated, accurate, _ = measure_attribute(
        frame, probabilities, labels, THRESHOLD, "CODE_GENDER", seed=SEED
    )
    assert overstated.calibration_gap == pytest.approx(OVERSTATED_GAP)
    assert accurate.calibration_gap == pytest.approx(0.0)


def test_measure_attribute_measures_approval_rate_per_group() -> None:
    frame, probabilities, labels = _two_known_groups()
    overstated, accurate, unknown = measure_attribute(
        frame, probabilities, labels, THRESHOLD, "CODE_GENDER", seed=SEED
    )
    assert overstated.approval_rate == pytest.approx(OVERSTATED_APPROVAL)
    assert accurate.approval_rate == pytest.approx(1.0)
    assert unknown.reliable is False


def test_write_fairness_table_keeps_every_group(tmp_path: Path) -> None:
    frame, probabilities, labels = _two_known_groups()
    groups = measure_attribute(frame, probabilities, labels, THRESHOLD, "CODE_GENDER", seed=SEED)
    written = pl.read_parquet(write_fairness_table(groups, tmp_path / "fairness.parquet"))
    assert written.height == len(groups)
