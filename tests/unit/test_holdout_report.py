"""Holdout acceptance numbers and the single-read guard around them."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Final

import numpy as np
import polars as pl
import pytest

from hcr.config import ID_COLUMN, LABEL_COLUMN
from hcr.evaluation.holdout_report import (
    HoldoutEvaluation,
    evaluate_holdout,
    select_holdout_rows,
    summarise_holdout,
)
from hcr.evaluation.metrics import compute_metrics
from hcr.split.make_holdout import HoldoutReadError

if TYPE_CHECKING:
    from pathlib import Path

    from conftest import FrozenCase

SEED: Final = 42
THRESHOLD: Final = 0.5
CV_AUC: Final = 0.78
PROBABILITIES: Final = (0.1, 0.4, 0.35, 0.8, 0.2, 0.7)
LABELS: Final = (0, 0, 1, 1, 0, 1)
APPROVED_DEFAULT_RATE: Final = 1 / 4
APPROVAL_RATE: Final = 4 / 6
SEPARABLE_PROBABILITIES: Final = (0.1, 0.2, 0.8, 0.9)
SEPARABLE_LABELS: Final = (0, 0, 1, 1)
AGE_FLOOR: Final = 20
AGE_SPREAD: Final = 50
FORCE_REASON: Final = "Metric bug fixed after the first read"


def _applications(case: FrozenCase) -> pl.DataFrame:
    identifiers = case.features.get_column(ID_COLUMN)
    return pl.DataFrame(
        {
            ID_COLUMN: identifiers,
            LABEL_COLUMN: case.labels,
            "CODE_GENDER": ["F" if value % 2 else "M" for value in identifiers],
            "AGE_YEARS": [float(AGE_FLOOR + value % AGE_SPREAD) for value in identifiers],
        }
    )


def _evaluate(
    case: FrozenCase, usage_path: Path, force: bool = False, reason: str | None = None
) -> HoldoutEvaluation:
    return evaluate_holdout(
        models={"full": case.model},
        holdout_features={"full": case.features},
        applications=_applications(case),
        holdout_ids=case.features.get_column(ID_COLUMN),
        usage_path=usage_path,
        seed=SEED,
        force=force,
        reason=reason,
    )


def test_summarise_holdout_matches_metric_functions() -> None:
    probabilities, labels = np.array(PROBABILITIES), np.array(LABELS)
    report = summarise_holdout("full", probabilities, labels, THRESHOLD, CV_AUC)
    expected = compute_metrics(probabilities, labels)
    assert report.auc == pytest.approx(expected.auc)
    assert report.cv_holdout_gap == pytest.approx(CV_AUC - expected.auc)
    assert report.approval_rate == pytest.approx(APPROVAL_RATE)
    assert report.default_rate_approved == pytest.approx(APPROVED_DEFAULT_RATE)


def test_summarise_holdout_flags_implausibly_high_auc() -> None:
    report = summarise_holdout(
        "full", np.array(SEPARABLE_PROBABILITIES), np.array(SEPARABLE_LABELS), THRESHOLD, CV_AUC
    )
    assert report.within_plausible_range is False
    assert report.exceeds_leakage_alarm is True


def test_select_holdout_rows_keeps_listed_ids_in_id_order() -> None:
    matrix = pl.DataFrame({ID_COLUMN: [3, 1, 2, 4], "APP_X": [30, 10, 20, 40]})
    selected = select_holdout_rows(matrix, pl.Series(ID_COLUMN, [4, 1]), expected_rows=2)
    assert selected.get_column(ID_COLUMN).to_list() == [1, 4]


def test_select_holdout_rows_rejects_unexpected_row_count() -> None:
    matrix = pl.DataFrame({ID_COLUMN: [1, 2], "APP_X": [10, 20]})
    with pytest.raises(ValueError, match="expected 3"):
        select_holdout_rows(matrix, pl.Series(ID_COLUMN, [1, 2]), expected_rows=3)


def test_evaluate_holdout_reports_each_configuration(
    frozen_case: FrozenCase, tmp_path: Path
) -> None:
    evaluation = _evaluate(frozen_case, tmp_path / "usage.json")
    (report,) = evaluation.reports
    assert report.configuration == "full"
    assert report.rows == frozen_case.features.height
    assert {measurement.attribute for measurement in evaluation.fairness} == {
        "CODE_GENDER",
        "AGE_BAND",
    }


def test_evaluate_holdout_refuses_second_read_without_force(
    frozen_case: FrozenCase, tmp_path: Path
) -> None:
    usage_path = tmp_path / "usage.json"
    _evaluate(frozen_case, usage_path)
    with pytest.raises(HoldoutReadError):
        _evaluate(frozen_case, usage_path)


def test_evaluate_holdout_records_forced_second_read_with_reason(
    frozen_case: FrozenCase, tmp_path: Path
) -> None:
    usage_path = tmp_path / "usage.json"
    _evaluate(frozen_case, usage_path)
    _evaluate(frozen_case, usage_path, force=True, reason=FORCE_REASON)
    records = json.loads(usage_path.read_text(encoding="utf-8"))
    assert [record["reason"] for record in records] == [None, FORCE_REASON]


def test_evaluate_holdout_fails_before_reading_labels_when_features_are_missing(
    frozen_case: FrozenCase, tmp_path: Path
) -> None:
    usage_path = tmp_path / "usage.json"
    broken = frozen_case.features.drop("APP_NOISE")
    with pytest.raises(ValueError, match="APP_NOISE"):
        evaluate_holdout(
            models={"full": frozen_case.model},
            holdout_features={"full": broken},
            applications=_applications(frozen_case),
            holdout_ids=frozen_case.features.get_column(ID_COLUMN),
            usage_path=usage_path,
            seed=SEED,
        )
    assert not usage_path.exists()
