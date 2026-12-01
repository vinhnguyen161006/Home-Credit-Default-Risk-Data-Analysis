"""Step 6 gates, including the univariate AUC check.

The univariate gate is the most important defence in the system, so it gets the most tests. A
single column scoring above 0.95 on a credit risk problem is almost certainly leakage or a label
copy; for scale, all three EXT_SOURCE columns together reach about 0.70.

Note which gates stop and which drop a column. An all-null column is a configuration mistake the
run can absorb; an infinity or a suspicious correlation means a downstream number would be wrong
rather than merely absent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
import pytest

from hcr.quality import leakage_checks
from hcr.quality.leakage_checks import (
    NEUTRAL_AUC,
    UNIVARIATE_AUC_CEILING,
    LeakageSuspicionError,
    run_univariate_gate,
    score_column_univariate,
)

ROW_COUNT: Final = 3000
SEED: Final = 7
POSITIVE_SHARE: Final = 0.3
SPARSE_ROWS: Final = 900
TINY_ROWS: Final = 30
HOLDOUT_MODULO: Final = 5
EXT_SOURCE_LIKE_SHIFT: Final = 0.35
EXT_SOURCE_LIKE_AUC_RANGE: Final = (0.55, 0.70)


def test_all_null_column_is_dropped_not_fatal() -> None:
    """TODO An entirely null column is removed and the run continues.

    Assert the column is gone and no exception was raised. It signals a features.yml defect worth
    logging, not a reason to discard a completed aggregation.
    """
    raise NotImplementedError


def test_dropped_column_is_logged_and_recorded_in_manifest() -> None:
    """TODO A dropped column appears in the log and in the manifest record.

    A column that disappears without a record makes the matrix unauditable, and the column count
    difference between generation and training becomes unexplainable.
    """
    raise NotImplementedError


def test_constant_column_is_dropped() -> None:
    """TODO A single-valued column is removed."""
    raise NotImplementedError


def test_constant_column_with_informative_nulls_is_kept() -> None:
    """TODO A column of one value plus varying nulls is kept when no flag covers it.

    The absence is the signal. Dropping it would discard the information the missingness flag
    convention exists to preserve.
    """
    raise NotImplementedError


def test_infinite_value_stops_the_pipeline() -> None:
    """TODO A column containing infinity raises.

    Stop, not drop. An infinity reaching LightGBM produces an uninterpretable split, and reaching
    Power BI produces a blank measure with no indication why.
    """
    raise NotImplementedError


def test_infinite_value_is_not_silently_replaced() -> None:
    """TODO The gate does not convert infinity to null and continue.

    The unguarded division that produced it is the defect. Repairing it here would leave the
    feature SQL wrong and the next run would reproduce it.
    """
    raise NotImplementedError


def test_perfectly_correlated_pair_is_detected() -> None:
    """TODO Two identical columns are reported at correlation 1.0.

    A copied column is one of the five named leakage sources.
    """
    raise NotImplementedError


def test_correlation_check_excludes_the_label() -> None:
    """TODO A feature correlating with TARGET is not reported by the correlation gate.

    That case belongs to the univariate AUC gate, which stops and asks for an investigation. The
    correlation gate silently removing it would lose the finding.
    """
    raise NotImplementedError


def test_correlation_survivor_choice_is_deterministic() -> None:
    """TODO The same pair yields the same survivor across two runs.

    An arbitrary choice makes two runs produce different matrices, which breaks the
    reproducibility criterion in a way that is tedious to diagnose.
    """
    raise NotImplementedError


def _labels(row_count: int = ROW_COUNT) -> pl.Series:
    rng = np.random.default_rng(SEED)
    return pl.Series("TARGET", (rng.random(row_count) < POSITIVE_SHARE).astype(int))


def _noisy_column(labels: pl.Series, shift: float) -> pl.Series:
    rng = np.random.default_rng(SEED + 1)
    values = rng.normal(size=len(labels)) + shift * labels.to_numpy()
    return pl.Series("noisy", values)


def test_univariate_auc_above_ceiling_stops_the_pipeline() -> None:
    labels = _labels()
    frame = pl.DataFrame(
        {"leaky_copy": labels.cast(pl.Float64), "noisy": _noisy_column(labels, 0.3)}
    )

    with pytest.raises(LeakageSuspicionError, match=r"leaky_copy \(1\.0000\)"):
        run_univariate_gate(frame, labels)


def test_univariate_auc_detects_inverted_leakage() -> None:
    labels = _labels()
    inverted = (1 - labels).cast(pl.Float64)

    assert score_column_univariate(inverted, labels) > UNIVARIATE_AUC_CEILING


def test_univariate_auc_ignores_nulls_rather_than_imputing() -> None:
    labels = _labels()
    mostly_null = pl.Series(
        "sparse_leak",
        [float(value) if position < SPARSE_ROWS else None for position, value in enumerate(labels)],
    )

    assert score_column_univariate(mostly_null, labels) > UNIVARIATE_AUC_CEILING


def test_univariate_auc_returns_neutral_for_tiny_samples() -> None:
    labels = _labels()
    tiny = pl.Series(
        "tiny_leak",
        [float(value) if position < TINY_ROWS else None for position, value in enumerate(labels)],
    )

    assert score_column_univariate(tiny, labels) == NEUTRAL_AUC


def test_univariate_auc_scores_categorical_columns_by_category_rate() -> None:
    labels = _labels()
    category = pl.Series("category", ["bad" if value else "good" for value in labels])

    assert score_column_univariate(category, labels) > UNIVARIATE_AUC_CEILING


def test_ext_source_like_column_passes_the_univariate_gate() -> None:
    labels = _labels()
    frame = pl.DataFrame({"ext_like": _noisy_column(labels, EXT_SOURCE_LIKE_SHIFT)})

    scores = run_univariate_gate(frame, labels)

    assert EXT_SOURCE_LIKE_AUC_RANGE[0] < scores[0].auc < EXT_SOURCE_LIKE_AUC_RANGE[1]


def _write_matrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, leak_on: str) -> dict[str, Path]:
    labels = _labels()
    identifiers = pl.Series("SK_ID_CURR", range(1, ROW_COUNT + 1))
    is_holdout = identifiers.to_numpy() % HOLDOUT_MODULO == 0
    rng = np.random.default_rng(SEED + 2)
    leaking = np.where(
        is_holdout if leak_on == "holdout" else ~is_holdout,
        labels.to_numpy().astype(float),
        rng.normal(size=ROW_COUNT),
    )
    locations = {
        "features": tmp_path / "features.parquet",
        "silver": tmp_path / "silver.parquet",
        "holdout": tmp_path / "holdout.parquet",
        "report": tmp_path / "report.parquet",
    }
    pl.DataFrame({"SK_ID_CURR": identifiers, "candidate": leaking}).write_parquet(
        locations["features"]
    )
    pl.DataFrame({"SK_ID_CURR": identifiers, "TARGET": labels}).write_parquet(locations["silver"])
    pl.DataFrame({"SK_ID_CURR": identifiers.filter(pl.Series(is_holdout))}).write_parquet(
        locations["holdout"]
    )
    monkeypatch.setattr(leakage_checks, "features_path", lambda *_: locations["features"])
    monkeypatch.setattr(leakage_checks, "silver_path", lambda _: locations["silver"])
    monkeypatch.setattr(leakage_checks, "holdout_ids_path", lambda: locations["holdout"])
    monkeypatch.setattr(leakage_checks, "univariate_auc_path", lambda _: locations["report"])
    return locations


def test_univariate_gate_reads_training_rows_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_matrix(tmp_path, monkeypatch, leak_on="holdout")

    scores = leakage_checks.run("full")

    assert all(not score.suspicious for score in scores)


def test_univariate_report_is_written_before_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    locations = _write_matrix(tmp_path, monkeypatch, leak_on="training")

    with pytest.raises(LeakageSuspicionError, match="candidate"):
        leakage_checks.run("full")

    report = pl.read_parquet(locations["report"])
    assert report["Feature"].to_list() == ["candidate"]
    assert report["IsSuspicious"].to_list() == [1]
    assert report["CheckType"].to_list() == ["UnivariateAUC"]


def test_all_gates_report_before_raising() -> None:
    """TODO A matrix failing several gates reports every failure.

    One run should surface every problem rather than one per run.
    """
    raise NotImplementedError
