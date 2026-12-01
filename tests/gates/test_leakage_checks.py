"""Tests for the univariate AUC leakage gate.

The gate is the most important defence before training: a single column above 0.95
AUC on a credit risk problem is almost certainly a label copy, not a discovery.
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
    monkeypatch.setattr(leakage_checks, "selected_features_path", lambda *_: locations["features"])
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


def test_main_checks_every_configuration_after_a_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def run_configuration(configuration: str) -> tuple[leakage_checks.UnivariateScore, ...]:
        calls.append(configuration)
        if configuration == "full":
            raise LeakageSuspicionError("leaking_feature (0.9900)")
        return ()

    monkeypatch.setattr(leakage_checks, "run", run_configuration)

    with pytest.raises(SystemExit) as error:
        leakage_checks.main()

    assert error.value.code == 1
    assert calls == list(leakage_checks.CONFIGURATIONS)
