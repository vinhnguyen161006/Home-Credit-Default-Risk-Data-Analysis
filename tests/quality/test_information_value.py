"""Information value and weight of evidence on the training rows."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
import pytest

from hcr.config import DashboardConfig
from hcr.quality import information_value
from hcr.quality.information_value import (
    MISSING_BIN_LABEL,
    InformationValueError,
    assign_bins,
    compute_information_values,
    woe_table,
)

ROW_COUNT: Final = 40000
SEED: Final = 11
POSITIVE_SHARE: Final = 0.1
QUANTILE_BINS: Final = 10
SMOOTHING: Final = 0.5
UNINFORMATIVE_IV_CEILING: Final = 0.02
HOLDOUT_MODULO: Final = 5


def _labels() -> pl.Series:
    rng = np.random.default_rng(SEED)
    return pl.Series("TARGET", (rng.random(ROW_COUNT) < POSITIVE_SHARE).astype(int))


def _config(features: tuple[str, ...]) -> DashboardConfig:
    return DashboardConfig(
        min_income_type_applications=1000,
        other_income_type_label="Other",
        iv_features=features,
        iv_quantile_bins=QUANTILE_BINS,
        woe_smoothing=SMOOTHING,
    )


def test_woe_is_finite_when_bin_has_no_defaults() -> None:
    values = pl.Series("value", [0.0] * 100 + [1.0] * 100)
    labels = pl.Series("TARGET", [0] * 100 + [1] * 10 + [0] * 90)

    table = woe_table(assign_bins(values, 2), labels, SMOOTHING)

    assert table["WOE"].is_finite().all()
    assert table["IV"][0] > 0


def test_null_values_get_their_own_bin() -> None:
    values = pl.Series("value", [1.0, 2.0, None, 3.0, None, 4.0])

    bins = assign_bins(values, 2)

    assert bins.filter(pl.col("Bin") == MISSING_BIN_LABEL).height == 2
    assert bins["BinOrder"].max() == bins.filter(pl.col("Bin") == MISSING_BIN_LABEL)["BinOrder"][0]


def test_value_on_cut_point_falls_in_upper_bin() -> None:
    values = pl.Series("value", [1.0, 2.0, 3.0, 4.0])

    bins = assign_bins(values, 2)

    assert bins["Bin"].to_list() == ["(-inf, 2.5)", "(-inf, 2.5)", "[2.5, inf)", "[2.5, inf)"]


def test_category_values_get_one_bin_each() -> None:
    values = pl.Series("value", ["b", "a", None, "a"])

    bins = assign_bins(values, QUANTILE_BINS)

    assert bins["Bin"].to_list() == ["b", "a", MISSING_BIN_LABEL, "a"]
    assert bins["BinOrder"].to_list() == [2, 1, 3, 1]


def test_iv_of_uninformative_column_is_near_zero() -> None:
    rng = np.random.default_rng(SEED + 1)
    values = pl.Series("value", rng.normal(size=ROW_COUNT))

    table = woe_table(assign_bins(values, QUANTILE_BINS), _labels(), SMOOTHING)

    assert table["IV"][0] < UNINFORMATIVE_IV_CEILING


def test_iv_of_informative_column_is_large() -> None:
    labels = _labels()
    rng = np.random.default_rng(SEED + 2)
    values = pl.Series("value", rng.normal(size=ROW_COUNT) + 2.0 * labels.to_numpy())

    table = woe_table(assign_bins(values, QUANTILE_BINS), labels, SMOOTHING)

    assert table["IV"][0] > 0.3


def test_unknown_iv_feature_raises() -> None:
    training = pl.DataFrame({"TARGET": _labels(), "present": np.arange(ROW_COUNT)})

    with pytest.raises(InformationValueError, match="absent_column"):
        compute_information_values(training, _config(("present", "absent_column")))


def test_iv_bins_ignore_holdout_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    labels = _labels()
    identifiers = pl.Series("SK_ID_CURR", range(1, ROW_COUNT + 1))
    is_holdout = identifiers.to_numpy() % HOLDOUT_MODULO == 0
    rng = np.random.default_rng(SEED + 3)
    leaking = np.where(is_holdout, labels.to_numpy().astype(float), rng.normal(size=ROW_COUNT))
    locations = {
        name: tmp_path / f"{name}.parquet" for name in ("features", "silver", "holdout", "out")
    }
    pl.DataFrame({"SK_ID_CURR": identifiers, "candidate": leaking}).write_parquet(
        locations["features"]
    )
    pl.DataFrame({"SK_ID_CURR": identifiers, "TARGET": labels}).write_parquet(locations["silver"])
    pl.DataFrame({"SK_ID_CURR": identifiers.filter(pl.Series(is_holdout))}).write_parquet(
        locations["holdout"]
    )
    monkeypatch.setattr(information_value, "features_path", lambda *_: locations["features"])
    monkeypatch.setattr(information_value, "silver_path", lambda _: locations["silver"])
    monkeypatch.setattr(information_value, "holdout_ids_path", lambda: locations["holdout"])
    monkeypatch.setattr(information_value, "feature_iv_path", lambda: locations["out"])
    monkeypatch.setattr(information_value, "load_dashboard_config", lambda: _config(("candidate",)))

    information_value.run()

    result = pl.read_parquet(locations["out"])
    assert result["IV"][0] < UNINFORMATIVE_IV_CEILING
    assert result["N"].sum() == ROW_COUNT - int(is_holdout.sum())
