"""Gender proxy measurement: features alone predicting gender, on training rows only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
import pytest

from hcr.evaluation import gender_proxy
from hcr.evaluation.gender_proxy import (
    columns_derived_from,
    gender_proxy_auc,
    keep_known_gender_rows,
    proxy_feature_frame,
)

ROW_COUNT: Final = 3000
SEED: Final = 5
N_SPLITS: Final = 3
HOLDOUT_MODULO: Final = 5
PLANTED_PROXY_MIN_AUC: Final = 0.95
NO_SIGNAL_MAX_AUC: Final = 0.60
NOISE_COLUMNS: Final = 4


def _matrix() -> pl.DataFrame:
    rng = np.random.default_rng(SEED)
    female = rng.random(ROW_COUNT) < 0.5
    frame = pl.DataFrame(
        {
            "SK_ID_CURR": np.arange(1, ROW_COUNT + 1),
            "CODE_GENDER": np.where(female, "F", "M"),
            "GENDER_COPY": female.astype(float),
        }
    )
    noise = {f"noise_{i}": rng.normal(size=ROW_COUNT) for i in range(NOISE_COLUMNS)}
    return frame.with_columns([pl.Series(name, values) for name, values in noise.items()])


def _write_manifest(path: Path) -> None:
    entries = [
        {"name": "CODE_GENDER", "source_column": "CODE_GENDER"},
        {"name": "GENDER_COPY", "source_column": "CODE_GENDER"},
        {"name": "noise_0", "source_column": "noise_0"},
    ]
    path.write_text(json.dumps({"columns": entries}), encoding="utf-8")


def test_gender_proxy_excludes_gender_column() -> None:
    features = proxy_feature_frame(_matrix(), ("GENDER_COPY",))

    assert "CODE_GENDER" not in features.columns
    assert "SK_ID_CURR" not in features.columns
    assert "GENDER_COPY" not in features.columns
    assert "noise_0" in features.columns


def test_gender_proxy_drops_unknown_gender_rows() -> None:
    frame = pl.DataFrame({"CODE_GENDER": ["F", "M", "Unknown", None, "F"]})

    assert keep_known_gender_rows(frame)["CODE_GENDER"].to_list() == ["F", "M", "F"]


def test_columns_derived_from_follows_the_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    _write_manifest(manifest)

    assert columns_derived_from(manifest, "CODE_GENDER") == ("CODE_GENDER", "GENDER_COPY")


def test_gender_proxy_detects_a_planted_proxy() -> None:
    matrix = _matrix()
    is_female = matrix.get_column("CODE_GENDER") == "F"

    interval = gender_proxy_auc(proxy_feature_frame(matrix, ()), is_female, N_SPLITS, SEED)

    assert interval.auc > PLANTED_PROXY_MIN_AUC
    assert interval.lower <= interval.auc <= interval.upper


def test_gender_proxy_uses_training_rows_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    matrix = _matrix()
    is_holdout = matrix.get_column("SK_ID_CURR").to_numpy() % HOLDOUT_MODULO == 0
    rng = np.random.default_rng(SEED + 1)
    leaking = np.where(
        is_holdout,
        (matrix.get_column("CODE_GENDER") == "F").cast(pl.Float64).to_numpy(),
        rng.normal(size=ROW_COUNT),
    )
    matrix = matrix.drop("GENDER_COPY").with_columns(pl.Series("holdout_only_leak", leaking))
    locations = {name: tmp_path / name for name in ("features", "manifest", "holdout", "out")}
    matrix.write_parquet(locations["features"])
    _write_manifest(locations["manifest"])
    matrix.filter(pl.Series(is_holdout)).select("SK_ID_CURR").write_parquet(locations["holdout"])
    monkeypatch.setattr(gender_proxy, "features_path", lambda *_: locations["features"])
    monkeypatch.setattr(gender_proxy, "manifest_path", lambda *_: locations["manifest"])
    monkeypatch.setattr(gender_proxy, "holdout_ids_path", lambda: locations["holdout"])
    monkeypatch.setattr(gender_proxy, "gender_proxy_path", lambda: locations["out"])

    gender_proxy.run()

    result = pl.read_parquet(locations["out"])
    assert result["Attribute"].to_list() == ["GenderProxy"]
    assert result["AUC"][0] < NO_SIGNAL_MAX_AUC
    assert result["N"][0] == ROW_COUNT - int(is_holdout.sum())
