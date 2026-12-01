import json
from types import SimpleNamespace

import polars as pl
import pytest

from hcr.features import select


def test_find_all_null_columns_excludes_metadata_and_logs_source(caplog) -> None:
    frame = pl.DataFrame(
        {
            "SK_ID_CURR": [1, 2],
            "TARGET": [0, 1],
            "BURO_AMT_CREDIT_SUM_MEAN": [None, None],
        }
    )

    dropped = select.find_all_null_columns(frame)

    assert dropped == ("BURO_AMT_CREDIT_SUM_MEAN",)
    assert "source table bureau" in caplog.text


def test_find_constant_columns_keeps_missingness_without_a_flag() -> None:
    frame = pl.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3],
            "TARGET": [0, 1, 0],
            "constant": [4, 4, 4],
            "constant_with_flag": [8, None, 8],
            "FLAG_MISSING_constant_with_flag": [0, 1, 0],
            "constant_with_unrepresented_missingness": [6, None, 6],
        }
    )

    assert select.find_constant_columns(frame) == ("constant", "constant_with_flag")


def test_find_high_null_columns_uses_strict_ceiling() -> None:
    rows = 100
    frame = pl.DataFrame(
        {
            "SK_ID_CURR": range(rows),
            "TARGET": [0, 1] * (rows // 2),
            "above_ceiling": [None] * 96 + list(range(4)),
            "at_ceiling": [None] * 95 + list(range(5)),
            "EXT_SOURCE_1": [None] * 56 + list(range(44)),
            "OWN_CAR_AGE": [None] * 66 + list(range(34)),
        }
    )

    assert select.find_high_null_columns(frame, max_fraction=0.95) == ("above_ceiling",)


def test_find_correlated_pairs_prefers_fewer_nulls_before_shorter_name() -> None:
    values = list(range(100))
    frame = pl.DataFrame(
        {
            "long_feature": values,
            "x": [None, *values[1:]],
        }
    )

    pairs = select.find_correlated_pairs(
        frame,
        max_absolute=0.98,
        sample_rows=100,
        seed=17,
    )

    assert pairs == (("long_feature", "x"),)


def test_find_correlated_pairs_excludes_identifier_and_target() -> None:
    values = list(range(100))
    frame = pl.DataFrame({"SK_ID_CURR": values, "TARGET": values})

    assert (
        select.find_correlated_pairs(
            frame,
            max_absolute=0.98,
            sample_rows=100,
            seed=17,
        )
        == ()
    )


def test_find_correlated_pairs_is_reproducible() -> None:
    values = list(range(100))
    frame = pl.DataFrame({"long_feature": values, "x": [value * 2 for value in values]})

    first = select.find_correlated_pairs(
        frame,
        max_absolute=0.98,
        sample_rows=25,
        seed=17,
    )
    second = select.find_correlated_pairs(
        frame,
        max_absolute=0.98,
        sample_rows=25,
        seed=17,
    )

    assert first == second == (("x", "long_feature"),)


def test_apply_selection_reports_each_drop_and_preserves_metadata() -> None:
    rows = 100
    frame = pl.DataFrame(
        {
            "SK_ID_CURR": range(rows),
            "TARGET": [0, 1] * (rows // 2),
            "all_null": [None] * rows,
            "constant": [3] * rows,
            "high_null": [None] * 96 + list(range(4)),
            "constant_with_missingness": [4, None] * (rows // 2),
            "left": list(range(rows)),
            "right": [value * 2 for value in range(rows)],
        }
    )

    selected, report = select.apply_selection(
        frame,
        seed=17,
        correlation_sample_rows=rows,
    )

    assert selected.columns == [
        "SK_ID_CURR",
        "TARGET",
        "constant_with_missingness",
        "left",
    ]
    assert report.dropped_all_null == ("all_null",)
    assert report.dropped_constant == ("constant",)
    assert report.dropped_high_null == ("high_null",)
    assert report.dropped_correlated == (("left", "right"),)
    assert report.kept_count == 4


@pytest.mark.parametrize("legacy_manifest", (False, True))
def test_run_writes_a_new_matrix_and_selection_provenance(
    tmp_path,
    monkeypatch,
    legacy_manifest: bool,
) -> None:
    source_matrix = tmp_path / "source.parquet"
    source_manifest = tmp_path / "source.manifest.json"
    destination_matrix = tmp_path / "selected.parquet"
    destination_manifest = tmp_path / "selected.manifest.json"
    source = pl.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3],
            "constant": [5, 5, 5],
            "feature": [1, 2, 3],
        }
    )
    source.write_parquet(source_matrix)
    manifest_data = {
        "column_count": 3,
        "columns": [{"name": column} for column in source.columns],
    }
    if legacy_manifest:
        manifest_data = {
            "columns": source.columns,
            "provenance": [
                {
                    "aggregation": "source",
                    "column": column,
                    "source_column": column,
                    "source_table": "application_train",
                }
                for column in source.columns
            ],
        }
    source_manifest.write_text(json.dumps(manifest_data), encoding="utf-8")
    monkeypatch.setattr(select, "features_path", lambda version, configuration: source_matrix)
    monkeypatch.setattr(select, "manifest_path", lambda version, configuration: source_manifest)
    monkeypatch.setattr(
        select,
        "selected_features_path",
        lambda version, configuration: destination_matrix,
    )
    monkeypatch.setattr(
        select,
        "selected_manifest_path",
        lambda version, configuration: destination_manifest,
    )
    monkeypatch.setattr(select, "random_seed", lambda: 17)
    monkeypatch.setattr(
        select,
        "load_feature_spec",
        lambda: SimpleNamespace(
            selection={
                "max_null_fraction": 0.95,
                "drop_constant_columns": True,
                "max_absolute_correlation": 0.98,
                "correlation_sample_rows": 50_000,
            }
        ),
    )

    report = select.run()

    selected = pl.read_parquet(destination_matrix)
    manifest = json.loads(destination_manifest.read_text(encoding="utf-8"))
    assert source.columns == ["SK_ID_CURR", "constant", "feature"]
    assert selected.columns == ["SK_ID_CURR", "feature"]
    assert destination_matrix != source_matrix
    assert report.dropped_constant == ("constant",)
    assert manifest["column_count"] == 2
    assert [column["name"] for column in manifest["columns"]] == [
        "SK_ID_CURR",
        "feature",
    ]
    assert manifest["selection"]["source_matrix"] == source_matrix.name
    assert manifest["selection"]["dropped_constant"] == ["constant"]
    assert manifest["selection"]["criteria"]["max_null_fraction"] == 0.95
