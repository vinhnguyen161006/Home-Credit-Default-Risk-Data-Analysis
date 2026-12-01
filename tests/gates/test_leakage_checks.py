import polars as pl
import pytest

from hcr.quality import leakage_checks
from hcr.quality.leakage_checks import (
    LeakageSuspicionError,
    UnivariateScore,
    run_univariate_gate,
    score_column_univariate,
)


def test_univariate_auc_detects_both_feature_directions() -> None:
    labels = pl.Series("TARGET", [0] * 100 + [1] * 100)
    aligned = pl.Series("aligned", [0] * 100 + [1] * 100)
    inverted = pl.Series("inverted", [1] * 100 + [0] * 100)

    assert score_column_univariate(aligned, labels) == 1.0
    assert score_column_univariate(inverted, labels) == 1.0


def test_univariate_auc_drops_nulls_without_imputation() -> None:
    labels = pl.Series("TARGET", [0] * 100 + [1] * 100 + [0] * 100 + [1] * 100)
    values = pl.Series("leaking_feature", [0] * 100 + [1] * 100 + [None] * 200)

    assert score_column_univariate(values, labels) == 1.0


def test_univariate_auc_is_neutral_for_too_few_rows() -> None:
    labels = pl.Series("TARGET", [0] * 15 + [1] * 15)
    values = pl.Series("small_feature", [0] * 15 + [1] * 15)

    assert score_column_univariate(values, labels) == 0.5


def test_univariate_auc_rejects_misaligned_labels() -> None:
    values = pl.Series("feature", [0, 1])
    labels = pl.Series("TARGET", [0])

    with pytest.raises(ValueError, match="feature values but"):
        score_column_univariate(values, labels)


def test_univariate_auc_rejects_infinite_values() -> None:
    values = pl.Series("feature", [0.0] * 100 + [float("inf")] + [1.0] * 100)
    labels = pl.Series("TARGET", [0] * 100 + [1] * 101)

    with pytest.raises(ValueError, match="contain infinity"):
        score_column_univariate(values, labels)


def test_univariate_gate_reports_every_suspicious_feature() -> None:
    labels = pl.Series("TARGET", [0] * 100 + [1] * 100)
    frame = pl.DataFrame(
        {
            "SK_ID_CURR": range(200),
            "TARGET": labels,
            "leak_a": [0] * 100 + [1] * 100,
            "leak_b": [1] * 100 + [0] * 100,
        }
    )

    with pytest.raises(LeakageSuspicionError) as error:
        run_univariate_gate(frame, labels)

    assert "leak_a" in str(error.value)
    assert "leak_b" in str(error.value)
    assert "SK_ID_CURR" not in str(error.value)
    assert "TARGET" not in str(error.value)
    assert {score.column for score in error.value.scores if score.suspicious} == {
        "leak_a",
        "leak_b",
    }


def test_univariate_gate_reports_unscored_categorical_features() -> None:
    labels = pl.Series("TARGET", [0] * 100 + [1] * 100)
    frame = pl.DataFrame(
        {
            "numeric_feature": [1] * 200,
            "category_feature": ["low"] * 100 + ["high"] * 100,
        }
    )

    scores = run_univariate_gate(frame, labels)
    categorical_score = next(score for score in scores if score.column == "category_feature")

    assert not categorical_score.scored
    assert categorical_score.auc == 0.5
    assert categorical_score.skip_reason is not None


def test_run_excludes_holdout_labels_and_writes_the_score_report(tmp_path, monkeypatch) -> None:
    feature_path = tmp_path / "features.parquet"
    application_path = tmp_path / "applications.parquet"
    pl.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3, 4, 5],
            "feature": [0, 1, 2, 3, 100],
        }
    ).write_parquet(feature_path)
    pl.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3, 4, 5],
            "TARGET": [0, 1, 0, 1, 0],
        }
    ).write_parquet(application_path)
    monkeypatch.setattr(leakage_checks, "FEATURE_VERSION", "test")
    monkeypatch.setattr(leakage_checks, "MIN_UNIVARIATE_ROWS", 2)
    monkeypatch.setattr(leakage_checks, "EXPECTED_TOTAL_APPLICATIONS", 5)
    monkeypatch.setattr(leakage_checks, "EXPECTED_HOLDOUT_ROWS", 1)
    monkeypatch.setattr(
        leakage_checks,
        "selected_features_path",
        lambda version, configuration: feature_path,
    )
    monkeypatch.setattr(leakage_checks, "holdout_ids_path", lambda: tmp_path / "holdout.parquet")
    monkeypatch.setattr(
        leakage_checks,
        "load_holdout_ids",
        lambda source: pl.Series("SK_ID_CURR", [5]),
    )
    monkeypatch.setattr(leakage_checks, "silver_path", lambda table: application_path)
    monkeypatch.setattr(leakage_checks, "project_root", lambda: tmp_path)

    scores = leakage_checks.run()
    report_path = tmp_path / "reports" / "univariate_auc_full.csv"

    assert scores[0].auc == 0.75
    assert pl.read_csv(report_path).get_column("auc").item() == 0.75


def test_main_checks_both_configurations_after_a_suspicion(monkeypatch) -> None:
    calls: list[str] = []
    suspicious_score = UnivariateScore(
        column="leaking_feature",
        auc=0.99,
        null_fraction=0.0,
        suspicious=True,
    )

    def run_configuration(configuration: str) -> tuple[UnivariateScore, ...]:
        calls.append(configuration)
        if configuration == "full":
            raise LeakageSuspicionError((suspicious_score,))
        return ()

    monkeypatch.setattr(leakage_checks, "run", run_configuration)

    with pytest.raises(SystemExit) as error:
        leakage_checks.main()

    assert error.value.code == 1
    assert calls == list(leakage_checks.CONFIGURATIONS)


def test_score_report_handles_late_optional_text_values(tmp_path) -> None:
    numeric_scores = tuple(
        UnivariateScore(
            column=f"feature_{index}",
            auc=0.5,
            null_fraction=0.0,
            suspicious=False,
        )
        for index in range(101)
    )
    categorical_score = UnivariateScore(
        column="unsupported_category",
        auc=0.5,
        null_fraction=0.0,
        suspicious=False,
        scored=False,
        skip_reason="Unsupported univariate AUC dtype: String",
    )
    report_path = tmp_path / "univariate_auc.csv"

    leakage_checks._write_score_report((*numeric_scores, categorical_score), report_path)

    report = pl.read_csv(report_path)
    assert report.height == 102
    assert (
        report.filter(pl.col("column") == "unsupported_category").get_column("skip_reason").item()
        == "Unsupported univariate AUC dtype: String"
    )
