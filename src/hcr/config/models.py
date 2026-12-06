"""Typed, immutable views of the five YAML configuration files.

Frozen so a step cannot mutate a threshold another step relies on, and typed so a
consumer never indexes a raw dictionary by a string it might misspell.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TableContract:
    """Expected shape of one raw source table.

    Attributes:
        file: Path of the CSV relative to the raw directory.
        rows: Exact row count the step 2 gate asserts.
        columns: Exact column count the step 2 gate asserts.
        primary_key: Columns that must be jointly unique, or None for an event
            table such as installments_payments which has no natural key.
        required_columns: Columns whose absence stops the pipeline.
        forbidden_columns: Columns whose presence stops the pipeline, used to
            assert application_test carries no TARGET.
        dtypes: Expected dtype of every column in the file. Together with
            required_columns it names every column the step 2 gate demands,
            so a renamed column cannot hide behind an unchanged column count.
    """

    file: str
    rows: int
    columns: int
    primary_key: tuple[str, ...] | None
    required_columns: tuple[str, ...]
    forbidden_columns: tuple[str, ...]
    dtypes: dict[str, str]


@dataclass(frozen=True)
class DataContract:
    """Parsed configs/data_contract.yml.

    Attributes:
        tables: Contract per logical table name.
        expected_coverage: Known coverage gaps, reported as warnings rather than
            stops because they describe the data and are not defects. Keys are
            bureau_rows_total, bureau_rows_with_balance, train_customers_total
            and train_customers_with_bureau_history.
        target_positive_rate: Published positive rate, 0.0807.
    """

    tables: dict[str, TableContract]
    expected_coverage: dict[str, int]
    target_positive_rate: float


@dataclass(frozen=True)
class OutlierFlag:
    """A flag marking values above an upper quantile while keeping every value.

    Attributes:
        upper_quantile: Quantile above which a value counts as an outlier.
        flag: Name of the emitted 0/1 column.
    """

    upper_quantile: float
    flag: str


@dataclass(frozen=True)
class SilverRules:
    """Parsed configs/silver_rules.yml.

    Attributes:
        employment_sentinel: The 365243 code, its column and the flag it emits.
        missing_value_codes: Strings acting as nulls in the history tables.
        days_columns: Columns the step 3 gate asserts are at most zero.
        forward_looking_days_columns: Columns exempt from that assertion because
            they hold dates that legitimately fall after the application.
        history_sentinel_columns: Table to the DAYS_* columns carrying the same
            365243 code as DAYS_EMPLOYED.
        history_sentinel_flag_template: Name pattern of the flag each of those
            columns emits, with a column placeholder.
        derived_columns: Name to expression for AGE_YEARS and EMPLOYMENT_YEARS.
        missingness_flags: Column to the presence flag it gets.
        history_presence_flags: Source table to its no-history flag.
        outlier_flags: Column to the quantile flag it gets; values are never
            capped and rows are never dropped.
        unknown_label: Label that replaces XNA gender and null categorical values.
        xna_to_unknown_columns: Columns whose XNA becomes the unknown label.
        null_to_unknown_columns: Columns whose null becomes the unknown label,
            applied after the missingness flags are computed.
    """

    employment_sentinel: dict[str, Any]
    missing_value_codes: tuple[str, ...]
    days_columns: tuple[str, ...]
    forward_looking_days_columns: tuple[str, ...]
    history_sentinel_columns: dict[str, tuple[str, ...]]
    history_sentinel_flag_template: str
    derived_columns: dict[str, str]
    missingness_flags: dict[str, str]
    history_presence_flags: dict[str, str]
    outlier_flags: dict[str, OutlierFlag]
    unknown_label: str
    xna_to_unknown_columns: tuple[str, ...]
    null_to_unknown_columns: tuple[str, ...]


@dataclass(frozen=True)
class FeatureSpec:
    """Parsed configs/features.yml.

    Attributes:
        windows_months: The 3, 6, 12 and 24 month windows.
        windowed_aggregations: Functions allowed inside a window, intersected with
            the functions declared per column.
        rollup_aggregations: Functions applied to each whole-history stage one
            column when folding to customer grain.
        windowed_rollup_aggregations: Functions applied to each windowed stage one
            column when folding to customer grain.
        application_ratios: Ratio name to expression, all six mandatory.
        sources: Per-source aggregation declaration driving SQL generation.
        configurations: The full and no_ext_source variants.
        selection: Post-generation filter criteria, fixed before any result is
            seen and never tuned against AUC.
    """

    windows_months: tuple[int, ...]
    windowed_aggregations: tuple[str, ...]
    rollup_aggregations: tuple[str, ...]
    windowed_rollup_aggregations: tuple[str, ...]
    application_ratios: dict[str, str]
    sources: dict[str, dict[str, Any]]
    configurations: dict[str, dict[str, Any]]
    selection: dict[str, Any]


@dataclass(frozen=True)
class BaselineConfig:
    """Parsed baselines section of configs/model.yml.

    Attributes:
        expected_auc: Reference AUC per baseline name, used to flag a sequence step
            that lands far from what the literature and the data predict.
        ext_source_features: The third-party score columns the EXT_SOURCE-only
            baseline uses.
        auc_tolerance: Allowed gap between a baseline and its expected AUC before a
            warning is logged.
    """

    expected_auc: dict[str, float]
    ext_source_features: tuple[str, ...]
    auc_tolerance: float


@dataclass(frozen=True)
class ModelConfig:
    """Parsed configs/model.yml.

    Attributes:
        random_seed: The one seed governing split, folds and model.
        holdout_fraction: 0.20.
        target_rate_tolerance_pp: Allowed positive-rate drift between train and
            holdout, in percentage points.
        n_splits: 5.
        lightgbm_params: Hyperparameters passed straight to the estimator.
        calibration_method: "isotonic".
        reliability_bins: Number of equal-population reliability bins.
        scorecard: Score transform anchors and ordered risk-band lower bounds.
        acceptance: The AUC bounds, including the 0.85 leakage alarm and the
            0.95 univariate ceiling.
        fairness_attributes: CODE_GENDER and AGE_BAND.
        baselines: Expected AUCs and feature list of the mandatory baselines.
        mlflow_experiment_name: Experiment every run is logged under.
    """

    random_seed: int
    holdout_fraction: float
    target_rate_tolerance_pp: float
    n_splits: int
    lightgbm_params: dict[str, Any]
    calibration_method: str
    reliability_bins: int
    scorecard: ScorecardConfig
    acceptance: dict[str, float]
    fairness_attributes: tuple[str, ...]
    baselines: BaselineConfig
    mlflow_experiment_name: str


@dataclass(frozen=True)
class ScoreBandConfig:
    """Configured lower score bound and label for one risk band."""

    label: str
    min_score: int | None


@dataclass(frozen=True)
class ScorecardConfig:
    """Parsed score transformation anchors and ordered band definitions."""

    anchor_score: int
    anchor_odds: float
    points_to_double_odds: int
    bands: tuple[ScoreBandConfig, ...]


@dataclass(frozen=True)
class CostConfig:
    """Parsed configs/cost.yml.

    These values are assumptions, not measurements. Every report that uses them
    states so, because the published label threshold is unknown and the
    calibrated probability is therefore not a Basel PD.

    Attributes:
        profit_margin: Revenue lost per wrongly rejected applicant, as a
            fraction of AMT_CREDIT.
        loss_given_default: Loss per wrongly approved applicant, as a fraction
            of AMT_CREDIT.
        threshold_grid: Minimum, maximum and step of the threshold search.
        decile_count: 10.
    """

    profit_margin: float
    loss_given_default: float
    threshold_grid: dict[str, float]
    decile_count: int


@dataclass(frozen=True)
class DashboardConfig:
    """Parsed configs/dashboard.yml.

    Attributes:
        min_income_type_applications: Income types below this application count merge
            into one group.
        other_income_type_label: Name of that merged group.
        iv_features: Variables scored for information value, fixed before any result.
        iv_quantile_bins: Maximum number of quantile bins for a numeric variable.
        woe_smoothing: Constant added to the good and bad counts of every bin.
    """

    min_income_type_applications: int
    other_income_type_label: str
    iv_features: tuple[str, ...]
    iv_quantile_bins: int
    woe_smoothing: float
