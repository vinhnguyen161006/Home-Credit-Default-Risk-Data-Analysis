"""Loaders for the five YAML configuration files.

Configuration is data, not code. Thresholds, aggregation lists, hyperparameters and cost
assumptions live in configs/*.yml so they change without touching a module, and so a run
can record which values produced it.

Every loader validates at load time and never falls back to a default for a missing key.
Each accepts an optional path so a test can load a modified copy of the real file.
"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import Final

from hcr.config.models import (
    CostConfig,
    DashboardConfig,
    DataContract,
    FeatureSpec,
    ModelConfig,
    ScoreBandConfig,
    ScorecardConfig,
    SilverRules,
)
from hcr.config.rules import (
    parse_acceptance,
    parse_baselines,
    parse_employment_sentinel,
    parse_history_sentinels,
    parse_outlier_flags,
    parse_table_contract,
    validate_aggregation_functions,
    validate_cost_fractions,
    validate_model_rules,
    validate_prefixes,
    validate_source_entry,
    validate_split_policy,
    validate_threshold_grid,
)
from hcr.config.values import (
    ConfigError,
    load_yaml,
    parse_nested_field,
    parse_string_mapping,
    require_int,
    require_keys,
    require_list,
    require_mapping,
    require_number,
    require_section,
    require_string,
    require_string_tuple,
    strip_annotations,
)
from hcr.paths import configs_dir

RANDOM_SEED_KEY: Final = "random_seed"

DATA_CONTRACT_FILENAME: Final = "data_contract.yml"
SILVER_RULES_FILENAME: Final = "silver_rules.yml"
FEATURES_FILENAME: Final = "features.yml"
MODEL_FILENAME: Final = "model.yml"
COST_FILENAME: Final = "cost.yml"
DASHBOARD_FILENAME: Final = "dashboard.yml"

EXPECTED_TABLES: Final = (
    "application_train",
    "application_test",
    "bureau",
    "bureau_balance",
    "previous_application",
    "pos_cash_balance",
    "installments_payments",
    "credit_card_balance",
)

SILVER_RULES_KEYS: Final = (
    "employment_sentinel",
    "missing_value_codes",
    "days_columns_sign",
    "derived_columns",
    "missingness_flags",
    "history_presence_flags",
    "outlier_flags",
    "unknown_category",
    "days_sentinel_in_history",
)

FEATURE_SPEC_KEYS: Final = (
    "windows_months",
    "windowed_aggregations",
    "rollup_aggregations",
    "windowed_rollup_aggregations",
    "application_ratios",
    "sources",
    "configurations",
    "selection",
)

MANDATORY_APPLICATION_RATIOS: Final = (
    "CREDIT_INCOME_RATIO",
    "ANNUITY_INCOME_RATIO",
    "CREDIT_GOODS_RATIO",
    "CREDIT_ANNUITY_RATIO",
    "EMPLOYED_BIRTH_RATIO",
    "INCOME_PER_FAMILY_MEMBER",
)

MODEL_CONFIG_KEYS: Final = (
    RANDOM_SEED_KEY,
    "split",
    "cross_validation",
    "class_imbalance",
    "baselines",
    "lightgbm",
    "calibration",
    "acceptance",
    "fairness",
    "mlflow",
)

COST_FRACTION_KEYS: Final = ("profit_margin", "loss_given_default")
THRESHOLD_GRID_KEYS: Final = ("min", "max", "step")
EXPECTED_SCORE_BANDS: Final = ("A", "B", "C", "D", "E")


def load_data_contract(path: Path | None = None) -> DataContract:
    """Load and validate configs/data_contract.yml.

    Args:
        path: Override for the file location, used by tests.

    Raises:
        ConfigError: If a key is missing, a value has the wrong type, or one of
            the eight source tables is not declared.
    """
    source = _resolve_config_path(path, DATA_CONTRACT_FILENAME)
    data = load_yaml(source)
    require_keys(data, ("tables", "expected_coverage", "target"), source)

    tables_section = require_mapping(data["tables"], "tables", source)
    require_keys(tables_section, EXPECTED_TABLES, source)
    coverage_section = strip_annotations(
        require_mapping(data["expected_coverage"], "expected_coverage", source)
    )
    target_section = require_section(data, "target", ("positive_rate",), source)

    return DataContract(
        tables={
            name: parse_table_contract(name, entry, source)
            for name, entry in tables_section.items()
        },
        expected_coverage={
            key: require_int(value, f"expected_coverage.{key}", source)
            for key, value in coverage_section.items()
        },
        target_positive_rate=require_number(
            target_section["positive_rate"], "target.positive_rate", source
        ),
    )


def load_silver_rules(path: Path | None = None) -> SilverRules:
    """Load and validate configs/silver_rules.yml.

    Args:
        path: Override for the file location, used by tests.

    Raises:
        ConfigError: If a key is missing or the sentinel declaration is wrong.
    """
    source = _resolve_config_path(path, SILVER_RULES_FILENAME)
    data = load_yaml(source)
    require_keys(data, SILVER_RULES_KEYS, source)
    missing_codes = require_section(data, "missing_value_codes", ("codes",), source)
    days_section = require_section(
        data, "days_columns_sign", ("columns", "forward_looking_columns"), source
    )
    unknown = require_section(
        data, "unknown_category", ("label", "xna_to_unknown", "null_to_unknown"), source
    )
    history_sentinels = require_mapping(
        data["days_sentinel_in_history"], "days_sentinel_in_history", source
    )

    return SilverRules(
        employment_sentinel=parse_employment_sentinel(data["employment_sentinel"], source),
        missing_value_codes=require_string_tuple(
            missing_codes["codes"], "missing_value_codes.codes", source
        ),
        days_columns=require_string_tuple(
            days_section["columns"], "days_columns_sign.columns", source
        ),
        forward_looking_days_columns=require_string_tuple(
            days_section["forward_looking_columns"],
            "days_columns_sign.forward_looking_columns",
            source,
        ),
        history_sentinel_columns=parse_history_sentinels(history_sentinels, source),
        history_sentinel_flag_template=require_string(
            history_sentinels["flag_template"], "days_sentinel_in_history.flag_template", source
        ),
        derived_columns=parse_nested_field(
            data["derived_columns"], "derived_columns", "expression", source
        ),
        missingness_flags=parse_string_mapping(
            data["missingness_flags"], "missingness_flags", source
        ),
        history_presence_flags=parse_string_mapping(
            data["history_presence_flags"], "history_presence_flags", source
        ),
        outlier_flags=parse_outlier_flags(data["outlier_flags"], source),
        unknown_label=require_string(unknown["label"], "unknown_category.label", source),
        xna_to_unknown_columns=require_string_tuple(
            unknown["xna_to_unknown"], "unknown_category.xna_to_unknown", source
        ),
        null_to_unknown_columns=require_string_tuple(
            unknown["null_to_unknown"], "unknown_category.null_to_unknown", source
        ),
    )


def load_feature_spec(path: Path | None = None) -> FeatureSpec:
    """Load and validate configs/features.yml.

    Args:
        path: Override for the file location, used by tests.

    Raises:
        ConfigError: If a mandatory ratio is missing, a prefix is outside the
            fixed set or repeated, a rolled-up source has no parent to fold
            through, or an aggregation is declared twice for one column.
    """
    source = _resolve_config_path(path, FEATURES_FILENAME)
    data = load_yaml(source)
    require_keys(data, FEATURE_SPEC_KEYS, source)

    ratios_section = require_section(data, "application_ratios", ("prefix", "ratios"), source)
    ratios = parse_string_mapping(ratios_section["ratios"], "application_ratios.ratios", source)
    require_keys(ratios, MANDATORY_APPLICATION_RATIOS, source)

    sources = {
        name: require_mapping(entry, f"sources.{name}", source)
        for name, entry in require_mapping(data["sources"], "sources", source).items()
    }
    validate_prefixes(ratios_section["prefix"], sources, source)
    for name, entry in sources.items():
        validate_source_entry(name, entry, source)

    for field in (
        "windowed_aggregations",
        "rollup_aggregations",
        "windowed_rollup_aggregations",
    ):
        validate_aggregation_functions(
            require_string_tuple(data[field], field, source), field, source
        )

    configurations = strip_annotations(
        require_mapping(data["configurations"], "configurations", source)
    )
    return FeatureSpec(
        windows_months=tuple(
            require_int(window, "windows_months", source)
            for window in require_list(data["windows_months"], "windows_months", source)
        ),
        windowed_aggregations=require_string_tuple(
            data["windowed_aggregations"], "windowed_aggregations", source
        ),
        rollup_aggregations=require_string_tuple(
            data["rollup_aggregations"], "rollup_aggregations", source
        ),
        windowed_rollup_aggregations=require_string_tuple(
            data["windowed_rollup_aggregations"], "windowed_rollup_aggregations", source
        ),
        application_ratios=ratios,
        sources=sources,
        configurations={
            name: require_mapping(entry, f"configurations.{name}", source)
            for name, entry in configurations.items()
        },
        selection=strip_annotations(require_mapping(data["selection"], "selection", source)),
    )


def load_model_config(path: Path | None = None) -> ModelConfig:
    """Load and validate configs/model.yml.

    Beyond key presence, this asserts the two rules a silent edit could relax:
    synthetic oversampling stays forbidden and validation stays non-temporal.

    Args:
        path: Override for the file location, used by tests.

    Raises:
        ConfigError: If a key is missing, a bound is out of order, or either
            rule above is relaxed.
    """
    source = _resolve_config_path(path, MODEL_FILENAME)
    data = load_yaml(source)
    require_keys(data, MODEL_CONFIG_KEYS, source)

    split = require_section(data, "split", ("holdout_fraction", "target_rate_tolerance_pp"), source)
    cross_validation = require_section(data, "cross_validation", ("n_splits", "time_based"), source)
    holdout_fraction = require_number(split["holdout_fraction"], "split.holdout_fraction", source)
    n_splits = require_int(cross_validation["n_splits"], "cross_validation.n_splits", source)
    validate_split_policy(holdout_fraction, n_splits, source)
    validate_model_rules(data["class_imbalance"], cross_validation, source)
    calibration = require_section(data, "calibration", ("method", "reliability_bins"), source)
    scorecard_section = require_section(
        data,
        "scorecard",
        ("anchor_score", "anchor_odds", "points_to_double_odds", "bands"),
        source,
    )
    reliability_bins = require_int(
        calibration["reliability_bins"], "calibration.reliability_bins", source
    )
    if reliability_bins < 2:
        raise ConfigError(f"{source}: calibration.reliability_bins must be at least 2")

    score_bands: list[ScoreBandConfig] = []
    for index, value in enumerate(
        require_list(scorecard_section["bands"], "scorecard.bands", source)
    ):
        band = require_mapping(value, f"scorecard.bands[{index}]", source)
        require_keys(band, ("label", "min_score"), source)
        raw_min_score = band["min_score"]
        score_bands.append(
            ScoreBandConfig(
                label=require_string(band["label"], f"scorecard.bands[{index}].label", source),
                min_score=(
                    None
                    if raw_min_score is None
                    else require_int(
                        raw_min_score,
                        f"scorecard.bands[{index}].min_score",
                        source,
                    )
                ),
            )
        )
    if tuple(band.label for band in score_bands) != EXPECTED_SCORE_BANDS:
        raise ConfigError(f"{source}: scorecard bands must be ordered as {EXPECTED_SCORE_BANDS}")
    if score_bands[-1].min_score is not None:
        raise ConfigError(f"{source}: the final scorecard band must have no lower bound")
    configured_lower_bounds: list[int] = []
    for score_band in score_bands[:-1]:
        if score_band.min_score is None:
            raise ConfigError(f"{source}: every scorecard band must have a lower bound")
        configured_lower_bounds.append(score_band.min_score)
    if any(left <= right for left, right in pairwise(configured_lower_bounds)):
        raise ConfigError(f"{source}: scorecard band lower bounds must descend")
    anchor_odds = require_number(scorecard_section["anchor_odds"], "scorecard.anchor_odds", source)
    points_to_double_odds = require_int(
        scorecard_section["points_to_double_odds"],
        "scorecard.points_to_double_odds",
        source,
    )
    if anchor_odds <= 0 or points_to_double_odds <= 0:
        raise ConfigError(f"{source}: scorecard odds and points must be greater than zero")

    return ModelConfig(
        random_seed=require_int(data[RANDOM_SEED_KEY], RANDOM_SEED_KEY, source),
        holdout_fraction=holdout_fraction,
        target_rate_tolerance_pp=require_number(
            split["target_rate_tolerance_pp"], "split.target_rate_tolerance_pp", source
        ),
        n_splits=n_splits,
        lightgbm_params=strip_annotations(require_mapping(data["lightgbm"], "lightgbm", source)),
        calibration_method=require_string(calibration["method"], "calibration.method", source),
        reliability_bins=reliability_bins,
        scorecard=ScorecardConfig(
            anchor_score=require_int(
                scorecard_section["anchor_score"], "scorecard.anchor_score", source
            ),
            anchor_odds=anchor_odds,
            points_to_double_odds=points_to_double_odds,
            bands=tuple(score_bands),
        ),
        acceptance=parse_acceptance(data["acceptance"], source),
        fairness_attributes=require_string_tuple(
            require_section(data, "fairness", ("attributes",), source)["attributes"],
            "fairness.attributes",
            source,
        ),
        baselines=parse_baselines(data["baselines"], source),
        mlflow_experiment_name=require_string(
            require_section(data, "mlflow", ("experiment_name",), source)["experiment_name"],
            "mlflow.experiment_name",
            source,
        ),
    )


def load_cost_config(path: Path | None = None) -> CostConfig:
    """Load and validate configs/cost.yml.

    Args:
        path: Override for the file location, used by tests.

    Raises:
        ConfigError: If a key is missing, a fraction is out of range, or the
            threshold grid is unordered or has a non-positive step.
    """
    source = _resolve_config_path(path, COST_FILENAME)
    data = load_yaml(source)
    require_keys(data, (*COST_FRACTION_KEYS, "threshold_search", "reporting"), source)

    fractions = {key: require_number(data[key], key, source) for key in COST_FRACTION_KEYS}
    validate_cost_fractions(fractions, source)
    search = require_section(data, "threshold_search", THRESHOLD_GRID_KEYS, source)
    threshold_grid = {
        key: require_number(search[key], f"threshold_search.{key}", source)
        for key in THRESHOLD_GRID_KEYS
    }
    validate_threshold_grid(threshold_grid, source)
    reporting = require_section(data, "reporting", ("decile_count",), source)

    return CostConfig(
        profit_margin=fractions["profit_margin"],
        loss_given_default=fractions["loss_given_default"],
        threshold_grid=threshold_grid,
        decile_count=require_int(reporting["decile_count"], "reporting.decile_count", source),
    )


def load_dashboard_config(path: Path | None = None) -> DashboardConfig:
    """Load and validate configs/dashboard.yml.

    Args:
        path: Override for the file location, used by tests.

    Raises:
        ConfigError: If a key is missing, a count is not positive, or the variable list
            is empty.
    """
    source = _resolve_config_path(path, DASHBOARD_FILENAME)
    data = load_yaml(source)
    require_keys(data, ("income_type", "information_value"), source)
    income_type = require_section(data, "income_type", ("min_applications", "other_label"), source)
    information_value = require_section(
        data, "information_value", ("quantile_bins", "woe_smoothing", "features"), source
    )
    min_applications = require_int(
        income_type["min_applications"], "income_type.min_applications", source
    )
    quantile_bins = require_int(
        information_value["quantile_bins"], "information_value.quantile_bins", source
    )
    features = require_string_tuple(
        information_value["features"], "information_value.features", source
    )
    smoothing = require_number(
        information_value["woe_smoothing"], "information_value.woe_smoothing", source
    )
    if min(min_applications, quantile_bins) < 1 or smoothing <= 0 or not features:
        raise ConfigError(
            f"{source.name}: counts must be positive, smoothing above zero, features non-empty"
        )
    return DashboardConfig(
        min_income_type_applications=min_applications,
        other_income_type_label=require_string(
            income_type["other_label"], "income_type.other_label", source
        ),
        iv_features=features,
        iv_quantile_bins=quantile_bins,
        woe_smoothing=smoothing,
    )


def random_seed() -> int:
    """Return the one seed governing every stochastic step.

    Passed explicitly into each function that needs it. Never applied through a
    global call such as np.random.seed, which hides where randomness enters.
    """
    return load_model_config().random_seed


def _resolve_config_path(path: Path | None, filename: str) -> Path:
    return path if path is not None else configs_dir() / filename
