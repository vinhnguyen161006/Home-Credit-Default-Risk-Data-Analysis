"""Typed access to the YAML configuration files and the environment.

The package is split by responsibility: constants names the identifiers shared across
steps, values reads YAML and checks types, models holds
the frozen dataclasses, rules holds the business rules a config must satisfy, loaders
reads each of the six files, and environment reads connection details. Callers import
from hcr.config and never from a submodule, so the split stays an internal detail.
"""

from hcr.config.constants import (
    APPLICATION_TABLE,
    FEATURE_CONFIGURATION,
    FEATURE_VERSION,
    FIRST_STAGE,
    FLAGS_TABLE,
    ID_COLUMN,
    LABEL_COLUMN,
)
from hcr.config.environment import (
    DEFAULT_MLFLOW_URI,
    ENV_MLFLOW_EXPERIMENT,
    ENV_MLFLOW_URI,
    ENV_MSSQL_DATABASE,
    ENV_MSSQL_HOST,
    ENV_MSSQL_PASSWORD,
    ENV_MSSQL_PORT,
    ENV_MSSQL_TRUSTED_CONNECTION,
    mlflow_experiment_name,
    mlflow_tracking_uri,
    mssql_connection_string,
    mssql_database_name,
)
from hcr.config.expected import EXPECTED_APPLICATION_ROWS, EXPECTED_HOLDOUT_ROWS
from hcr.config.loaders import (
    EXPECTED_TABLES,
    RANDOM_SEED_KEY,
    load_cost_config,
    load_dashboard_config,
    load_data_contract,
    load_feature_spec,
    load_model_config,
    load_silver_rules,
    random_seed,
)
from hcr.config.models import (
    BaselineConfig,
    CostConfig,
    DashboardConfig,
    DataContract,
    FeatureSpec,
    ModelConfig,
    OutlierFlag,
    ScoreBandConfig,
    ScorecardConfig,
    SilverRules,
    TableContract,
)
from hcr.config.values import ConfigError, load_yaml, require_keys

__all__ = [
    "APPLICATION_TABLE",
    "DEFAULT_MLFLOW_URI",
    "ENV_MLFLOW_EXPERIMENT",
    "ENV_MLFLOW_URI",
    "ENV_MSSQL_DATABASE",
    "ENV_MSSQL_HOST",
    "ENV_MSSQL_PASSWORD",
    "ENV_MSSQL_PORT",
    "ENV_MSSQL_TRUSTED_CONNECTION",
    "EXPECTED_APPLICATION_ROWS",
    "EXPECTED_HOLDOUT_ROWS",
    "EXPECTED_TABLES",
    "FEATURE_CONFIGURATION",
    "FEATURE_VERSION",
    "FIRST_STAGE",
    "FLAGS_TABLE",
    "ID_COLUMN",
    "LABEL_COLUMN",
    "RANDOM_SEED_KEY",
    "BaselineConfig",
    "ConfigError",
    "CostConfig",
    "DashboardConfig",
    "DataContract",
    "FeatureSpec",
    "ModelConfig",
    "OutlierFlag",
    "ScoreBandConfig",
    "ScorecardConfig",
    "SilverRules",
    "TableContract",
    "load_cost_config",
    "load_dashboard_config",
    "load_data_contract",
    "load_feature_spec",
    "load_model_config",
    "load_silver_rules",
    "load_yaml",
    "mlflow_experiment_name",
    "mlflow_tracking_uri",
    "mssql_connection_string",
    "mssql_database_name",
    "random_seed",
    "require_keys",
]
