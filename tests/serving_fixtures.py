"""Shared builders for serving mart tests: small silver, feature and analysis sources."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import duckdb
import polars as pl

from hcr.config import DashboardConfig
from hcr.serving.build_star import FEATURE_COLUMNS, build_mart

FIRST_ID: Final = 100
FIXTURE_PD: Final = 0.1
FIXTURE_SCORE: Final = 663
FIXTURE_RISK_BAND_KEY: Final = 2
FIXTURE_MODEL_VERSION: Final = "v1_full"
FIXTURE_DECILE_KEY: Final = 4
OTHER_LABEL: Final = "Other"
MIN_INCOME_TYPE_ROWS: Final = 2
EXT_SOURCE_BAND_COUNT: Final = 10
THRESHOLD_ROW_COUNT: Final = 60


def make_config() -> DashboardConfig:
    return DashboardConfig(
        min_income_type_applications=MIN_INCOME_TYPE_ROWS,
        other_income_type_label=OTHER_LABEL,
        iv_features=("EXT_SOURCE_1",),
        iv_quantile_bins=10,
        woe_smoothing=0.5,
    )


def make_applications(row_count: int, overrides: dict[str, list[Any]]) -> pl.DataFrame:
    ids = [FIRST_ID + position for position in range(row_count)]
    columns: dict[str, list[Any]] = {
        "SK_ID_CURR": ids,
        "TARGET": [position % 2 for position in range(row_count)],
        "CODE_GENDER": ["F"] * row_count,
        "FLAG_OWN_CAR": ["Y"] * row_count,
        "FLAG_OWN_REALTY": ["N"] * row_count,
        "OCCUPATION_TYPE": ["Managers"] * row_count,
        "ORGANIZATION_TYPE": ["Business Entity Type 3"] * row_count,
        "NAME_EDUCATION_TYPE": ["Higher education"] * row_count,
        "NAME_CONTRACT_TYPE": ["Cash loans"] * row_count,
        "NAME_HOUSING_TYPE": ["House / apartment"] * row_count,
        "NAME_FAMILY_STATUS": ["Married"] * row_count,
        "NAME_INCOME_TYPE": ["Working"] * row_count,
        "AGE_YEARS": [30.0] * row_count,
        "AMT_INCOME_TOTAL": [100000.0] * row_count,
        "AMT_CREDIT": [200000.0] * row_count,
        "AMT_ANNUITY": [10000.0] * row_count,
        "AMT_GOODS_PRICE": [180000.0] * row_count,
        "EXT_SOURCE_1": [0.2 + 0.05 * position for position in range(row_count)],
        "EXT_SOURCE_2": [0.4] * row_count,
        "EXT_SOURCE_3": [0.6] * row_count,
        "REGION_RATING_CLIENT": [2] * row_count,
        "FLAG_NO_EMPLOYMENT": [0] * row_count,
        "EMPLOYMENT_YEARS": [5.0] * row_count,
        "FLAG_MISSING_EXT_SOURCE_1": [0] * row_count,
        "FLAG_MISSING_OWN_CAR_AGE": [1] * row_count,
        "CNT_CHILDREN": [0] * row_count,
        "CNT_FAM_MEMBERS": [2.0] * row_count,
        "DEF_30_CNT_SOCIAL_CIRCLE": [0.0] * row_count,
        "AMT_REQ_CREDIT_BUREAU_YEAR": [0.0] * row_count,
        "REG_REGION_NOT_LIVE_REGION": [0] * row_count,
        "REG_REGION_NOT_WORK_REGION": [0] * row_count,
        "LIVE_REGION_NOT_WORK_REGION": [0] * row_count,
        "REG_CITY_NOT_LIVE_CITY": [0] * row_count,
        "REG_CITY_NOT_WORK_CITY": [0] * row_count,
        "LIVE_CITY_NOT_WORK_CITY": [0] * row_count,
        "HOUR_APPR_PROCESS_START": [10] * row_count,
        "WEEKDAY_APPR_PROCESS_START": ["MONDAY"] * row_count,
    }
    columns.update(overrides)
    return pl.DataFrame(columns)


def make_features(row_count: int, overrides: dict[str, list[Any]]) -> pl.DataFrame:
    columns: dict[str, list[Any]] = {
        name: [0.0] * row_count for name in FEATURE_COLUMNS if name != "SK_ID_CURR"
    }
    columns["SK_ID_CURR"] = [FIRST_ID + position for position in range(row_count)]
    columns.update(overrides)
    return pl.DataFrame(columns)


def write_history_tables(directory: Path) -> dict[str, Path]:
    tables = {
        "bureau": pl.DataFrame(
            {
                "SK_ID_CURR": [100, 101],
                "SK_ID_BUREAU": [501, 502],
                "CREDIT_ACTIVE": ["Active", "Closed"],
                "CREDIT_TYPE": ["Consumer credit", "Credit card"],
                "DAYS_CREDIT": [-100, -200],
                "CREDIT_DAY_OVERDUE": [0, 2],
                "AMT_CREDIT_SUM": [10000.0, 20000.0],
                "AMT_CREDIT_SUM_DEBT": [5000.0, 0.0],
                "AMT_CREDIT_SUM_OVERDUE": [0.0, 10.0],
                "CNT_CREDIT_PROLONG": [0, 1],
                "FLAG_CLOSED_WITHOUT_END_DATE": [0, 0],
                "FLAG_NEGATIVE_DEBT": [0, 0],
            }
        ),
        "bureau_balance": pl.DataFrame(
            {
                "SK_ID_BUREAU": [501, 501, 503],
                "MONTHS_BALANCE": [-1, -2, -1],
                "STATUS_IS_DPD": [False, True, True],
                "STATUS_IS_CLOSED": [False, False, True],
            }
        ),
        "previous_application": pl.DataFrame(
            {
                "SK_ID_PREV": [701],
                "SK_ID_CURR": [100],
                "NAME_CONTRACT_TYPE": ["Cash loans"],
                "NAME_CONTRACT_STATUS": ["Approved"],
                "NAME_CLIENT_TYPE": ["Repeater"],
                "AMT_APPLICATION": [12000.0],
                "AMT_CREDIT": [10000.0],
                "AMT_ANNUITY": [1000.0],
                "AMT_DOWN_PAYMENT": [2000.0],
                "DAYS_DECISION": [-30],
            }
        ),
        "pos_cash_balance": pl.DataFrame(
            {
                "SK_ID_PREV": [701, 702],
                "SK_ID_CURR": [100, 102],
                "MONTHS_BALANCE": [-1, -2],
                "SK_DPD": [0, 3],
                "CNT_INSTALMENT_FUTURE": [4.0, 2.0],
                "IS_DPD": [False, True],
            }
        ),
        "installments_payments": pl.DataFrame(
            {
                "SK_ID_PREV": [701, 702],
                "SK_ID_CURR": [100, 102],
                "AMT_PAYMENT": [1000.0, 500.0],
                "PAYMENT_DELAY_DAYS": [0.0, 3.0],
                "IS_LATE": [False, True],
                "PAYMENT_RATIO": [1.0, 0.5],
                "IS_UNDERPAID": [False, True],
            }
        ),
        "credit_card_balance": pl.DataFrame(
            {
                "SK_ID_PREV": [701, 703],
                "SK_ID_CURR": [100, 101],
                "AMT_BALANCE": [100.0, 500.0],
                "UTILIZATION": [0.1, 0.5],
                "SK_DPD": [0, 2],
            }
        ),
    }
    return write_frames(directory, tables)


def write_analysis_tables(
    directory: Path, is_suspicious: int = 0, features: tuple[str, ...] = ("EXT_SOURCE_3",)
) -> dict[str, Path]:
    count = len(features)
    tables = {
        "univariate_auc": pl.DataFrame(
            {
                "CheckType": ["UnivariateAUC"] * count,
                "Configuration": ["full"] * count,
                "Feature": list(features),
                "AUC": [0.68] * count,
                "NullFraction": [0.1] * count,
                "IsSuspicious": [is_suspicious] * count,
                "Rank": list(range(1, count + 1)),
            }
        ),
        "feature_iv": pl.DataFrame(
            {
                "Feature": ["EXT_SOURCE_3"],
                "Bin": ["Missing"],
                "BinOrder": [1],
                "N": [10],
                "BadRate": [0.1],
                "WOE": [0.2],
                "IVContribution": [0.01],
                "IV": [0.01],
            }
        ),
        "gender_proxy": pl.DataFrame(
            {
                "Attribute": ["GenderProxy"],
                "Group": ["All"],
                "Dataset": ["TrainCV"],
                "N": [100],
                "Positives": [40],
                "AUC": [0.7],
                "CI_Low": [0.6],
                "CI_High": [0.8],
            }
        ),
        **make_model_result_tables(),
    }
    return write_frames(directory, tables)


def make_model_result_tables() -> dict[str, pl.DataFrame]:
    return {
        "ablation": pl.DataFrame(
            {
                "removed_feature": ["EXT_SOURCE_2", "EXT_SOURCE_3"],
                "auc_without": [0.78, 0.785],
                "auc_delta": [0.01, 0.005],
                "review_required": [False, False],
            }
        ),
        "fairness_holdout": pl.DataFrame(
            {
                "approval_rate": [0.9, 0.5],
                "auc": [0.79, float("nan")],
                "auc_ci_lower": [0.78, float("nan")],
                "auc_ci_upper": [0.80, float("nan")],
                "mean_predicted": [0.07, 0.17],
                "observed_rate": [0.07, 0.0],
                "calibration_gap": [0.0, 0.17],
                "attribute": ["CODE_GENDER", "CODE_GENDER"],
                "group": ["F", "Unknown"],
                "rows": [100, 2],
                "positives": [7, 0],
                "reliable": [True, False],
            }
        ),
        "model_metrics": pl.DataFrame(
            {
                "Model_Version": ["v1_full", "v1_full"],
                "Dataset": ["CV", "Holdout"],
                "Metric": ["AUC", "AUC"],
                "Value": [0.79, 0.794],
                "CI_Low": [0.787, 0.787],
                "CI_High": [0.795, 0.802],
            }
        ),
        "threshold_report": pl.DataFrame(
            {
                "Threshold": [0.1, 0.2],
                "TotalCount": [10, 10],
                "ApprovedCount": [6, 9],
                "ApprovedDefaultCount": [0, 1],
                "ApprovedDefaultCredit": [0.0, 1000.0],
                "RejectedRepaidCredit": [3000.0, 500.0],
                "Dataset": ["Holdout", "Holdout"],
                "Model_Version": ["v1_full", "v1_full"],
            }
        ),
        "shap_global": pl.DataFrame(
            {
                "Model_Version": ["v1_no_ext_source"],
                "Feature": ["BURO_DAYS_CREDIT_MEAN"],
                "SourcePrefix": ["BURO"],
                "Family": ["whole_history"],
                "MeanAbsSHAP": [0.08],
                "Rank": [1],
            }
        ),
        "shap_local": pl.DataFrame(
            {
                "SK_ID_CURR": [FIRST_ID, FIRST_ID],
                "Rank": [1, 2],
                "Feature": ["EXT_SOURCE_3", "AMT_ANNUITY"],
                "FeatureValue": [None, "24700.5"],
                "SHAP": [0.4, 0.2],
            },
            schema_overrides={"FeatureValue": pl.String},
        ),
    }


def make_predictions(ids: list[int]) -> pl.DataFrame:
    count = len(ids)
    return pl.DataFrame(
        {
            "SK_ID_CURR": ids,
            "PD_Predicted": [FIXTURE_PD] * count,
            "CreditScore": [FIXTURE_SCORE] * count,
            "RiskBandKey": [FIXTURE_RISK_BAND_KEY] * count,
            "Model_Version": [FIXTURE_MODEL_VERSION] * count,
            "DecileKey": [FIXTURE_DECILE_KEY] * count,
        },
        schema={
            "SK_ID_CURR": pl.Int64,
            "PD_Predicted": pl.Float64,
            "CreditScore": pl.Int64,
            "RiskBandKey": pl.Int64,
            "Model_Version": pl.String,
            "DecileKey": pl.Int64,
        },
    )


def write_frames(directory: Path, frames: dict[str, pl.DataFrame]) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, frame in frames.items():
        path = directory / f"{name}.parquet"
        frame.write_parquet(path)
        paths[name] = path
    return paths


def write_sources(
    directory: Path,
    row_count: int = 4,
    application_overrides: dict[str, list[Any]] | None = None,
    feature_overrides: dict[str, list[Any]] | None = None,
    holdout_ids: list[int] | None = None,
    suspicious: int = 0,
    leakage_features: tuple[str, ...] = ("EXT_SOURCE_3",),
    scored_ids: list[int] | None = None,
) -> dict[str, Path]:
    applications = make_applications(row_count, application_overrides or {})
    features = make_features(row_count, feature_overrides or {})
    holdout = pl.DataFrame(
        {"SK_ID_CURR": holdout_ids if holdout_ids is not None else [FIRST_ID]},
        schema={"SK_ID_CURR": pl.Int64},
    )
    paths = write_frames(
        directory,
        {
            "application_train": applications,
            "features": features,
            "holdout_ids": holdout,
            "predictions": make_predictions(
                scored_ids
                if scored_ids is not None
                else applications.get_column("SK_ID_CURR").to_list()
            ),
        },
    )
    paths.update(write_history_tables(directory))
    paths.update(write_analysis_tables(directory, suspicious, leakage_features))
    return paths


def build(tmp_path: Path, **kwargs: Any) -> tuple[dict[str, int], Path]:
    sources = write_sources(tmp_path / "sources", **kwargs)
    output_dir = tmp_path / "mart"
    counts = build_mart(sources, output_dir, make_config(), expected_application_rows=None)
    return counts, output_dir


def query_parquet(output_dir: Path, table: str, columns: str, order: str) -> list[tuple[Any, ...]]:
    connection = duckdb.connect()
    try:
        return connection.execute(
            f"SELECT {columns} FROM read_parquet(?) ORDER BY {order}",
            [str(output_dir / f"{table}.parquet")],
        ).fetchall()
    finally:
        connection.close()
