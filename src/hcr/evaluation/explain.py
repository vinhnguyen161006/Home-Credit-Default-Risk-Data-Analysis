"""SHAP explanations at two levels: the portfolio and the single application.

Both levels are needed and they answer different questions. A global ranking says
which factors drive risk across the book; a per-application breakdown says why this
applicant was scored as they were, which is what an adverse action explanation
requires.

Values come from LightGBM's own TreeSHAP (predict with pred_contrib), which is exact
for the fitted trees and handles native categoricals without a conversion step.

Raw SHAP output over 800 columns is not readable, so values are aggregated two ways:
back to the original source variable, collapsing the window and aggregation variants
of one column, and up to the feature family, showing how much the windowed family
contributes relative to the whole-history one.

The no_ext_source configuration is the more useful one to explain. In the full model
three third-party scores dominate the ranking, which is informative once and then
crowds out every internal factor the business could act on.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Final

import mlflow
import numpy as np
import polars as pl
from sklearn.model_selection import train_test_split

from hcr.config import (
    FEATURE_VERSION,
    load_model_config,
    mlflow_experiment_name,
    mlflow_tracking_uri,
)
from hcr.modeling.frozen import FrozenModel, load_frozen_model
from hcr.modeling.train import load_training_split
from hcr.paths import (
    ensure_parent,
    frozen_model_path,
    manifest_path,
    shap_by_family_path,
    shap_by_source_variable_path,
    shap_global_path,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    import numpy.typing as npt

logger = logging.getLogger(__name__)

SHAP_SAMPLE_ROWS: Final = 10000
TOP_FEATURES_REPORTED: Final = 30
DEFAULT_CONFIGURATION: Final = "no_ext_source"
APPLICATION_TABLE_NAME: Final = "application_train"
RATIO_AGGREGATION: Final = "ratio"
TREND_AGGREGATIONS: Final = ("regr_slope", "slope")
SHAP_RUN_PREFIX: Final = "shap"
FAMILY_ARTIFACT: Final = "shap_family_shares.json"

FEATURE_FAMILIES: Final = (
    "application",
    "application_ratio",
    "whole_history",
    "time_window",
    "trend",
)


@dataclass(frozen=True)
class FeatureContribution:
    """Mean absolute SHAP value for one column.

    Attributes:
        column: Feature name.
        mean_absolute_shap: Mean absolute contribution.
        mean_signed_shap: Mean signed contribution, showing direction.
        source_table: Table it came from, via the manifest.
        source_variable: Original variable, with aggregation and window stripped.
        family: Which feature family it belongs to.
    """

    column: str
    mean_absolute_shap: float
    mean_signed_shap: float
    source_table: str
    source_variable: str
    family: str


@dataclass(frozen=True)
class FamilyContribution:
    """One feature family's share of the total absolute contribution.

    Attributes:
        family: Feature family.
        share: Share of the total mean absolute SHAP, between 0 and 1.
        column_count: Columns in the family, so the share can be read per column.
    """

    family: str
    share: float
    column_count: int


def classify_family(entry: Mapping[str, Any]) -> str:
    """Return the feature family of one manifest entry.

    Classified from the window and aggregation the manifest recorded, never from the
    column name, which would mis-split a source column whose name ends in MEAN.
    """
    if entry["window_months"] is not None:
        return "time_window"
    if entry["aggregation"] in TREND_AGGREGATIONS:
        return "trend"
    if entry["aggregation"] == RATIO_AGGREGATION:
        return "application_ratio"
    if entry["source_table"] == APPLICATION_TABLE_NAME:
        return "application"
    return "whole_history"


def compute_shap_values(
    model: FrozenModel,
    features: pl.DataFrame,
    labels: pl.Series,
    sample_rows: int,
    seed: int,
) -> npt.NDArray[np.float64]:
    """Compute SHAP values for a TARGET-stratified sample of applications.

    The uncalibrated estimator is explained: isotonic calibration is a monotonic
    post-transform, so it changes the probability scale but not the relative
    contributions. The sample is drawn with the project seed so the published ranking
    is reproducible.

    Returns:
        One row per sampled application, one column per fitted feature, in log-odds.
    """
    sample = features
    if sample_rows < features.height:
        positions, _ = train_test_split(
            np.arange(features.height),
            train_size=sample_rows,
            stratify=labels.to_numpy(),
            random_state=seed,
        )
        sample = features[np.sort(positions)]
    contributions = model.estimator.predict(model.prepare(sample), pred_contrib=True)
    return np.asarray(contributions, dtype=np.float64)[:, :-1]


def build_contributions(
    shap_values: npt.NDArray[np.float64],
    columns: Sequence[str],
    manifest_columns: Sequence[Mapping[str, Any]],
) -> tuple[FeatureContribution, ...]:
    """Attach provenance to each column's SHAP summary, strongest first.

    Raises:
        ValueError: If a column has no manifest entry, which means it cannot be traced.
    """
    entries = {str(entry["name"]): entry for entry in manifest_columns}
    untraced = [column for column in columns if column not in entries]
    if untraced:
        raise ValueError(f"Columns missing from the feature manifest: {untraced}")
    contributions = (
        FeatureContribution(
            column=column,
            mean_absolute_shap=float(np.abs(shap_values[:, index]).mean()),
            mean_signed_shap=float(shap_values[:, index].mean()),
            source_table=str(entries[column]["source_table"]),
            source_variable=str(entries[column]["source_column"]),
            family=classify_family(entries[column]),
        )
        for index, column in enumerate(columns)
    )
    return tuple(sorted(contributions, key=lambda item: -item.mean_absolute_shap))


def aggregate_to_source_variable(
    contributions: tuple[FeatureContribution, ...],
) -> dict[str, float]:
    """Sum contributions of all columns derived from one original variable, largest first.

    BURO_AMT_CREDIT_SUM_MEAN, BURO_AMT_CREDIT_SUM_MAX and their windowed variants all
    describe AMT_CREDIT_SUM. Ranked separately each looks modest; summed, the variable
    may be the strongest signal in the model. Absolute values are summed, so variants
    with opposite signs do not cancel into apparent irrelevance. The key carries the
    source table, because AMT_CREDIT in bureau and in previous_application differ.
    """
    totals: dict[str, float] = defaultdict(float)
    for item in contributions:
        totals[f"{item.source_table}.{item.source_variable}"] += item.mean_absolute_shap
    return dict(sorted(totals.items(), key=lambda pair: -pair[1]))


def aggregate_to_family(
    contributions: tuple[FeatureContribution, ...],
) -> tuple[FamilyContribution, ...]:
    """Report each feature family's share of the total absolute contribution.

    The column count sits beside the share: a family with 250 columns contributing 20
    percent is less efficient than one with 15 contributing 15 percent, and that
    per-column reading is what checks the claim that the windowed family is worth its
    build cost.
    """
    total = sum(item.mean_absolute_shap for item in contributions)
    families = []
    for family in FEATURE_FAMILIES:
        members = [item for item in contributions if item.family == family]
        if members:
            share = sum(item.mean_absolute_shap for item in members) / total
            families.append(FamilyContribution(family, share, len(members)))
    return tuple(families)


def explain_single_application(
    model: FrozenModel,
    row: pl.DataFrame,
    top_n: int,
) -> tuple[tuple[str, float], ...]:
    """Return the top_n signed contributions for one application, largest magnitude first.

    A positive value pushed the risk up. This is a diagnostic, not a reason code: scope
    excludes automated decisioning, so the model is not the decision.
    """
    contributions = np.asarray(
        model.estimator.predict(model.prepare(row), pred_contrib=True), dtype=np.float64
    )[0, :-1]
    order = np.argsort(-np.abs(contributions), kind="stable")[:top_n]
    return tuple((model.feature_columns[index], float(contributions[index])) for index in order)


def run(configuration: str = DEFAULT_CONFIGURATION) -> tuple[FeatureContribution, ...]:
    """Explain the frozen model on training rows and write the three SHAP tables.

    Explains training rows, never the holdout, so this step needs no holdout read.
    Defaults to no_ext_source, the configuration that supports business conclusions.
    """
    model = load_frozen_model(frozen_model_path(FEATURE_VERSION, configuration))
    split = load_training_split(configuration)
    shap_values = compute_shap_values(
        model, split.features, split.labels, SHAP_SAMPLE_ROWS, load_model_config().random_seed
    )
    manifest = json.loads(manifest_path(FEATURE_VERSION, configuration).read_text(encoding="utf-8"))
    contributions = build_contributions(shap_values, model.feature_columns, manifest["columns"])
    families = aggregate_to_family(contributions)
    paths = _write_tables(contributions, families, configuration)
    _log_to_mlflow(configuration, families, paths)
    for item in contributions[:TOP_FEATURES_REPORTED]:
        logger.info("%s mean |SHAP| %.4f (%s)", item.column, item.mean_absolute_shap, item.family)
    return contributions


def main() -> None:
    """Entry point for `python -m hcr.evaluation.explain`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run()


def _write_tables(
    contributions: tuple[FeatureContribution, ...],
    families: tuple[FamilyContribution, ...],
    configuration: str,
) -> tuple[Path, ...]:
    variables = aggregate_to_source_variable(contributions)
    tables = (
        (pl.DataFrame([asdict(item) for item in contributions]), shap_global_path(configuration)),
        (
            pl.DataFrame(
                {"source_variable": list(variables), "mean_absolute_shap": list(variables.values())}
            ),
            shap_by_source_variable_path(configuration),
        ),
        (pl.DataFrame([asdict(item) for item in families]), shap_by_family_path(configuration)),
    )
    for frame, destination in tables:
        frame.write_parquet(ensure_parent(destination))
        logger.info("Wrote %s rows to %s", frame.height, destination)
    return tuple(destination for _, destination in tables)


def _log_to_mlflow(
    configuration: str, families: tuple[FamilyContribution, ...], paths: tuple[Path, ...]
) -> None:
    mlflow.set_tracking_uri(mlflow_tracking_uri())
    mlflow.set_experiment(mlflow_experiment_name())
    with mlflow.start_run(run_name=f"{SHAP_RUN_PREFIX}_{configuration}"):
        mlflow.log_dict({item.family: item.share for item in families}, FAMILY_ARTIFACT)
        for path in paths:
            mlflow.log_artifact(str(path), artifact_path=SHAP_RUN_PREFIX)


if __name__ == "__main__":
    main()
