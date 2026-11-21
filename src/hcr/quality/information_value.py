"""Information value and weight of evidence per variable, on the training rows only.

Feeds the dashboard ranking of variable strength. The variable list and the binning rule
are fixed in configs/dashboard.yml before any result is seen, and only the training rows
are read, so nothing on the dashboard can feed back into the model.

Numeric variables are split at training quantiles. Missing values always form their own
bin, because absence is a signal in this data and merging it into a neighbour bin would
hide it.
"""

from __future__ import annotations

import logging
from itertools import pairwise
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import polars as pl

from hcr.config import DashboardConfig, load_dashboard_config
from hcr.modeling.baselines import exclude_holdout
from hcr.paths import (
    ensure_parent,
    feature_iv_path,
    features_path,
    holdout_ids_path,
    silver_path,
)
from hcr.split.make_holdout import load_holdout_ids

logger = logging.getLogger(__name__)

ID_COLUMN: Final = "SK_ID_CURR"
LABEL_COLUMN: Final = "TARGET"
APPLICATION_TABLE: Final = "application_train"
FEATURE_VERSION: Final = "v1"
FEATURE_CONFIGURATION: Final = "full"
MISSING_BIN_LABEL: Final = "Missing"
SUSPICIOUS_IV: Final = 0.5
OUTPUT_COLUMNS: Final = (
    "Feature",
    "Bin",
    "BinOrder",
    "N",
    "BadRate",
    "WOE",
    "IVContribution",
    "IV",
)


class InformationValueError(Exception):
    """Raised when a configured variable is absent from the feature matrix."""


def _bin_labels(edges: npt.NDArray[np.float64]) -> list[str]:
    if len(edges) == 0:
        return ["(-inf, inf)"]
    inner = [f"[{low:g}, {high:g})" for low, high in pairwise(edges)]
    return [f"(-inf, {edges[0]:g})", *inner, f"[{edges[-1]:g}, inf)"]


def _numeric_bins(values: pl.Series, quantile_bins: int) -> pl.DataFrame:
    observed = values.cast(pl.Float64).fill_nan(None)
    present = observed.drop_nulls().to_numpy()
    cut_levels = np.linspace(0.0, 1.0, quantile_bins + 1)[1:-1]
    edges = np.unique(np.quantile(present, cut_levels)) if len(present) else np.array([])
    labels = _bin_labels(edges)
    positions = np.digitize(observed.fill_null(np.nan).to_numpy(), edges)
    missing = observed.is_null().to_list()
    return pl.DataFrame(
        {
            "Bin": [
                MISSING_BIN_LABEL if m else labels[p]
                for p, m in zip(positions, missing, strict=True)
            ],
            "BinOrder": [
                len(labels) + 1 if m else int(p) + 1
                for p, m in zip(positions, missing, strict=True)
            ],
        },
        schema={"Bin": pl.String, "BinOrder": pl.Int32},
    )


def _category_bins(values: pl.Series) -> pl.DataFrame:
    categories = sorted(values.drop_nulls().cast(pl.String).unique().to_list())
    order = {category: position for position, category in enumerate(categories, start=1)}
    missing_order = len(categories) + 1
    text = values.cast(pl.String)
    return pl.DataFrame(
        {
            "Bin": [MISSING_BIN_LABEL if v is None else v for v in text],
            "BinOrder": [missing_order if v is None else order[v] for v in text],
        },
        schema={"Bin": pl.String, "BinOrder": pl.Int32},
    )


def assign_bins(values: pl.Series, quantile_bins: int) -> pl.DataFrame:
    """Assign every row to a bin, returning the bin label and its display order.

    Numeric and boolean columns use training quantiles with the lower edge included, so
    a value sitting on a cut point falls in the upper bin. Duplicate quantile edges
    collapse, which keeps discrete columns such as a rating from producing empty bins.
    Anything else gets one bin per category. Missing values form their own last bin.
    """
    if values.dtype.is_numeric() or values.dtype == pl.Boolean:
        return _numeric_bins(values.cast(pl.Float64), quantile_bins)
    return _category_bins(values)


def woe_table(bins: pl.DataFrame, labels: pl.Series, smoothing: float) -> pl.DataFrame:
    """Compute weight of evidence and information value for one binned variable.

    The smoothing constant is added to the good and bad counts of every bin, so a bin
    with no defaults gets a finite weight instead of infinity. WOE is ln(good share over
    bad share), positive where defaults are rarer than average.
    """
    frame = bins.with_columns(labels.cast(pl.Int64).alias("bad"))
    grouped = (
        frame.group_by(["Bin", "BinOrder"])
        .agg(pl.len().alias("N"), pl.col("bad").sum().alias("Bad"))
        .sort("BinOrder")
    )
    bin_count = grouped.height
    total_bad = int(grouped["Bad"].sum())
    total_good = int(grouped["N"].sum()) - total_bad
    return (
        grouped.with_columns(
            (pl.col("Bad") / pl.col("N")).alias("BadRate"),
            (
                (pl.col("N") - pl.col("Bad") + smoothing) / (total_good + smoothing * bin_count)
            ).alias("GoodShare"),
            ((pl.col("Bad") + smoothing) / (total_bad + smoothing * bin_count)).alias("BadShare"),
        )
        .with_columns((pl.col("GoodShare") / pl.col("BadShare")).log().alias("WOE"))
        .with_columns(
            ((pl.col("GoodShare") - pl.col("BadShare")) * pl.col("WOE")).alias("IVContribution")
        )
        .with_columns(pl.col("IVContribution").sum().alias("IV"))
        .drop("GoodShare", "BadShare", "Bad")
    )


def compute_information_values(training: pl.DataFrame, config: DashboardConfig) -> pl.DataFrame:
    """Score every configured variable on the training rows.

    Raises:
        InformationValueError: If a configured variable is absent from the matrix.
    """
    missing = [name for name in config.iv_features if name not in training.columns]
    if missing:
        raise InformationValueError(f"Configured IV variables missing from matrix: {missing}")
    labels = training.get_column(LABEL_COLUMN)
    tables = []
    for name in config.iv_features:
        bins = assign_bins(training.get_column(name), config.iv_quantile_bins)
        table = woe_table(bins, labels, config.woe_smoothing)
        tables.append(table.with_columns(pl.lit(name).alias("Feature")))
        if float(table["IV"][0]) > SUSPICIOUS_IV:
            logger.warning("Information value above %s for %s", SUSPICIOUS_IV, name)
    return pl.concat(tables).select(OUTPUT_COLUMNS)


def run() -> Path:
    """Compute information values on the training rows and write the table.

    Returns:
        Path of the written Parquet file.
    """
    config = load_dashboard_config()
    features = pl.read_parquet(features_path(FEATURE_VERSION, FEATURE_CONFIGURATION))
    applications = pl.read_parquet(
        silver_path(APPLICATION_TABLE), columns=[ID_COLUMN, LABEL_COLUMN]
    )
    training = exclude_holdout(features, load_holdout_ids(holdout_ids_path()))
    training = training.join(applications, on=ID_COLUMN, how="left")
    table = compute_information_values(training, config)
    destination = ensure_parent(feature_iv_path())
    table.write_parquet(destination, compression="zstd")
    logger.info(
        "Wrote %s IV rows for %s variables to %s",
        table.height,
        len(config.iv_features),
        destination,
    )
    return destination


def main() -> None:
    """Entry point for `python -m hcr.quality.information_value`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run()


if __name__ == "__main__":
    main()
