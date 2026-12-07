"""The generated README block: marker handling and the content it must always carry."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import polars as pl
import pytest
from reports.readme_fill import (
    ABLATION_RUN,
    LIMITATIONS,
    MARKER_BEGIN,
    MARKER_END,
    MODEL_SEQUENCE,
    ReportPayload,
    format_auc,
    render_fairness_section,
    render_limitations_section,
    render_model_sequence_table,
    render_report,
    replace_marked_block,
)

from hcr.config import CostConfig

if TYPE_CHECKING:
    from pathlib import Path

AUC: Final = 0.791
AUC_LOWER: Final = 0.787
AUC_UPPER: Final = 0.795


def _auc_metrics(prefix: str) -> dict[str, float]:
    return {prefix: AUC, f"{prefix}_ci_lower": AUC_LOWER, f"{prefix}_ci_upper": AUC_UPPER}


def _complete_metrics() -> dict[str, dict[str, float]]:
    metrics = {name: _auc_metrics(prefix) for _, name, _, prefix, _ in MODEL_SEQUENCE}
    for configuration in ("full", "no_ext_source"):
        metrics[f"holdout_{configuration}"] = {
            **_auc_metrics("auc"),
            "pr_auc": 0.29,
            "brier": 0.065,
            "cv_auc": 0.79,
            "cv_holdout_gap": -0.004,
        }
        metrics[f"isotonic_calibration_{configuration}"] = {
            "brier_before": 0.16,
            "brier_after": 0.066,
            "observed_rate": 0.0807,
        }
    metrics["cost_threshold_full"] = {
        "selected_threshold": 0.197,
        "approval_rate": 0.888,
        "default_rate_approved": 0.054,
    }
    metrics[ABLATION_RUN] = {"auc_without_EXT_SOURCE_2": 0.78, "auc_delta_EXT_SOURCE_2": 0.011}
    return metrics


def _payload(metrics: dict[str, dict[str, float]] | None = None) -> ReportPayload:
    resolved = _complete_metrics() if metrics is None else metrics
    return ReportPayload(
        metrics=resolved,
        run_ids={name: "0123456789abcdef" for name in resolved},
        deciles=pl.DataFrame(
            {
                "decile": [1, 2],
                "applications": [100, 100],
                "observed_default_rate": [0.3, 0.01],
                "mean_predicted_probability": [0.31, 0.012],
            }
        ),
        fairness=pl.DataFrame(
            {
                "attribute": ["CODE_GENDER", "CODE_GENDER"],
                "group": ["F", "Unknown"],
                "rows": [40_560, 2],
                "calibration_gap": [0.001, 0.17],
                "approval_rate": [0.914, 0.5],
                "auc": [0.788, float("nan")],
                "auc_ci_lower": [0.778, float("nan")],
                "auc_ci_upper": [0.798, float("nan")],
                "reliable": [True, False],
            }
        ),
        cost=CostConfig(
            profit_margin=0.15,
            loss_given_default=0.6,
            threshold_grid={"min": 0.01, "max": 0.6, "step": 0.01},
            decile_count=10,
        ),
    )


def _document(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "README.md"
    path.write_bytes(text.encode("utf-8"))
    return path


def test_replace_marked_block_keeps_text_outside_the_markers(tmp_path: Path) -> None:
    document = _document(tmp_path, f"head\n{MARKER_BEGIN}\nold\n{MARKER_END}\ntail\n")
    replace_marked_block(document, "new")
    assert (
        document.read_text(encoding="utf-8") == f"head\n{MARKER_BEGIN}\nnew\n{MARKER_END}\ntail\n"
    )


def test_replace_marked_block_preserves_windows_line_endings(tmp_path: Path) -> None:
    document = _document(tmp_path, f"head\r\n{MARKER_BEGIN}\r\n{MARKER_END}\r\n")
    replace_marked_block(document, "a\nb")
    assert document.read_bytes() == f"head\r\n{MARKER_BEGIN}\r\na\r\nb\r\n{MARKER_END}\r\n".encode()


def test_replace_marked_block_is_idempotent(tmp_path: Path) -> None:
    document = _document(tmp_path, f"{MARKER_BEGIN}\n{MARKER_END}\n")
    replace_marked_block(document, "block")
    first = document.read_bytes()
    replace_marked_block(document, "block")
    assert document.read_bytes() == first


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("no markers here\n", "exactly once"),
        (f"{MARKER_BEGIN}\n{MARKER_BEGIN}\n{MARKER_END}\n", "exactly once"),
        (f"{MARKER_END}\n{MARKER_BEGIN}\n", "before the begin marker"),
    ],
)
def test_replace_marked_block_rejects_malformed_markers(
    tmp_path: Path, text: str, message: str
) -> None:
    document = _document(tmp_path, text)
    with pytest.raises(ValueError, match=message):
        replace_marked_block(document, "block")
    assert document.read_text(encoding="utf-8") == text


def test_limitations_render_every_item_in_full() -> None:
    rendered = render_limitations_section()
    for item in LIMITATIONS:
        assert f"- {item}" in rendered
    assert "time-based validation" in rendered


def test_format_auc_always_carries_the_interval() -> None:
    assert format_auc(AUC, AUC_LOWER, AUC_UPPER) == "0.791 (95% CI 0.787 to 0.795)"


def test_model_sequence_lists_every_step_with_its_interval() -> None:
    rendered = render_model_sequence_table(_payload())
    assert rendered.count("(95% CI 0.787 to 0.795)") == len(MODEL_SEQUENCE)


def test_missing_metric_names_the_run_and_metric() -> None:
    metrics = _complete_metrics()
    del metrics["holdout_full"]["brier"]
    with pytest.raises(ValueError, match="holdout_full has no metric brier"):
        render_report(_payload(metrics))


def test_fairness_shows_unreadable_group_auc_as_not_available() -> None:
    rendered = render_fairness_section(_payload())
    assert "nan" not in rendered
    assert "| n/a | too small to read |" in rendered


def test_report_states_the_cost_structure_is_an_assumption() -> None:
    assert "**assumption**" in render_report(_payload())
