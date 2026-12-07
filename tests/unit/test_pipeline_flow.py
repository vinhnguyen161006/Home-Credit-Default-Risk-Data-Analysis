"""Pipeline ordering, halting, and the guards around the single holdout read."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final

import pytest

from hcr.pipeline import flow, run_all
from hcr.pipeline.flow import (
    HOLDOUT_EVALUATION_MODULES,
    PipelineHaltedError,
    PipelineStep,
    assert_ordering,
    build_steps,
    frozen_model_skip_reason,
    run_from,
    run_step,
    serving_modules,
)

if TYPE_CHECKING:
    from pathlib import Path

STEP_COUNT: Final = 8
FEATURE_STEP: Final = 5
SPLIT_STEP: Final = 4
READ_AT: Final = "2026-12-06T18:29:22+00:00"


def _write_usage(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(json.dumps(records), encoding="utf-8")


@pytest.fixture
def usage_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "holdout_usage.json"
    monkeypatch.setattr(flow, "holdout_usage_path", lambda: path)
    return path


def _touch(path: Path) -> Path:
    path.write_text("artifact", encoding="utf-8")
    return path


def test_steps_run_one_to_eight_in_order() -> None:
    assert [step.number for step in build_steps()] == list(range(1, STEP_COUNT + 1))


def test_feature_step_follows_holdout_split() -> None:
    feature = next(step for step in build_steps() if step.number == FEATURE_STEP)
    assert SPLIT_STEP in feature.must_follow


def test_ordering_rejects_features_without_split_dependency() -> None:
    steps = tuple(
        replace(step, must_follow=()) if step.number == FEATURE_STEP else step
        for step in build_steps()
    )
    with pytest.raises(ValueError, match="must follow step 4"):
        assert_ordering(steps)


def test_ordering_rejects_dependency_on_a_later_step() -> None:
    steps = tuple(
        replace(step, must_follow=(STEP_COUNT,)) if step.number == 1 else step
        for step in build_steps()
    )
    with pytest.raises(ValueError, match="later steps"):
        assert_ordering(steps)


def test_run_from_rejects_a_range_outside_the_pipeline() -> None:
    with pytest.raises(ValueError, match="must lie within"):
        run_from(0, STEP_COUNT)


def test_run_from_refuses_to_start_after_the_split_without_holdout_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(flow, "holdout_ids_path", lambda: tmp_path / "missing.parquet")
    with pytest.raises(PipelineHaltedError, match="holdout identifier file"):
        run_from(FEATURE_STEP, STEP_COUNT)


def _step_running(modules: tuple[str, ...]) -> PipelineStep:
    return PipelineStep(
        number=1,
        name="probe",
        description="test step",
        modules=lambda: modules,
        must_follow=(),
        skip_reason=lambda: None,
    )


def test_non_zero_exit_of_a_module_halts_the_step(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_gate() -> None:
        raise SystemExit(1)

    monkeypatch.setattr(
        flow.importlib, "import_module", lambda _: SimpleNamespace(main=failing_gate)
    )
    with pytest.raises(
        PipelineHaltedError, match="Step 1 probe: gate.module stopped with exit code 1"
    ):
        run_step(_step_running(("gate.module",)))


def test_zero_exit_of_a_module_lets_the_step_finish(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def passing_entry() -> None:
        calls.append("ran")
        raise SystemExit(0)

    monkeypatch.setattr(
        flow.importlib, "import_module", lambda _: SimpleNamespace(main=passing_entry)
    )
    assert run_step(_step_running(("first", "second"))) >= 0
    assert calls == ["ran", "ran"]


def test_skipped_step_runs_no_module(monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_import(name: str) -> object:
        raise AssertionError(f"{name} should not run")

    monkeypatch.setattr(flow.importlib, "import_module", must_not_import)
    step = replace(_step_running(("anything",)), skip_reason=lambda: "frozen")
    assert run_step(step) == 0.0


def test_training_runs_before_the_holdout_is_read(usage_log: Path) -> None:
    assert not usage_log.exists()
    assert frozen_model_skip_reason() is None


def test_training_is_skipped_once_the_holdout_is_read(
    usage_log: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_usage(usage_log, [{"read_at": READ_AT, "forced": False}])
    monkeypatch.setattr(flow, "calibrated_model_path", lambda _, c: _touch(tmp_path / f"m_{c}"))
    monkeypatch.setattr(flow, "threshold_selection_path", lambda _, c: _touch(tmp_path / f"t_{c}"))
    reason = frozen_model_skip_reason()
    assert reason is not None
    assert READ_AT in reason


def test_missing_frozen_model_after_the_read_halts(
    usage_log: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_usage(usage_log, [{"read_at": READ_AT, "forced": False}])
    monkeypatch.setattr(flow, "calibrated_model_path", lambda _, c: tmp_path / f"m_{c}")
    monkeypatch.setattr(flow, "threshold_selection_path", lambda _, c: tmp_path / f"t_{c}")
    with pytest.raises(PipelineHaltedError, match="frozen model is incomplete"):
        frozen_model_skip_reason()


def test_serving_evaluates_the_holdout_only_before_its_first_read(
    usage_log: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert set(HOLDOUT_EVALUATION_MODULES) <= set(serving_modules())

    _write_usage(usage_log, [{"read_at": READ_AT, "forced": False}])
    monkeypatch.setattr(flow, "holdout_results_path", lambda: _touch(tmp_path / "r"))
    monkeypatch.setattr(flow, "fairness_results_path", lambda: _touch(tmp_path / "f"))
    monkeypatch.setattr(flow, "shap_global_path", lambda _: _touch(tmp_path / "s"))
    assert not set(HOLDOUT_EVALUATION_MODULES) & set(serving_modules())


def test_missing_evaluation_outputs_after_the_read_halt(
    usage_log: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_usage(usage_log, [{"read_at": READ_AT, "forced": False}])
    monkeypatch.setattr(flow, "holdout_results_path", lambda: tmp_path / "r")
    monkeypatch.setattr(flow, "fairness_results_path", lambda: tmp_path / "f")
    monkeypatch.setattr(flow, "shap_global_path", lambda _: tmp_path / "s")
    with pytest.raises(PipelineHaltedError, match="evaluation outputs are missing"):
        serving_modules()


def test_main_returns_failure_when_a_gate_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def halted(start: int, stop: int) -> dict[int, float]:
        raise PipelineHaltedError(f"Step {start} stopped")

    monkeypatch.setattr(run_all, "run_from", halted)
    assert run_all.main(["--from", "2", "--to", "3"]) == run_all.EXIT_FAILURE


def test_main_passes_the_step_range_and_returns_success(monkeypatch: pytest.MonkeyPatch) -> None:
    received: list[tuple[int, int]] = []

    def recorded(start: int, stop: int) -> dict[int, float]:
        received.append((start, stop))
        return {start: 0.0}

    monkeypatch.setattr(run_all, "run_from", recorded)
    assert run_all.main(["--from", "8"]) == run_all.EXIT_SUCCESS
    assert received == [(8, STEP_COUNT)]
