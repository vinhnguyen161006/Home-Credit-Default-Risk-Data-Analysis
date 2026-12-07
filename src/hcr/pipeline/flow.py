"""The eight steps in order, with their gates and their one hard ordering rule.

Data flows one way. Each step takes an input path and writes a new output path, so no
step can overwrite its own input and two runs produce identical results.

The ordering constraint that must never be inverted: step 4 completes before step 5
starts. Aggregating history before splitting the data is the primary leakage source in
this project, and its symptom is a cross-validated AUC exceeding holdout AUC by 0.02 to
0.05 - a gap small enough to be mistaken for ordinary variance.

Each step runs the same modules as its Makefile target, in the same order, by calling
their entry points. The gates stay inside those modules, which exit non-zero when a
gate fails, so a gate is defined once and runs identically from make, from CI and from
here. The runner turns that exit into PipelineHaltedError and later steps do not run.

Two steps protect the single holdout read. Training is skipped once the holdout has
been read, because retraining would change the model whose holdout figure is already
published. The holdout evaluation inside step 8 runs only when no read is recorded:
on a clean machine it runs exactly once, and every later run reuses its outputs.

Makefile first, Prefect later. The requirement is a single command that reruns
everything; a scheduler is only worth adding once the pipeline runs unattended.
"""

from __future__ import annotations

import importlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from hcr.config import FEATURE_VERSION
from hcr.features.build import CONFIGURATIONS
from hcr.paths import (
    calibrated_model_path,
    fairness_results_path,
    holdout_ids_path,
    holdout_results_path,
    holdout_usage_path,
    shap_global_path,
    threshold_selection_path,
)
from hcr.split.make_holdout import read_usage_log

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

FIRST_STEP: Final = 1
LAST_STEP: Final = 8
FEATURE_STEP: Final = 5
TRAINING_STEP: Final = 7
SUCCESS_EXIT_CODES: Final = (None, 0)
EXPLAINED_CONFIGURATION: Final = "no_ext_source"

STEP_ORDER: Final = (
    (1, "ingest", "Raw CSV to compressed Parquet, content unchanged"),
    (2, "contracts", "Assert row counts, column counts, dtypes, primary keys"),
    (3, "silver", "Normalize the seven value traps, emit missingness flags"),
    (4, "split", "Stratified holdout split, write the identifier list"),
    (5, "features", "Two-stage DuckDB aggregation to customer grain"),
    (6, "gates", "Feature quality gates and the univariate AUC leakage gate"),
    (7, "train", "Baselines, cross-validated LightGBM, calibration, threshold"),
    (8, "serve", "Holdout evaluation once, result tables, star schema, SQL Server"),
)

STEP_MODULES: Final = {
    1: ("hcr.ingest.to_parquet",),
    2: ("hcr.contracts.validate_raw",),
    3: ("hcr.silver.clean_application", "hcr.silver.clean_history", "hcr.silver.flags"),
    4: ("hcr.split.make_holdout",),
    5: ("hcr.features.build",),
    6: ("hcr.features.select", "hcr.quality.feature_gates", "hcr.quality.leakage_checks"),
    7: (
        "hcr.modeling.baselines",
        "hcr.modeling.train",
        "hcr.modeling.calibrate",
        "hcr.modeling.threshold",
        "hcr.modeling.scorecard",
    ),
}
DASHBOARD_INPUT_MODULES: Final = ("hcr.quality.information_value", "hcr.evaluation.gender_proxy")
HOLDOUT_EVALUATION_MODULES: Final = ("hcr.evaluation.holdout_report", "hcr.evaluation.explain")
SERVING_MODULES: Final = (
    "hcr.modeling.score_applications",
    "hcr.serving.model_results",
    "hcr.serving.build_star",
    "hcr.serving.load_sqlserver",
)

CRITICAL_ORDERING: Final = (4, 5)


@dataclass(frozen=True)
class PipelineStep:
    """One step and the modules it runs.

    Attributes:
        number: Step number, 1 through 8.
        name: Short identifier.
        description: What the step does.
        modules: Callable returning the modules to run, decided when the step starts,
            because step 8 depends on whether the holdout has been read by then.
        must_follow: Step numbers that must complete first.
        skip_reason: Callable returning why the step must not run, or None to run it.
    """

    number: int
    name: str
    description: str
    modules: Callable[[], tuple[str, ...]]
    must_follow: tuple[int, ...]
    skip_reason: Callable[[], str | None]


class PipelineHaltedError(Exception):
    """Raised when a stop-level gate fails.

    Names the step and the module that stopped. Later steps do not run, because each
    one builds on the output of the last and a failed gate means that output is not
    trustworthy.
    """


def holdout_reads() -> list[dict[str, object]]:
    """Return every recorded holdout read; empty before the first one."""
    return read_usage_log(holdout_usage_path())


def _require_files(paths: tuple[Path, ...], reason: str) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise PipelineHaltedError(f"{reason}; missing {', '.join(missing)}")


def frozen_model_skip_reason() -> str | None:
    """Return why training must be skipped, or None when it may run.

    Raises:
        PipelineHaltedError: If the holdout was read but the frozen artifacts are gone,
            since retraining now would silently replace the evaluated model.
    """
    reads = holdout_reads()
    if not reads:
        return None
    artifacts = tuple(
        path
        for configuration in CONFIGURATIONS
        for path in (
            calibrated_model_path(FEATURE_VERSION, configuration),
            threshold_selection_path(FEATURE_VERSION, configuration),
        )
    )
    _require_files(artifacts, "The holdout was read but the frozen model is incomplete")
    return f"model frozen since the holdout read at {reads[0].get('read_at')}"


def serving_modules() -> tuple[str, ...]:
    """Return the step 8 modules, with the holdout evaluation only before its first read.

    Raises:
        PipelineHaltedError: If the holdout was read but its outputs are missing; reading
            it again to rebuild them would spend a second read.
    """
    if not holdout_reads():
        return (*DASHBOARD_INPUT_MODULES, *HOLDOUT_EVALUATION_MODULES, *SERVING_MODULES)
    _require_files(
        (
            holdout_results_path(),
            fairness_results_path(),
            shap_global_path(EXPLAINED_CONFIGURATION),
        ),
        "The holdout was read but its evaluation outputs are missing",
    )
    logger.info("Holdout already read; reusing the frozen evaluation outputs")
    return (*DASHBOARD_INPUT_MODULES, *SERVING_MODULES)


def _never_skip() -> str | None:
    return None


def _fixed_modules(number: int) -> Callable[[], tuple[str, ...]]:
    def modules() -> tuple[str, ...]:
        return STEP_MODULES[number]

    return modules


def build_steps() -> tuple[PipelineStep, ...]:
    """Assemble the eight steps with their modules and dependencies."""
    steps = []
    for number, name, description in STEP_ORDER:
        is_serving = number == LAST_STEP
        steps.append(
            PipelineStep(
                number=number,
                name=name,
                description=description,
                modules=serving_modules if is_serving else _fixed_modules(number),
                must_follow=() if number == FIRST_STEP else (number - 1,),
                skip_reason=frozen_model_skip_reason if number == TRAINING_STEP else _never_skip,
            )
        )
    built = tuple(steps)
    assert_ordering(built)
    return built


def assert_ordering(steps: tuple[PipelineStep, ...]) -> None:
    """Assert the declared dependencies form a valid order.

    Raises:
        ValueError: If a step precedes one of its dependencies, or if step 5 does not
            depend on step 4.
    """
    for step in steps:
        later = [dependency for dependency in step.must_follow if dependency >= step.number]
        if later:
            raise ValueError(f"Step {step.number} {step.name} depends on later steps {later}")
    split_step, feature_step = CRITICAL_ORDERING
    feature = next((step for step in steps if step.number == feature_step), None)
    if feature is None or split_step not in feature.must_follow:
        raise ValueError(
            f"Step {feature_step} (features) must follow step {split_step} (holdout split): "
            "aggregating before the split leaks the holdout into training"
        )


def run_module(module_name: str) -> None:
    """Run one module's entry point and turn a non-zero exit into a halt.

    Raises:
        PipelineHaltedError: If the module exits with a non-zero status, which is how
            every gate in the project reports a failure.
    """
    entry_point = importlib.import_module(module_name).main
    try:
        entry_point()
    except SystemExit as error:
        if error.code not in SUCCESS_EXIT_CODES:
            raise PipelineHaltedError(
                f"{module_name} stopped with exit code {error.code}"
            ) from error


def run_step(step: PipelineStep) -> float:
    """Run one step and return its elapsed seconds; zero when it is skipped.

    Raises:
        PipelineHaltedError: If any module of the step fails its gate.
    """
    reason = step.skip_reason()
    if reason is not None:
        logger.info("Step %s %s skipped: %s", step.number, step.name, reason)
        return 0.0
    logger.info("Step %s %s started: %s", step.number, step.name, step.description)
    started = time.perf_counter()
    for module_name in step.modules():
        try:
            run_module(module_name)
        except PipelineHaltedError as error:
            raise PipelineHaltedError(f"Step {step.number} {step.name}: {error}") from error
    elapsed = time.perf_counter() - started
    logger.info("Step %s %s finished in %.1f seconds", step.number, step.name, elapsed)
    return elapsed


def run_from(start_step: int = FIRST_STEP, stop_step: int = LAST_STEP) -> dict[int, float]:
    """Run a contiguous range of steps.

    Args:
        start_step: First step to run.
        stop_step: Last step to run.

    Returns:
        Step number to elapsed seconds, zero for a skipped step.

    Raises:
        ValueError: If the range is empty or outside 1 to 8.
        PipelineHaltedError: If the run would start past the split without a split, or
            if a gate fails.
    """
    if not FIRST_STEP <= start_step <= stop_step <= LAST_STEP:
        raise ValueError(
            f"Step range {start_step} to {stop_step} must lie within {FIRST_STEP} to {LAST_STEP}"
        )
    if start_step >= FEATURE_STEP and not holdout_ids_path().is_file():
        raise PipelineHaltedError(
            f"Cannot start at step {start_step}: the holdout identifier file from step 4 "
            f"does not exist at {holdout_ids_path()}"
        )
    selected = [step for step in build_steps() if start_step <= step.number <= stop_step]
    return {step.number: run_step(step) for step in selected}
