"""The single command that reruns everything from raw CSV.

An acceptance criterion: the whole pipeline runs from raw data on a clean machine via
one command, and running it twice produces the same result. Both halves matter. The
one command is reproducibility for someone else; the identical second run is
reproducibility for the author.

The holdout stays read-once without a second command. On a clean machine step 8 reads
it once, after the model is trained; on every later run the read is already recorded,
so training is skipped and the evaluation outputs are reused (see hcr.pipeline.flow).
No flag skips a gate: a gate that can be skipped by a flag will be skipped under time
pressure, which is when it matters most.
"""

from __future__ import annotations

import argparse
import logging
import time
from typing import Final

from hcr.pipeline.flow import FIRST_STEP, LAST_STEP, PipelineHaltedError, run_from

logger = logging.getLogger(__name__)

LOG_FORMAT: Final = "%(asctime)s %(levelname)-8s %(name)s %(message)s"
DEFAULT_START_STEP: Final = FIRST_STEP
DEFAULT_STOP_STEP: Final = LAST_STEP
EXIT_SUCCESS: Final = 0
EXIT_FAILURE: Final = 1
NOISY_LOGGERS: Final = ("matplotlib", "PIL", "urllib3", "alembic", "numba", "shap")


def configure_logging(verbose: bool = False) -> None:
    """Configure the root logger for a pipeline run.

    Timestamps identify the slow step on a later read. The root logger is configured
    here only, never at import time in a library module, so importing hcr does not
    reconfigure a caller's logging.
    """
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, format=LOG_FORMAT)
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the step range and verbosity."""
    parser = argparse.ArgumentParser(description="Run the pipeline from raw CSV to SQL Server.")
    parser.add_argument("--from", dest="start_step", type=int, default=DEFAULT_START_STEP)
    parser.add_argument("--to", dest="stop_step", type=int, default=DEFAULT_STOP_STEP)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the pipeline end to end.

    Returns:
        Zero on success, non-zero when a gate stops the run or the range is invalid,
        so the Makefile and CI both fail correctly.
    """
    arguments = parse_arguments(argv)
    configure_logging(arguments.verbose)
    started = time.perf_counter()
    try:
        durations = run_from(arguments.start_step, arguments.stop_step)
    except (PipelineHaltedError, ValueError):
        logger.exception("Pipeline stopped")
        return EXIT_FAILURE
    for number, seconds in durations.items():
        logger.info("Step %s: %.1f seconds", number, seconds)
    logger.info(
        "Pipeline finished in %.1f seconds; run `make readme` to refresh the README figures",
        time.perf_counter() - started,
    )
    return EXIT_SUCCESS


if __name__ == "__main__":
    raise SystemExit(main())
