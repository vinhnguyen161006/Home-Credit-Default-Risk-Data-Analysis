"""Identifiers shared by more than one pipeline step.

Declared once so the step that writes a table or column and the step that reads it can
never disagree on its name. A value specific to one step stays in that step's module.
"""

from __future__ import annotations

from typing import Final

APPLICATION_TABLE: Final = "application_train"
FLAGS_TABLE: Final = "history_presence_flags"
ID_COLUMN: Final = "SK_ID_CURR"
LABEL_COLUMN: Final = "TARGET"
EXPECTED_APPLICATION_ROWS: Final = 307511
FEATURE_VERSION: Final = "v1"
FEATURE_CONFIGURATION: Final = "full"
FIRST_STAGE: Final = 1
