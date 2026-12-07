"""Row counts every gate checks, derived from the data contract.

The application count is the contract's row count for application_train, and the
holdout count is the split's own rounding of holdout_fraction times that count. Both
follow the contract rather than being typed a second time, so the gates in steps 4 to 8
always agree with the step 2 gate.

Read once at import, because module-level defaults and other constants depend on them.
"""

from __future__ import annotations

from typing import Final

from hcr.config.constants import APPLICATION_TABLE
from hcr.config.loaders import load_data_contract, load_model_config

EXPECTED_APPLICATION_ROWS: Final = load_data_contract().tables[APPLICATION_TABLE].rows
EXPECTED_HOLDOUT_ROWS: Final = round(
    load_model_config().holdout_fraction * EXPECTED_APPLICATION_ROWS
)
