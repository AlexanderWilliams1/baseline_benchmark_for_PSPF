import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def external_frozen_contract_root() -> Path:
    value = os.environ.get("WU_BASELINE_TEST_FROZEN_ROOT")
    if not value:
        pytest.fail(
            "external frozen-contract tests require WU_BASELINE_TEST_FROZEN_ROOT; "
            "download and extract the versioned Zenodo frozen-input archive first"
        )
    root = Path(value).expanduser().resolve()
    if not root.is_dir():
        pytest.fail(f"WU_BASELINE_TEST_FROZEN_ROOT is not a directory: {root}")
    return root
