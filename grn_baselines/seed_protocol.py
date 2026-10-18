"""Fixed PSPF formal 20-seed roster for a matched Wu benchmark.

The order is taken from PSPF/frozen_inputs/formal_seed_registry_20261015.json.
It is fixed BEFORE performance inspection; no result-dependent seed selection.
"""
from __future__ import annotations

from .contracts import HardContractError

FORMAL_ROSTER_ID = "pspf-formal-20seed-consensus-20261015-v1"
FORMAL_SEEDS = (871309984,425820173,1802693135,2140676378,1863846046,516236846,1148663122,73239175,162877751,379107766,1365527658,310243287,400062387,2133168738,221341237,1024576526,520796803,279015079,503521565,2054945010)
FORMAL_PROTOCOL = "wu-formal-v1629-matched-20seed-v1"


def validate_formal_seeds(seeds: object) -> tuple[int, ...]:
    if (not isinstance(seeds, list) or len(seeds) != 20
            or any(type(value) is not int for value in seeds)
            or tuple(seeds) != FORMAL_SEEDS):
        raise HardContractError(
            "formal matched benchmark requires the exact ordered 20-seed PSPF "
            f"registry {FORMAL_ROSTER_ID}: {list(FORMAL_SEEDS)}"
        )
    return FORMAL_SEEDS
