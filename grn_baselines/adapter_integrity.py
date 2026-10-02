"""Hard integrity gate for the untouched v1.2 baseline method adapters."""

from __future__ import annotations

from pathlib import Path

from .contracts import HardContractError, sha256_file


V12_ADAPTER_SHA256 = {
    "grnboost2_adapter.py": "79af d586 a16a56f21d28d8d04939633c548b49f10b828ce8388da0daedc1c798".replace(" ", ""),
    "genelink_adapter.py": "cd7a8e37d0c3a4294c54d342f91bbd27da09b54ed035643b1e514e728b75bd11",
    "pmf_grn_adapter.py": "5d51f63628f184de4e98892aae110da4f54b452b76acb7d8a5dfae0174a63983",
}


def verify_v12_adapter_integrity(project_root: str | Path | None = None) -> dict[str, str]:
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[1]
    methods = root / "grn_baselines" / "methods"
    observed = {name: sha256_file(methods / name) for name in V12_ADAPTER_SHA256}
    mismatches = {
        name: {"expected": expected, "observed": observed[name]}
        for name, expected in V12_ADAPTER_SHA256.items()
        if observed[name].casefold() != expected.casefold()
    }
    if mismatches:
        raise HardContractError(f"baseline adapter bytes differ from audited v1.2 originals: {mismatches}")
    return observed
