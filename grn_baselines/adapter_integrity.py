"""Integrity gate for the audited baseline method adapters."""

from __future__ import annotations

from pathlib import Path

from .contracts import HardContractError, sha256_file


V12_ADAPTER_SHA256 = {
    "grnboost2_adapter.py": "79af d586 a16a56f21d28d8d04939633c548b49f10b828ce8388da0daedc1c798".replace(" ", ""),
    "genelink_adapter.py": "cd7a8e37d0c3a4294c54d342f91bbd27da09b54ed035643b1e514e728b75bd11",
    "pmf_grn_adapter.py": "5d51f63628f184de4e98892aae110da4f54b452b76acb7d8a5dfae0174a63983",
}


AUDITED_ADAPTER_SHA256 = {**V12_ADAPTER_SHA256, "genelink_adapter.py": "f9254bf06d97a541e61b1d8b7fa290f7d297047852361bb1d4f13e6bf330c0e1"}


def verify_v12_adapter_integrity(project_root: str | Path | None = None) -> dict[str, str]:
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[1]
    methods = root / "grn_baselines" / "methods"
    observed = {name: sha256_file(methods / name) for name in AUDITED_ADAPTER_SHA256}
    mismatches = {
        name: {"expected": expected, "observed": observed[name]}
        for name, expected in AUDITED_ADAPTER_SHA256.items()
        if observed[name].casefold() != expected.casefold()
    }
    if mismatches:
        raise HardContractError(f"baseline adapter bytes differ from audited correction branch: {mismatches}")
    return observed

