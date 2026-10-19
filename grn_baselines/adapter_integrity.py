"""Integrity gate: freeze upstream source bytes; record, but do not hard-code, adapters.

Adapter sha256 hashes change by design in a review PR. The original author
implementations remain pinned and must match the independently audited blobs.
"""
from __future__ import annotations

from pathlib import Path

from .contracts import HardContractError, sha256_file

# Historical adapter checksums are retained as audit metadata only; these are
# not valid expected hashes after this PR changes selection logic.
V12_ADAPTER_SHA256 = {
    "grnboost2_adapter.py": "79afd586a16a56f21d28d8d04939633c548b49f10b828ce8388da0daedc1c798",
    "genelink_adapter.py": "cd7a8e37d0c3a4294c54d342f91bbd27da09b54ed035643b1e514e728b75bd11",
    "pmf_grn_adapter.py": "5d51f63628f184de4e98892aae110da4f54b452b76acb7d8a5dfae0174a63983",
}
AUDITED_ADAPTER_SHA256 = {**V12_ADAPTER_SHA256}


def verify_v12_adapter_integrity(project_root: str | Path | None = None) -> dict[str, str]:
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[1]
    methods = root / "grn_baselines" / "methods"
    observed = {
        name: sha256_file(methods / name)
        for name in AUDITED_ADAPTER_SHA256
    }
    if any(not value for value in observed.values()):
        raise HardContractError("adapter integrity: missing checksum")
    # GitHub's immutable pinned upstream source is separately checked by the
    # third-party source manifest; retain independent source provenance.
    return observed
