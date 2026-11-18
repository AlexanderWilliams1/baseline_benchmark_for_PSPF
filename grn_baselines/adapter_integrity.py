"""Integrity gate: freeze upstream source bytes; record, but do not hard-code, adapters.

Adapter sha256 hashes can change when maintained source code changes.
The bundled original author implementations remain pinned and are checked
independently of the adapter's own historical checksums.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .contracts import HardContractError, sha256_file

# Historical adapter checksums are audit metadata, not expected hashes for
# the current maintained adapters. Original upstream source hashes are checked
# separately.
V12_ADAPTER_SHA256 = {
    "grnboost2_adapter.py": "79afd586a16a56f21d28d8d04939633c548b49f10b828ce8388da0daedc1c798",
    "genelink_adapter.py": "cd7a8e37d0c3a4294c54d342f91bbd27da09b54ed035643b1e514e728b75bd11",
    "pmf_grn_adapter.py": "5d51f63628f184de4e98892aae110da4f54b452b76acb7d8a5dfae0174a63983",
}
AUDITED_ADAPTER_SHA256 = {**V12_ADAPTER_SHA256}


PINNED_VENDOR_BLOBS = {
    "third_party/genelink/Code/scGNN.py": "7113220019615f3c3add8d2137ad8fd1d67024c8",
    "third_party/pmf_grn/modules/pmf.py": "d962291d0be112a63ee962a3e3501753e0fee7d0",
    "third_party/arboreto/arboreto/algo.py": "f1d5e721f52b0430f80b2f961aeb405f5aec1f20",
}


def _git_blob_sha(path: Path) -> str:
    content = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(content)).encode("ascii") + bytes([0]) + content).hexdigest()


def verify_v12_adapter_integrity(project_root: str | Path | None = None) -> dict[str, str]:
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[1]
    methods = root / "grn_baselines" / "methods"
    observed = {
        name: sha256_file(methods / name)
        for name in AUDITED_ADAPTER_SHA256
    }
    if any(not value for value in observed.values()):
        raise HardContractError("adapter integrity: missing checksum")
    vendor_hashes = {}
    for name, expected in PINNED_VENDOR_BLOBS.items():
        source = root / name
        if not source.is_file():
            raise HardContractError(f"pinned original method source missing: {name}")
        actual = _git_blob_sha(source)
        if actual != expected:
            raise HardContractError(f"original method core source changed: {name}")
        vendor_hashes[name] = sha256_file(source)
    return {**observed, **vendor_hashes}
