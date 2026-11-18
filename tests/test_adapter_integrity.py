"""Verify adapter provenance and the authorized mutable wrapper boundary."""
from grn_baselines.adapter_integrity import AUDITED_ADAPTER_SHA256, verify_v12_adapter_integrity


def test_adapters_are_present_and_hashed():
    observed = verify_v12_adapter_integrity()
    assert set(AUDITED_ADAPTER_SHA256).issubset(observed)
    assert all(len(value) == 64 for value in observed.values())
