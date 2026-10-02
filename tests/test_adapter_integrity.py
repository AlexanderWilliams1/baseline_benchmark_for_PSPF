from pathlib import Path

from grn_baselines.adapter_integrity import V12_ADAPTER_SHA256, verify_v12_adapter_integrity


def test_v12_adapters_are_byte_identical():
    observed = verify_v12_adapter_integrity(Path(__file__).resolve().parents[1])
    assert observed == V12_ADAPTER_SHA256
