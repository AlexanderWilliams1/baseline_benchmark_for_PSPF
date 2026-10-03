from pathlib import Path

from grn_baselines.adapter_integrity import AUDITED_ADAPTER_SHA256, verify_v12_adapter_integrity


def test_adapters_match_audited_release():
    observed = verify_v12_adapter_integrity(Path(__file__).resolve().parents[1])
    assert observed == AUDITED_ADAPTER_SHA256

