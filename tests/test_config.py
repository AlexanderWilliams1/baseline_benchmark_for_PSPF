"""Configuration regression tests for direct-path templates and strict variable expansion."""
from pathlib import Path
import json

import pytest

from grn_baselines.config import load_config
from grn_baselines.contracts import HardContractError


def test_direct_path_example_has_no_environment_tokens_and_preserves_formal_protocol(tmp_path):
    root = Path(__file__).resolve().parents[1]
    example = root / "config" / "baseline_config.example.json"
    text = example.read_text(encoding="utf-8")
    assert "${WU_BASELINE_" not in text
    payload = json.loads(text)
    assert payload["delivery_version"] == "1.4.0"
    assert len(payload["seeds"]) == 20
    assert payload["benchmark_protocol"] == "wu-formal-v1629-matched-20seed-v1"
    assert payload["cell_metadata_csv"].endswith("/cell_metadata.csv")
    assert payload["raw_cells_file"] == "Cells.csv"
    # Only the example's output root is rebased for validation in any checkout.
    # Use tmp_path to avoid writing a local config into the tracked checkout.
    # load_config derives the checkout root from config_path.parents[1].
    tmp_config_dir = tmp_path / "checkout" / "config"
    tmp_config_dir.mkdir(parents=True)
    payload["output_dir"] = str(tmp_config_dir.parent / "results")
    temp = tmp_config_dir / "baseline_config.local.json"
    temp.write_text(json.dumps(payload), encoding="utf-8")
    parsed, _ = load_config(temp)
    assert parsed["output_dir"] == payload["output_dir"]


def test_missing_environment_variable_fails_before_training(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    payload = json.loads((root / "config" / "baseline_config.example.json").read_text(encoding="utf-8"))
    payload["cogaps_input_h5ad"] = "${WU_BASELINE_COGAPS_H5AD}"
    payload["output_dir"] = str(tmp_path / "results")
    local = tmp_path / "config" / "baseline_config.local.json"
    local.parent.mkdir()
    local.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.delenv("WU_BASELINE_COGAPS_H5AD", raising=False)
    with pytest.raises(HardContractError, match="WU_BASELINE_COGAPS_H5AD"):
        load_config(local)


def test_environment_expansion_remains_supported_in_local_configs(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    payload = json.loads((root / "config" / "baseline_config.example.json").read_text(encoding="utf-8"))
    payload["cogaps_input_h5ad"] = "${WU_BASELINE_COGAPS_H5AD}"
    payload["output_dir"] = str(tmp_path / "results")
    local = tmp_path / "config" / "baseline_config.local.json"
    local.parent.mkdir()
    local.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("WU_BASELINE_COGAPS_H5AD", "/tmp/dummy/cogaps.h5ad")
    parsed, _ = load_config(local)
    assert parsed["cogaps_input_h5ad"] == "/tmp/dummy/cogaps.h5ad"


def test_genelink_final_parallel_workers_accept_23_and_reject_invalid(tmp_path):
    root = Path(__file__).resolve().parents[1]
    original = json.loads((root / "config" / "baseline_config.example.json").read_text(encoding="utf-8"))
    config_dir = tmp_path / "checkout" / "config"
    config_dir.mkdir(parents=True)
    original["output_dir"] = str(config_dir.parent / "results_genelink")
    config_path = config_dir / "baseline_config.genelink.local.json"
    original["parallel_workers"] = 23
    config_path.write_text(json.dumps(original), encoding="utf-8")
    loaded, _ = load_config(config_path)
    assert loaded["parallel_workers"] == 23
    for value in (0, -1, True, 2.5):
        original["parallel_workers"] = value
        config_path.write_text(json.dumps(original), encoding="utf-8")
        with pytest.raises(HardContractError, match="parallel_workers"):
            load_config(config_path)
