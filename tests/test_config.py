from pathlib import Path

import pytest

from grn_baselines.config import load_config
from grn_baselines.contracts import HardContractError


def test_missing_environment_variable_fails_before_training(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.delenv("WU_BASELINE_COGAPS_H5AD", raising=False)
    with pytest.raises(HardContractError, match="WU_BASELINE_COGAPS_H5AD"):
        load_config(root / "config" / "baseline_config.example.json")


def test_environment_expansion_is_strict_and_machine_paths_stay_out_of_example(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    values = {
        "WU_BASELINE_COGAPS_H5AD": "C:/inputs/cogaps.h5ad",
        "WU_BASELINE_WU_PREPROCESSING_ROOT": "C:/inputs/wu",
        "WU_BASELINE_RAW_UMI_ROOT": "C:/inputs/raw",
        "WU_BASELINE_CELL_METADATA_CSV": "C:/inputs/cells.csv",
        "WU_BASELINE_TF_CSV": "C:/inputs/tfs.csv",
        "WU_BASELINE_PSPF_FROZEN_ROOT": "C:/frozen/v1.6.29",
        "WU_BASELINE_PSPF_REPEATED_METRICS": "C:/frozen/v1.6.29/supplementary/repeated_seed_benchmark/repeated_seed_metrics.tsv",
        "WU_BASELINE_OUTPUT_DIR": str(root / "results" / "test_config"),
        "WU_BASELINE_PYTHON": "C:/python.exe",
        "WU_BASELINE_HISTORICAL_RESULTS_DIR": "C:/results/v13_reference",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    config, _ = load_config(root / "config" / "baseline_config.example.json")
    assert config["pspf_v1629_frozen_root"] == values["WU_BASELINE_PSPF_FROZEN_ROOT"]
    assert "${WU_BASELINE_" in (root / "config" / "baseline_config.example.json").read_text(encoding="utf-8")
