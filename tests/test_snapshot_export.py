import json
from pathlib import Path

import pytest

from grn_baselines.frozen_contract import load_frozen_contract
from test_pspf_repeated import repeated_case, make_bridge_fixture
from test_existing_results_summary import load_tool

pytestmark = pytest.mark.external


def reconstructed_source(contract):
    root = Path(contract.baseline_config["pspf_v1629_frozen_root"])
    config_path = root / "cohort_runs/wu_2021/run_config.generated.json"
    return {
        "config_path": config_path, "result_root": root / "cohort_runs/wu_2021/results",
        "run_config": json.loads(config_path.read_text()), "gene_index": contract.gene_index,
        "node_table": contract.node_table, "tf_universe": contract.tf_universe,
        "supervision": contract.supervision, "split": contract.split,
        "candidate_universe": contract.candidate_universe,
        "development_prior": contract.development_prior, "final_prior": contract.final_prior,
        "development_edges": contract.development_eval_edges, "development_labels": contract.development_eval_labels,
        "test_edges": contract.test_eval_edges, "test_labels": contract.test_eval_labels,
        "development_audit": contract.development_eval_audit, "test_audit": contract.test_eval_audit,
        "development_mask_audit": contract.development_mask_audit, "final_mask_audit": contract.final_mask_audit,
        "prepared_input_hashes": contract.snapshot.manifest["prepared_input_sha256"],
        **{key: contract.hashes[key] for key in ("split_sha256", "gene_index_sha256", "tf_census_sha256")},
    }


def test_export_roundtrip_and_verify_preserve_read_only_sources(repeated_case, tmp_path, monkeypatch):
    contract = make_bridge_fixture(repeated_case, tmp_path)
    root = Path(contract.baseline_config["pspf_v1629_frozen_root"])
    tool = load_tool("export_frozen_contract")
    monkeypatch.setattr(tool, "_build_contract", lambda _: reconstructed_source(contract))
    before = {str(p): p.read_bytes() for directory in (root, repeated_case.root) for p in directory.rglob("*") if p.is_file()}
    destination = tmp_path / "new_export"
    manifest = tool._export(root, destination, repeated_case.path, root / "synthetic.zip")
    loaded = load_frozen_contract(destination)
    assert loaded.manifest["pspf_source_version"] == "1.6.29"
    assert manifest["repeated_joint_result_contract"]["n_runs"] == 3
    assert "joint_result_contract" not in manifest
    tool._verify(root, destination, repeated_case.path, root / "synthetic.zip")
    assert all(Path(name).read_bytes() == value for name, value in before.items())
    with pytest.raises(RuntimeError, match="overwrite"):
        tool._export(root, destination, repeated_case.path, root / "synthetic.zip")


def test_failed_export_leaves_no_partial_snapshot(repeated_case, tmp_path, monkeypatch):
    contract = make_bridge_fixture(repeated_case, tmp_path)
    root = Path(contract.baseline_config["pspf_v1629_frozen_root"])
    tool = load_tool("export_frozen_contract")
    monkeypatch.setattr(tool, "_build_contract", lambda _: reconstructed_source(contract))
    path = root / "cohort_runs/wu_2021/results/view_a/view_a_manifest.json"
    value = json.loads(path.read_text())
    value["frozen_hyperparameters_sha256"] = "b" * 64
    path.write_text(json.dumps(value))
    destination = tmp_path / "failed_export"
    with pytest.raises(RuntimeError, match="hyperparameters"):
        tool._export(root, destination, repeated_case.path, root / "synthetic.zip")
    assert not destination.exists()
