import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from grn_baselines.contracts import HardContractError, edge_hash
from grn_baselines.evaluation.common_evaluator import evaluate_edges
from grn_baselines.reporting import SEALED_SCORE_COLUMNS, SEED_METRIC_COLUMNS
from grn_baselines.regression import audit_historical_difference
from test_pspf_repeated import repeated_case, make_bridge_fixture, dump

pytestmark = pytest.mark.external


def load_tool(name):
    path = Path(__file__).resolve().parents[1] / "tools" / "legacy_v1_3_3" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_results(path, contract, methods, config, *, partial=False, shift=0):
    metrics, scores, records = [], [], {}
    for method in methods:
        for seed in (17, 42, 101):
            values = np.random.default_rng(seed + shift).random(len(contract.test_eval_edges))
            result = evaluate_edges(contract.test_eval_labels, values, model_name=method, split_name="test", precision_k=100)
            metric = {"method": method, "seed": seed, "test_AUPRC": result["AUPRC"], "test_AUROC": result["AUROC"],
                      "selected_epoch": 3 if method != "GRNBoost2" else "NA",
                      "best_development_AUPRC": 0.1 if method != "GRNBoost2" else "NA",
                      "test_evaluation_sha256": contract.hashes["test_evaluation_sha256"]}
            metrics.append(metric)
            frame = contract.names_for_edges(contract.test_eval_edges)
            frame["edge_id"] = np.arange(len(frame))
            frame["label"] = contract.test_eval_labels
            frame["score"] = values
            frame["method"], frame["seed"] = method, seed
            scores.append(frame[list(SEALED_SCORE_COLUMNS)])
            records[f"{method}/seed_{seed}"] = {
                "run_seed": seed, "development_selection": {"selected_epoch": 3},
                "final_refit": {"final_fit_epochs": 3, "final_fit_seed": seed, "final_fit_uses_development_evaluation": False},
            }
    (path / "audit").mkdir(parents=True)
    pd.DataFrame(metrics, columns=SEED_METRIC_COLUMNS).to_csv(path / "audit/baseline_seed_metrics.tsv", sep="\t", index=False)
    pd.concat(scores).to_csv(path / "audit/sealed_test_scores.tsv.gz", sep="\t", index=False, compression="gzip")
    manifest = {"execution_status": "PARTIAL" if partial else "COMPLETE", "method_seed_runs": records,
                "contract_hashes": contract.hashes, "config": config, "seeds": [17, 42, 101], "code_hash": "synthetic-fixture",
                "inputs": {"cogaps": {"sha256": "a" * 64, "cell_manifest_sha256": "b" * 64, "gene_manifest_sha256": "c" * 64}},
                "pspf_v1623": {"source_version": "1.6.23"}}
    if partial:
        manifest["partial_method"] = "genelink"
    dump(manifest, path / "audit/run_manifest.json")


@pytest.fixture
def summary_case(repeated_case, tmp_path):
    contract = make_bridge_fixture(repeated_case, tmp_path)
    config = {**contract.baseline_config, "delivery_version": "1.3.3",
              "pspf_v1629_eval_revision_dir": str(tmp_path / "evaluation_revision"),
              "output_dir": str(tmp_path / "summary"), "python_executable": "python",
              "cogaps_input_h5ad": "unused.h5ad", "wu_preprocessing_root": "unused", "wu_raw_data_root": "unused",
              "human_tf_csv": "unused.csv", "third_party_paths": {}, "genelink": {}, "grnboost2": {}, "pmf_grn": {}}
    config_path = tmp_path / "summary_config.json"
    dump(config, config_path)
    old, new = tmp_path / "old", tmp_path / "new"
    write_results(old, contract, ("GENELink", "GRNBoost2", "PMF-GRN"), config)
    write_results(new, contract, ("GENELink",), config, partial=True, shift=1)
    return contract, config, config_path, old, new


def test_existing_results_summary_runs_without_training(summary_case):
    contract, config, config_path, old, new = summary_case
    tool = load_tool("summarize_existing_results")
    before = {str(p): p.read_bytes() for root in (old, new) for p in root.rglob("*") if p.is_file()}
    output = tool.summarize(config_path, new, old)
    table = pd.read_csv(output / "comparison/baseline_performance.tsv", sep="\t")
    assert table.n_runs.tolist() == [3, 3, 3, 3]
    manifest = json.loads((output / "audit/run_manifest.json").read_text())
    assert manifest["training_performed"] is False
    assert manifest["execution_kind"] == "consolidated_existing_results"
    assert "pspf_v1623" not in manifest
    assert manifest["pspf_v1629"]["seeds"] == [17, 42, 101]
    assert manifest["fairness_audit_status"] == "PASS"
    assert [r["result_role"] for r in manifest["result_sources"]] == ["corrected_genelink", "retained_archive"]
    assert all(Path(name).read_bytes() == data for name, data in before.items())
    report = audit_historical_difference({"historical_reference_results_dir": str(old)}, output, config_path)
    assert report["status"] == "PASS"
    assert any(row["test_AUPRC_delta_new_minus_old"] != 0 for row in report["per_seed_differences"])


@pytest.mark.parametrize("field", ["split", "expression", "settings", "missing_seed", "labels"])
def test_summary_rejects_incompatible_sources(summary_case, field):
    contract, config, config_path, old, new = summary_case
    manifest_path = new / "audit/run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if field == "split":
        manifest["contract_hashes"]["split_sha256"] = "x"
    elif field == "expression":
        manifest["inputs"]["cogaps"]["sha256"] = "x"
    elif field == "settings":
        manifest["config"]["genelink"] = {"epochs": 999}
    elif field == "missing_seed":
        path = new / "audit/baseline_seed_metrics.tsv"
        frame = pd.read_csv(path, sep="\t", keep_default_na=False).iloc[:-1]
        frame.to_csv(path, sep="\t", index=False)
    else:
        path = new / "audit/sealed_test_scores.tsv.gz"
        frame = pd.read_csv(path, sep="\t")
        frame.loc[0, "label"] = 0
        frame.to_csv(path, sep="\t", index=False, compression="gzip")
    dump(manifest, manifest_path)
    with pytest.raises(HardContractError):
        load_tool("summarize_existing_results").summarize(config_path, new, old)
    assert not Path(config["output_dir"]).exists()


def test_historical_difference_rejects_changed_labels(summary_case):
    contract, config, config_path, old, new = summary_case
    output = load_tool("summarize_existing_results").summarize(config_path, new, old)
    path = old / "audit/sealed_test_scores.tsv.gz"
    frame = pd.read_csv(path, sep="\t")
    frame.loc[0, "label"] = 0
    frame.to_csv(path, sep="\t", index=False, compression="gzip")
    with pytest.raises(HardContractError, match="order/labels"):
        audit_historical_difference({"historical_reference_results_dir": str(old)}, output, config_path)


def test_unconfigured_historical_reference_is_explicit(tmp_path):
    assert audit_historical_difference({}, tmp_path, tmp_path / "config.json")["status"] == "NOT_CONFIGURED"
