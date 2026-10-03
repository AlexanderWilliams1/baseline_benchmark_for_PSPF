import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from grn_baselines.contracts import HardContractError, sha256_file
from grn_baselines.evaluation.common_evaluator import evaluate_edges
from grn_baselines.frozen_contract import load_frozen_contract
from grn_baselines.pspf_bridge import build_wu_pspf_contract, resolve_pspf_joint_repeated_result
from grn_baselines.pspf_repeated import audit_repeated_joint
from grn_baselines.reporting import write_baseline_performance, SEED_METRIC_COLUMNS


def dump(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


@pytest.fixture
def repeated_case(tmp_path):
    # The archived arrays provide a realistic evaluation population; all scores
    # and source manifests below are synthetic test fixtures, never study data.
    archived = Path(__file__).resolve().parents[1] / "frozen_contracts/wu_2021_pspf_v1.6.23"
    contract = load_frozen_contract(archived, expected_version="1.6.23")
    root = tmp_path / "repeated_seed_benchmark"
    root.mkdir()
    rows = []
    for seed in (17, 42, 101):
        run = root / "runs" / f"seed_{seed}"
        scores = np.random.default_rng(seed).random(len(contract.test_eval_edges))
        predictions = pd.DataFrame(contract.test_eval_edges, columns=["source_id", "target_id"])
        predictions["label"] = contract.test_eval_labels
        predictions["score_joint"] = scores
        prediction_path = run / "view_a/deterministic_models/sealed_test_predictions.tsv"
        prediction_path.parent.mkdir(parents=True)
        predictions.to_csv(prediction_path, sep="\t", index=False)
        metrics = evaluate_edges(contract.test_eval_labels, scores, model_name="joint", split_name="test", precision_k=100)
        config_path = run / "run_config.used.json"
        dump({"training": {"seed": seed}}, config_path)
        dump({"status": "COMPLETE", "release_version": "1.6.28", "cohort": "wu_2021", "seed": seed,
              "pi_run": 0.05, "config_sha256": sha256_file(config_path),
              "frozen_hyperparameters_sha256": "a" * 64,
              **{key: contract.hashes[key] for key in ("candidate_sha256", "split_sha256", "gene_index_sha256", "tf_census_sha256")}}, run / "run_manifest.json")
        dump({"epoch_rules": {"joint": 20}, "frozen_hyperparameters_sha256": "a" * 64}, run / "view_a/view_a_manifest.json")
        rows.append({"seed": seed, "model": "joint", "AUPRC": metrics["AUPRC"], "AUROC": metrics["AUROC"],
                     "heldout_positive_count": 13, "test_unlabeled_count": 8233,
                     "test_hash": contract.hashes["test_evaluation_sha256"], "candidate_hash": contract.hashes["candidate_sha256"],
                     "frozen_hyperparameters_sha256": "a" * 64, "effective_final_epoch_count": 20,
                     "completion_status": "COMPLETE", "repeated_benchmark_seed": True})
    path = root / "repeated_seed_metrics.tsv"
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
    return SimpleNamespace(path=path, contract=contract, root=root)


def audit(case):
    return audit_repeated_joint(case.path, case.contract.test_eval_edges, case.contract.test_eval_labels, case.contract.hashes)


def test_three_joint_runs_use_mean_and_sample_sd(repeated_case):
    audit_rows, summary, files = audit(repeated_case)
    raw = pd.read_csv(repeated_case.path, sep="\t")
    assert summary["n_runs"] == 3
    assert summary["seeds"] == [17, 42, 101]
    assert summary["primary_seed_excluded"] is True
    assert summary["AUPRC_mean"] == pytest.approx(raw.AUPRC.mean())
    assert summary["AUPRC_sd_sample"] == pytest.approx(raw.AUPRC.std(ddof=1))
    assert summary["AUROC_sd_sample"] == pytest.approx(raw.AUROC.std(ddof=1))
    assert audit_rows.status.tolist() == ["PASS"] * 3
    assert len(files) == 13


@pytest.mark.parametrize("change", ["primary_seed", "missing_seed", "duplicate_seed", "wrong_model", "candidate_hash", "test_hash", "positive_count", "unlabeled_count", "nonfinite_metric", "incomplete", "not_repeated", "epoch", "hyperparameters"])
def test_repeated_metrics_fail_closed(repeated_case, change):
    frame = pd.read_csv(repeated_case.path, sep="\t")
    if change == "primary_seed":
        frame.loc[0, "seed"] = 4217
    elif change == "missing_seed":
        frame = frame.iloc[:-1]
    elif change == "duplicate_seed":
        frame = pd.concat([frame, frame.iloc[:1]])
    elif change == "wrong_model":
        frame.loc[0, "model"] = "cp_eds"
    elif change == "candidate_hash":
        frame.loc[0, "candidate_hash"] = "b" * 64
    elif change == "test_hash":
        frame.loc[0, "test_hash"] = "b" * 64
    elif change == "positive_count":
        frame.loc[0, "heldout_positive_count"] = 12
    elif change == "unlabeled_count":
        frame.loc[0, "test_unlabeled_count"] = 8232
    elif change == "nonfinite_metric":
        frame.loc[0, "AUPRC"] = np.nan
    elif change == "incomplete":
        frame.loc[0, "completion_status"] = "FAILED"
    elif change == "not_repeated":
        frame.loc[0, "repeated_benchmark_seed"] = False
    elif change == "epoch":
        frame.loc[0, "effective_final_epoch_count"] = 19
    elif change == "hyperparameters":
        frame.loc[0, "frozen_hyperparameters_sha256"] = "b" * 64
    frame.to_csv(repeated_case.path, sep="\t", index=False)
    with pytest.raises(HardContractError):
        audit(repeated_case)


@pytest.mark.parametrize("change", ["labels", "edge_order", "fractional_label", "scores", "metrics", "release", "split", "config_seed", "epoch"])
def test_prediction_and_source_provenance_fail_closed(repeated_case, change):
    run = repeated_case.root / "runs/seed_17"
    if change in {"labels", "fractional_label", "edge_order", "scores"}:
        path = run / "view_a/deterministic_models/sealed_test_predictions.tsv"
        frame = pd.read_csv(path, sep="\t")
        if change == "labels":
            frame.loc[0, "label"] = 0
        elif change == "fractional_label":
            frame["label"] = frame["label"].astype(float)
            frame.loc[0, "label"] = 1.2
        elif change == "edge_order":
            frame = frame.iloc[::-1]
        else:
            frame.loc[0, "score_joint"] = np.inf
        frame.to_csv(path, sep="\t", index=False)
    elif change == "metrics":
        frame = pd.read_csv(repeated_case.path, sep="\t")
        frame.loc[0, "AUPRC"] += 0.1
        frame.to_csv(repeated_case.path, sep="\t", index=False)
    elif change == "config_seed":
        dump({"training": {"seed": 42}}, run / "run_config.used.json")
    elif change == "epoch":
        path = run / "view_a/view_a_manifest.json"
        value = json.loads(path.read_text())
        value["epoch_rules"]["joint"] = 19
        dump(value, path)
    else:
        path = run / "run_manifest.json"
        value = json.loads(path.read_text())
        value["release_version" if change == "release" else "split_sha256"] = "1.6.23" if change == "release" else "b" * 64
        dump(value, path)
    with pytest.raises(HardContractError):
        audit(repeated_case)


def make_bridge_fixture(case, tmp_path):
    snapshot = tmp_path / "snapshot"
    shutil.copytree(case.contract.snapshot_root, snapshot)
    audit_rows, summary, files = audit(case)
    shutil.copyfile(case.path, snapshot / "repeated_seed_metrics.tsv")
    audit_rows.to_csv(snapshot / "repeated_joint_evaluation_audit.tsv", sep="\t", index=False)
    root = tmp_path / "v1.6.28"
    primary = root / "cohort_runs/wu_2021"
    primary.mkdir(parents=True)
    prepared = tmp_path / "synthetic_input.tsv"
    prepared.write_text("fixture\n")
    artifact_paths = {
        "run_config.generated.json": primary / "run_config.generated.json",
        "frozen_asset_hashes.json": primary / "results/frozen_inputs/frozen_asset_hashes.json",
        "sealed_test_metrics.tsv": primary / "results/view_a/deterministic_models/sealed_test_metrics.tsv",
        "sealed_test_predictions.tsv": primary / "results/view_a/deterministic_models/sealed_test_predictions.tsv",
        "primary_view_a_manifest.json": primary / "results/view_a/view_a_manifest.json",
        "prepared_inputs_manifest.json": primary / "prepared_inputs/prepared_inputs_manifest.json",
        "release_manifest.json": root / "v1_6_28_release_manifest.json",
    }
    manifest = json.loads((snapshot / "manifest.json").read_text())
    dump({"study": {"cohort": "wu_2021"}, "training": {"seed": 4217}, "inputs": {"fixture": str(prepared)}}, artifact_paths["run_config.generated.json"])
    dump({"epoch_rules": {"joint": 20}, "frozen_hyperparameters_sha256": "a" * 64}, artifact_paths["primary_view_a_manifest.json"])
    dump(manifest["frozen_asset_hashes"], artifact_paths["frozen_asset_hashes.json"])
    predictions = pd.DataFrame(case.contract.test_eval_edges, columns=["source_id", "target_id"])
    predictions["label"] = case.contract.test_eval_labels
    artifact_paths["sealed_test_predictions.tsv"].parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(artifact_paths["sealed_test_predictions.tsv"], sep="\t", index=False)
    dump({"release_version": "1.6.28", "status": "COMPLETE", "repeated_benchmark_seeds": [17, 42, 101]}, artifact_paths["release_manifest.json"])
    for name in ("sealed_test_metrics.tsv", "prepared_inputs_manifest.json"):
        path = artifact_paths[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic fixture\n")
    zip_path = root / "synthetic.zip"
    zip_path.write_bytes(b"synthetic source fixture")
    manifest.update({"pspf_source_version": "1.6.28", "repeated_joint_result_contract": summary,
                     "repeated_source_artifact_hashes": files,
                     "source_artifact_hashes": {name: sha256_file(path) for name, path in artifact_paths.items()},
                     "prepared_input_sha256": {"fixture": sha256_file(prepared)},
                     "pspf_source_zip": {"name": zip_path.name, "sha256": sha256_file(zip_path)}})
    for name in ("repeated_seed_metrics.tsv", "repeated_joint_evaluation_audit.tsv"):
        manifest["files"][name] = sha256_file(snapshot / name)
    payload = {key: manifest[key] for key in ("semantic", "repeated_joint_result_contract", "repeated_source_artifact_hashes")}
    manifest["canonical_snapshot_sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    dump(manifest, snapshot / "manifest.json")
    cfg = {"cohort": "Wu_2021", "seeds": [17, 42, 101], "pspf_contract_snapshot": str(snapshot),
           "pspf_v1628_frozen_root": str(root), "pspf_v1628_repeated_seed_metrics": str(case.path),
           "pspf_v1628_eval_revision_dir": str(tmp_path / "evaluation_revision")}
    return build_wu_pspf_contract(cfg, tmp_path / "config.json")


def test_bridge_and_reporting_include_three_runs(repeated_case, tmp_path):
    contract = make_bridge_fixture(repeated_case, tmp_path)
    resolved = resolve_pspf_joint_repeated_result(contract)
    assert resolved["n_runs"] == 3 and resolved["AUPRC_SD"] > 0
    rows = [{"method": method, "seed": seed, "test_AUPRC": 0.01, "test_AUROC": 0.6,
             "selected_epoch": "NA", "best_development_AUPRC": "NA",
             "test_evaluation_sha256": contract.hashes["test_evaluation_sha256"]}
            for method in ("GENELink", "GRNBoost2", "PMF-GRN") for seed in (17, 42, 101)]
    path = write_baseline_performance(pd.DataFrame(rows, columns=SEED_METRIC_COLUMNS), contract, tmp_path / "output")
    table = pd.read_csv(path, sep="\t")
    assert table.n_runs.tolist() == [3, 3, 3, 3]
    assert table.loc[0, "AUPRC_SD"] == pytest.approx(resolved["AUPRC_SD"])
    assert table.loc[0, "AUROC_SD"] == pytest.approx(resolved["AUROC_SD"])


def test_bridge_rejects_changed_artifact_even_if_metrics_match(repeated_case, tmp_path):
    contract = make_bridge_fixture(repeated_case, tmp_path)
    path = repeated_case.root / "runs/seed_17/view_a/deterministic_models/sealed_test_predictions.tsv"
    with path.open("a") as handle:
        handle.write("\n")
    with pytest.raises(HardContractError, match="artifacts differ"):
        resolve_pspf_joint_repeated_result(contract)


def test_runtime_rejects_archived_snapshot_as_v1628():
    root = Path(__file__).resolve().parents[1] / "frozen_contracts/wu_2021_pspf_v1.6.23"
    with pytest.raises(HardContractError, match="v1.6.28"):
        load_frozen_contract(root)
