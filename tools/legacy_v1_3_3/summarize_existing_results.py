#!/usr/bin/env python
"""Audit and combine corrected GENELink with archived GRNBoost2/PMF-GRN; no training."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from grn_baselines.config import load_config, output_dir
from grn_baselines.contracts import HardContractError, atomic_json, atomic_table, sha256_file
from grn_baselines.pspf_bridge import build_wu_pspf_contract, resolve_pspf_joint_repeated_result
from grn_baselines.regression import audit_historical_difference
from grn_baselines.reporting import read_seed_metrics, write_baseline_performance
from grn_baselines.runner import (
    _fairness_audit, _post_run_fairness_checks, _formal_output_audit, _code_hash,
    _project_root, _write_historical_difference_table,
)


def summarize(config_path: Path, genelink_results: Path, archived_results: Path) -> Path:
    config, resolved = load_config(config_path)
    destination = output_dir(config, resolved)
    sources = [(genelink_results.resolve(), ("GENELink",)),
               (archived_results.resolve(), ("GRNBoost2", "PMF-GRN"))]
    if destination.exists() and any(destination.iterdir()):
        raise HardContractError(f"summary requires a new empty output directory: {destination}")
    for source, _ in sources:
        if destination == source or source in destination.parents or destination in source.parents:
            raise HardContractError("summary output must be independent of all source result directories")
    contract = build_wu_pspf_contract(config, resolved)
    pspf = resolve_pspf_joint_repeated_result(contract)
    metric_blocks, score_blocks, records, lineage = [], [], {}, []
    manifests = []
    for source, methods in sources:
        manifest_path = source / "audit/run_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("execution_status") not in {"COMPLETE", "PARTIAL"}:
            raise HardContractError(f"source result manifest is not complete for its scope: {source}")
        audit = _post_run_fairness_checks(contract, source, selected_methods=methods)
        if audit["status"] not in {"PASS", "PASS_PARTIAL"}:
            raise HardContractError(f"existing result audit failed for {source}: {audit}")
        for key, value in contract.hashes.items():
            if manifest.get("contract_hashes", {}).get(key) != value:
                raise HardContractError(f"existing result contract differs for {source}: {key}")
        if manifest.get("seeds") != [17, 42, 101]:
            raise HardContractError(f"existing result seed protocol differs: {source}")
        for method in methods:
            section = {"GENELink": "genelink", "GRNBoost2": "grnboost2", "PMF-GRN": "pmf_grn"}[method]
            if manifest.get("config", {}).get(section) != config.get(section):
                raise HardContractError(f"existing result training configuration differs for {method}")
        metrics_path = source / "audit/baseline_seed_metrics.tsv"
        scores_path = source / "audit/sealed_test_scores.tsv.gz"
        metrics = read_seed_metrics(metrics_path)
        scores = pd.read_csv(scores_path, sep="\t")
        metric_blocks.append(metrics.loc[metrics["method"].isin(methods)])
        score_blocks.append(scores.loc[scores["method"].isin(methods)])
        records.update({key: value for key, value in manifest["method_seed_runs"].items() if key.split("/", 1)[0] in methods})
        lineage.append({"path": str(source), "methods": list(methods), "training_performed_by_summary": False,
                        "result_role": "corrected_genelink" if methods == ("GENELink",) else "retained_archive",
                        "code_hash": manifest.get("code_hash"), "execution_status": manifest.get("execution_status"),
                        "sha256": {"manifest": sha256_file(manifest_path), "metrics": sha256_file(metrics_path), "scores": sha256_file(scores_path)},
                        "audit": audit})
        manifests.append(manifest)
    for key in ("sha256", "cell_manifest_sha256", "gene_manifest_sha256"):
        old = manifests[1].get("inputs", {}).get("cogaps", {}).get(key)
        new = manifests[0].get("inputs", {}).get("cogaps", {}).get(key)
        if not old or old != new:
            raise HardContractError(f"source expression input identity differs: {key}")
    destination.mkdir(parents=True, exist_ok=True)
    metrics = pd.concat(metric_blocks, ignore_index=True).sort_values(["method", "seed"], kind="mergesort")
    scores = pd.concat(score_blocks, ignore_index=True)
    atomic_table(metrics, destination / "audit/baseline_seed_metrics.tsv")
    score_path = destination / "audit/sealed_test_scores.tsv.gz"
    scores.to_csv(score_path, sep="\t", index=False, compression="gzip", lineterminator="\n")
    write_baseline_performance(metrics, contract, destination)
    manifest = copy.deepcopy(manifests[1])
    manifest.pop("pspf_v1623", None)
    manifest.pop("v1_2_regression", None)
    manifest.pop("partial_method", None)
    manifest.update({
        "delivery_version": "1.3.3", "execution_status": "COMPLETE", "execution_kind": "consolidated_existing_results",
        "training_performed": False, "config_path": str(resolved), "config": config,
        "code_hash": _code_hash(_project_root()), "method_seed_runs": records, "result_sources": lineage,
        "frozen_pspf_contract_snapshot": {"path": str(contract.snapshot.snapshot_root), "source_version": "1.6.29",
                                          "canonical_snapshot_sha256": contract.snapshot.manifest["canonical_snapshot_sha256"]},
        "pspf_v1629": {**pspf, "metrics_path": pspf["path"], "metrics_sha256": sha256_file(pspf["path"])},
    })
    historical = audit_historical_difference(config, destination, resolved)
    manifest["historical_comparison"] = {
        **historical,
        "difference_table": _write_historical_difference_table(historical, destination),
    }
    if not manifest.get("formal_artifacts"):
        manifest["formal_artifacts"] = {
            "performance_table": "comparison/baseline_performance.tsv", "seed_metrics": "audit/baseline_seed_metrics.tsv",
            "sealed_test_scores": "audit/sealed_test_scores.tsv.gz", "metric_differences": "audit/baseline_metric_differences.tsv",
            "fairness_audit": "audit/baseline_fairness_audit.json", "run_manifest": "audit/run_manifest.json",
        }
    atomic_json(manifest, destination / "audit/run_manifest.json")
    fairness = _fairness_audit(contract, destination)
    atomic_json(fairness, destination / "audit/baseline_fairness_audit.json")
    if fairness["status"] != "PASS":
        raise HardContractError(f"consolidated existing result audit failed: {fairness}")
    manifest["fairness_audit_status"] = "PASS"
    manifest["formal_output_allowlist"] = _formal_output_audit(destination)
    if manifest["formal_output_allowlist"]["status"] != "PASS":
        raise HardContractError("consolidated existing result output allowlist failed")
    atomic_json(manifest, destination / "audit/run_manifest.json")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--genelink-results", required=True, type=Path)
    parser.add_argument("--archived-results", required=True, type=Path)
    args = parser.parse_args()
    try:
        destination = summarize(args.config, args.genelink_results, args.archived_results)
    except (HardContractError, OSError, ValueError) as exc:
        print(f"SUMMARY_FAIL: {exc}")
        return 2
    print(f"SUMMARY_PASS {destination}; training_performed=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
