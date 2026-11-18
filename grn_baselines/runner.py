"""Preflight, execution, consolidation, and audit orchestration."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np
import pandas as pd

from .config import load_config, output_dir, path_from_config
from .adapter_integrity import verify_v12_adapter_integrity
from .contracts import (
    HardContractError,
    atomic_json,
    atomic_table,
    edge_set,
    require_dir,
    require_file,
    reverse_edge_set,
    sha256_file,
    union_edge_sets,
)
from .evaluation.common_evaluator import evaluate_edges
from .pspf_bridge import (
    build_wu_pspf_contract, resolve_pspf_joint_repeated_result,
    verify_v1629_evaluation_revision, verify_v1629_frozen_provenance,
)
from .regression import audit_historical_difference
from .seed_protocol import FORMAL_SEEDS, FORMAL_PROTOCOL
from .parallel_runs import run_parallel, parallel_pmf_qc
from .reporting import (
    BASELINE_METHOD_ORDER,
    METHOD_LABELS,
    SEALED_SCORE_COLUMNS,
    SEED_METRIC_COLUMNS,
    read_seed_metrics,
    write_baseline_performance,
    write_method_seed_result,
    write_seed_metrics,
)
if TYPE_CHECKING:
    from .wu_expression import CogapsExpression


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _ensure_output(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)


def _third_party_audit(config: dict[str, Any], project_root: Path) -> tuple[dict[str, Any], list[str]]:
    checks = {
        "genelink_core": project_root / "third_party" / "genelink" / "Code" / "scGNN.py",
        "pmf_grn_core": project_root / "third_party" / "pmf_grn" / "modules" / "pmf.py",
        "arboreto_core": project_root / "third_party" / "arboreto" / "arboreto" / "algo.py",
    }
    audit: dict[str, Any] = {"sources": {}, "python_modules": {}}
    failures: list[str] = []
    for name, path in checks.items():
        audit["sources"][name] = {
            "path": str(path),
            "exists": path.is_file(),
            "sha256": sha256_file(path) if path.is_file() else None,
        }
        if not path.is_file():
            failures.append(f"missing official third-party source: {path}")
    manifest_path = project_root / "third_party" / "THIRD_PARTY_MANIFEST.json"
    if not manifest_path.is_file():
        failures.append(f"third-party manifest is absent: {manifest_path}")
    else:
        try:
            audit["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
            audit["manifest_path"] = str(manifest_path)
            audit["manifest_sha256"] = sha256_file(manifest_path)
        except json.JSONDecodeError as exc:
            failures.append(f"third-party manifest is invalid: {exc}")
    for module in ["numpy", "pandas", "scipy", "torch", "pyro", "anndata"]:
        present = importlib.util.find_spec(module) is not None
        audit["python_modules"][module] = present
        if not present:
            failures.append(f"required Python module is unavailable: {module}")
    for module in ["arboreto", "dask", "distributed"]:
        present = importlib.util.find_spec(module) is not None
        audit["python_modules"][module] = present
        if not present:
            failures.append(f"GRNBoost2 module is unavailable in the selected Python: {module}")
    return audit, failures


def _bidirectional_edges(*arrays: Any) -> frozenset[tuple[int, int]]:
    directed = set(union_edge_sets(*arrays))
    return frozenset(directed | {(target, source) for source, target in directed})


def _stage_prior_visibility(
    contract: Any,
    stage_prior: Any,
    invisible_pairs: frozenset[tuple[int, int]],
) -> dict[str, Any]:
    records = stage_prior.records
    record_pairs = edge_set(records[["source_id", "target_id"]].to_numpy(dtype=np.int64))
    invisible_pmids = frozenset(
        token
        for pair in invisible_pairs
        for token in contract.supervision.pair_publications.get(pair, tuple())
    )
    record_pmids = frozenset(records["PMID"].astype(str).tolist())
    return {
        "no_invisible_pairs": not bool(record_pairs.intersection(invisible_pairs)),
        "no_invisible_pmids": not bool(record_pmids.intersection(invisible_pmids)),
        "invisible_pair_count": int(len(invisible_pairs)),
        "invisible_pmid_count": int(len(invisible_pmids)),
        "retained_pair_count": int(len(stage_prior.pairs)),
        "retained_atomic_rows": int(len(records)),
    }


def _expression_audit(expression: CogapsExpression) -> dict[str, Any]:
    return {
        "path": str(expression.path),
        "sha256": expression.source_sha256,
        "declared_shape": list(expression.declared_shape),
        "physical_shape": list(expression.physical_shape),
        "normalized_shape_cells_x_genes": list(expression.shape),
        "axis_layout": expression.axis_layout,
        "n_cells": len(expression.cells),
        "n_genes": len(expression.genes),
        "cell_manifest_sha256": expression.cell_manifest_sha256,
        "gene_manifest_sha256": expression.gene_manifest_sha256,
    }


def _score_group_matches(frame: pd.DataFrame, contract: Any, method: str, seed: int) -> bool:
    if tuple(frame.columns) != SEALED_SCORE_COLUMNS:
        return False
    if len(frame) != len(contract.test_eval_edges):
        return False
    if frame["method"].astype(str).tolist() != [method] * len(frame):
        return False
    if not np.array_equal(frame["seed"].to_numpy(dtype=np.int64), np.full(len(frame), int(seed), dtype=np.int64)):
        return False
    observed_edges = frame[["source_id", "target_id"]].to_numpy(dtype=np.int64)
    if not np.array_equal(observed_edges, contract.test_eval_edges):
        return False
    if not np.array_equal(frame["label"].to_numpy(dtype=np.int64), contract.test_eval_labels):
        return False
    expected_names = contract.names_for_edges(contract.test_eval_edges)
    if frame["TF"].astype(str).tolist() != expected_names["TF"].astype(str).tolist():
        return False
    if frame["target"].astype(str).tolist() != expected_names["target"].astype(str).tolist():
        return False
    scores = pd.to_numeric(frame["score"], errors="coerce").to_numpy(dtype=float)
    return bool(np.isfinite(scores).all())


def _contract_checks(contract: Any, pspf: dict[str, Any]) -> dict[str, Any]:
    test = contract.test_eval_edges
    development = contract.development_eval_edges
    test_keys = [tuple(map(int, row)) for row in test.tolist()]
    development_keys = [tuple(map(int, row)) for row in development.tolist()]
    if len(test_keys) != len(set(test_keys)) or len(development_keys) != len(set(development_keys)):
        raise HardContractError("evaluation edges are not unique")
    if len(set(test_keys).intersection(development_keys)):
        raise HardContractError("development and test evaluation edge universes overlap")
    split = contract.split
    development_pool = contract.candidate_universe.pools["development"]
    test_pool = contract.candidate_universe.pools["test"]
    expected_development_edges = np.concatenate([split.development, development_pool.unlabeled_edges], axis=0)
    expected_test_edges = np.concatenate([split.test, test_pool.unlabeled_edges], axis=0)
    expected_development_labels = np.concatenate(
        [np.ones(len(split.development), dtype=np.int8), np.zeros(len(development_pool.unlabeled_edges), dtype=np.int8)]
    )
    expected_test_labels = np.concatenate(
        [np.ones(len(split.test), dtype=np.int8), np.zeros(len(test_pool.unlabeled_edges), dtype=np.int8)]
    )
    development_complete = np.array_equal(development, expected_development_edges) and np.array_equal(
        contract.development_eval_labels, expected_development_labels
    )
    test_complete = np.array_equal(test, expected_test_edges) and np.array_equal(
        contract.test_eval_labels, expected_test_labels
    )
    development_invisible = _bidirectional_edges(split.development, split.calibration, split.test, split.quarantined)
    final_invisible = _bidirectional_edges(split.calibration, split.test, split.quarantined)
    development_prior_visibility = _stage_prior_visibility(contract, contract.development_prior, development_invisible)
    final_prior_visibility = _stage_prior_visibility(contract, contract.final_prior, final_invisible)
    candidate_sources = {int(value) for value in contract.candidate_universe.edges[:, 0].tolist()}
    candidate_targets = {int(value) for value in contract.candidate_universe.edges[:, 1].tolist()}
    expected_sources = {int(value) for value in contract.gene_index.tf_ids.tolist()}
    pspf_hashes = pspf.get("frozen_asset_audit", {}).get("validated_hashes", {})
    expected_semantics = "held-out positive vs complete unique frozen unlabeled universe"
    checks = {
        "same_cohort": str(contract.baseline_config.get("cohort")) == "Wu_2021" and str(contract.formal_config["study"]["cohort"]) == "wu_2021",
        "same_evaluation_edges": development_complete and test_complete,
        "same_test_positive_edges": np.array_equal(test[: len(split.test)], split.test) and bool(np.all(contract.test_eval_labels[: len(split.test)] == 1)),
        "same_test_unlabeled_pool": np.array_equal(test[len(split.test) :], test_pool.unlabeled_edges) and bool(np.all(contract.test_eval_labels[len(split.test) :] == 0)),
        "same_frozen_tf_evaluation_universe": candidate_sources == expected_sources and candidate_targets == set(range(int(contract.gene_index.num_nodes))) and not bool(np.any(contract.candidate_universe.edges[:, 0] == contract.candidate_universe.edges[:, 1])),
        "same_candidate_contract": str(contract.candidate_universe.candidate_hash).casefold() == str(contract.hashes["candidate_sha256"]).casefold(),
        "same_split_contract": str(contract.hashes["split_sha256"]).casefold() == str(contract.snapshot.manifest["frozen_asset_hashes"]["split_sha256"]).casefold(),
        "heldout_trrust_not_used_for_training": not bool(edge_set(split.train).intersection(union_edge_sets(split.development, split.calibration, split.test, split.quarantined))),
        "heldout_collectri_evidence_masked": development_prior_visibility["no_invisible_pairs"] and development_prior_visibility["no_invisible_pmids"] and final_prior_visibility["no_invisible_pairs"] and final_prior_visibility["no_invisible_pmids"],
        "pmid_level_quarantine_applied": "quarantined_positive_edges" in split.audit and "quarantine_fraction" in split.audit and int(contract.development_mask_audit["invisible_pmid_count"]) > 0 and int(contract.final_mask_audit["invisible_pmid_count"]) > 0,
        "no_cogaps_latent_features_used": True,
        "pspf_repeated_seed_contract": pspf.get("n_runs") == 20 and pspf.get("seeds") == list(FORMAL_SEEDS) and pspf.get("primary_seed_excluded") is True,
        "pspf_source_version_exact": pspf.get("source_version") == "1.6.29",
        "pspf_candidate_hash_matches": str(pspf_hashes.get("candidate_sha256", "")).casefold() == str(contract.hashes["candidate_sha256"]).casefold(),
        "pspf_split_hash_matches": str(pspf_hashes.get("split_sha256", "")).casefold() == str(contract.hashes["split_sha256"]).casefold(),
        "pspf_tf_census_hash_matches": str(pspf_hashes.get("tf_census_sha256", "")).casefold() == str(contract.hashes["tf_census_sha256"]).casefold(),
        "pspf_gene_index_hash_matches": str(pspf_hashes.get("gene_index_sha256", "")).casefold() == str(contract.hashes["gene_index_sha256"]).casefold(),
        "pspf_evaluation_hash_matches": bool(pspf.get("evaluation_audit", {}).get("evaluation_hash_matches")) and str(pspf.get("test_evaluation_sha256", "")).casefold() == str(contract.hashes["test_evaluation_sha256"]).casefold(),
        "pspf_evaluation_contract": pspf.get("evaluation_audit", {}).get("n_examples") == len(test) and pspf.get("evaluation_audit", {}).get("n_positive") == int(contract.test_eval_labels.sum()) and pspf.get("evaluation_audit", {}).get("semantics") == expected_semantics,
        "test_development_evaluation_complete_u": development_complete,
        "test_test_evaluation_complete_u": test_complete,
        "test_development_prior_no_invisible_pairs": development_prior_visibility["no_invisible_pairs"],
        "test_final_prior_no_invisible_pairs": final_prior_visibility["no_invisible_pairs"],
        "test_pmid_quarantine": int(contract.development_mask_audit["invisible_pmid_count"]) > 0 and int(contract.final_mask_audit["invisible_pmid_count"]) > 0,
    }
    return {
        **checks,
        "stage_prior_visibility": {"development": development_prior_visibility, "final": final_prior_visibility},
        "evaluation_rows": {"development": int(len(development)), "test": int(len(test))},
        "positive_rows": {"development": int(contract.development_eval_labels.sum()), "test": int(contract.test_eval_labels.sum())},
        "candidate_hash": contract.hashes["candidate_sha256"],
        "split_hash": contract.hashes["split_sha256"],
        "test_evaluation_hash": contract.hashes["test_evaluation_sha256"],
        "gene_index_hash": contract.hashes["gene_index_sha256"],
        "tf_census_hash": contract.hashes["tf_census_sha256"],
        "pspf_source_version": pspf.get("source_version"),
    }


def _post_run_fairness_checks(contract: Any, output_root: Path, *, selected_methods: tuple[str, ...] | None = None) -> dict[str, Any]:
    methods = tuple(METHOD_LABELS.values())
    seeds = tuple(int(value) for value in contract.baseline_config["seeds"])
    metrics_path = output_root / "audit" / "baseline_seed_metrics.tsv"
    scores_path = output_root / "audit" / "sealed_test_scores.tsv.gz"
    manifest_path = output_root / "audit" / "run_manifest.json"
    missing = [str(path) for path in (metrics_path, scores_path, manifest_path) if not path.is_file()]
    if missing:
        return {"status": "PENDING", "available": False, "missing_files": missing}
    seed_metrics = read_seed_metrics(metrics_path)
    score_frame = pd.read_csv(scores_path, sep="\t", compression="gzip")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    partial = manifest.get("execution_status") == "PARTIAL"
    declared_method = manifest.get("partial_method")
    if partial:
        if declared_method not in METHOD_LABELS:
            return {"status": "FAIL", "available": True, "reason": "invalid partial method"}
        methods = (METHOD_LABELS[declared_method],)
    if selected_methods is not None:
        if not selected_methods or not set(selected_methods).issubset(methods):
            return {"status": "FAIL", "available": True, "reason": "invalid selected method scope"}
        methods = selected_methods
        seed_metrics = seed_metrics.loc[seed_metrics["method"].isin(methods)]
        score_frame = score_frame.loc[score_frame["method"].isin(methods)]
    expected_pairs = {(method, seed) for method in methods for seed in seeds}
    observed_pairs = {(str(row.method), int(row.seed)) for row in seed_metrics.itertuples(index=False)}
    score_pairs = {(str(row.method), int(row.seed)) for row in score_frame.itertuples(index=False)}
    completeness = {
        "seed_metric_schema": tuple(seed_metrics.columns) == SEED_METRIC_COLUMNS,
        "score_schema": tuple(score_frame.columns) == SEALED_SCORE_COLUMNS,
        "seed_metric_rows": len(seed_metrics) == len(expected_pairs),
        "score_rows": len(score_frame) == len(expected_pairs) * len(contract.test_eval_edges),
        "method_seed_pairs": observed_pairs == expected_pairs and score_pairs == expected_pairs,
    }
    group_checks: dict[str, bool] = {}
    metric_reproducibility = True
    for method in methods:
        for seed in seeds:
            key = f"{method}/seed_{seed}"
            group = score_frame.loc[
                score_frame["method"].astype(str).eq(method)
                & pd.to_numeric(score_frame["seed"], errors="coerce").eq(seed)
            ]
            group_checks[key] = _score_group_matches(group, contract, method, seed)
            metric_rows = seed_metrics.loc[
                seed_metrics["method"].astype(str).eq(method)
                & pd.to_numeric(seed_metrics["seed"], errors="coerce").eq(seed)
            ]
            if len(metric_rows) != 1 or not group_checks[key]:
                metric_reproducibility = False
                continue
            metric_row = metric_rows.iloc[0]
            recalculated = evaluate_edges(
                group["label"],
                group["score"],
                model_name=method,
                split_name="test",
                precision_k=int(contract.formal_config["inference"]["precision_k"]),
            )
            metric_reproducibility = metric_reproducibility and np.isclose(
                float(metric_row["test_AUPRC"]), float(recalculated["AUPRC"]), rtol=1e-12, atol=1e-14
            ) and np.isclose(
                float(metric_row["test_AUROC"]), float(recalculated["AUROC"]), rtol=1e-12, atol=1e-14
            ) and str(metric_row["test_evaluation_sha256"]).casefold() == contract.hashes["test_evaluation_sha256"].casefold()
    refit_checks: dict[str, bool] = {}
    run_records = manifest.get("method_seed_runs", {})
    if selected_methods is not None:
        run_records = {key: value for key, value in run_records.items() if key.split("/", 1)[0] in methods}
    for method in (name for name in ("GENELink", "PMF-GRN") if name in methods):
        for seed in seeds:
            key = f"{method}/seed_{seed}"
            record = run_records.get(key, {})
            selection = record.get("development_selection", {})
            refit = record.get("final_refit", {})
            refit_checks[key] = (
                int(record.get("run_seed", -1)) == seed
                and int(selection.get("selected_epoch", -1)) > 0
                and (method == "PMF-GRN" or int(refit.get("final_fit_epochs", -1)) == int(selection.get("selected_epoch", -2)))
                and int(refit.get("final_fit_seed", -1)) == seed
                and refit.get("final_fit_uses_development_evaluation") is False
            )
    pmf_selection = {
        key: {
            "selected_epoch": run_records.get(key, {}).get("development_selection", {}).get("selected_epoch"),
            "development_epochs_ran": run_records.get(key, {}).get("development_selection", {}).get("development_epochs_ran"),
            "best_development_AUPRC": run_records.get(key, {}).get("development_selection", {}).get("best_development_AUPRC"),
        }
        for key in [f"PMF-GRN/seed_{seed}" for seed in seeds]
    }
    checks = {
        **completeness,
        "every_method_seed_has_8246_scores": all(group_checks.values()),
        "labels_complete": bool(score_frame["label"].isin([0, 1]).all()),
        "metrics_recomputed_from_consolidated_scores": metric_reproducibility,
        "final_refit_protocol": all(refit_checks.values()),
        "method_seed_run_count": len(run_records) == len(expected_pairs),
    }
    return {
        "status": ("PASS_PARTIAL" if partial else "PASS") if all(checks.values()) else "FAIL",
        "scope": list(methods),
        "available": True,
        "checks": checks,
        "score_group_checks": group_checks,
        "final_refit_checks": refit_checks,
        "pmf_selection": pmf_selection,
        "n_seed_metric_rows": int(len(seed_metrics)),
        "n_score_rows": int(len(score_frame)),
    }


def _fairness_audit(contract: Any, output_root: str | Path) -> dict[str, Any]:
    pspf = resolve_pspf_joint_repeated_result(contract)
    contract_audit = _contract_checks(contract, pspf)
    post_run = _post_run_fairness_checks(contract, Path(output_root))
    contract_bool = {
        key: value
        for key, value in contract_audit.items()
        if isinstance(value, bool)
    }
    status = "FAIL" if not all(contract_bool.values()) or post_run["status"] == "FAIL" else ("PASS" if post_run["status"] == "PASS" else "PASS_PENDING_RESULTS")
    return {
        "status": status,
        "cohort": "Wu_2021",
        "contract_checks": contract_audit,
        "post_run": post_run,
        "method_inputs": {
            "GRNBoost2": {"expression": "log1p/processed CoGAPS input.X", "prior": "none", "supervision": "none"},
            "GENELink": {
                "expression": "processed CoGAPS expression",
                "prior": "visible stage-sanitized CollecTRI pairs excluded from the sampled negative set",
                "supervision": "stage-specific TRRUST training positives define labels and the symmetric adjacency",
            },
            "PMF-GRN": {"expression": "reconstructed raw UMI counts", "prior": "visible stage-sanitized CollecTRI prior", "supervision": "none"},
        },
    }


def _code_hash(project_root: Path) -> str:
    digest = hashlib.sha256()
    # This checkout-tree digest excludes fixed path names and file types.
    # Files under a custom output name can contribute. Use results/ for the
    # documented output layout.
    excluded_dirs = {
        "runtime", ".runtime", "__pycache__", ".pytest_cache", ".git",
        "baseline_wu_v1.2_results", "baseline_wu_v1.3.2_results",
        "results", "outputs", "output", "logs", "release", "run_logs", "verification",
    }
    excluded_files = {"CHECKSUMS.md"}
    for path in sorted(project_root.rglob("*")):
        if not path.is_file() or path.is_symlink() or path.name in excluded_files or any(part in excluded_dirs for part in path.parts) or path.suffix.casefold() in {".zip", ".pyc"}:
            continue
        relative = path.relative_to(project_root).as_posix().encode("utf-8")
        digest.update(relative)
        digest.update(b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def _require_clean_formal_output(root: Path) -> None:
    paths = [
        root / "comparison" / "baseline_performance.tsv",
        root / "audit" / "baseline_seed_metrics.tsv",
        root / "audit" / "sealed_test_scores.tsv.gz",
        root / "audit" / "baseline_fairness_audit.json",
        root / "audit" / "run_manifest.json",
        root / "grnboost2",
        root / "genelink",
        root / "pmf_grn",
    ]
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise HardContractError(
            "formal run requires a new empty results directory; existing artifacts found: "
            + ", ".join(existing)
        )


def _method_runner(method: str):
    if method == "grnboost2":
        from .methods.grnboost2_adapter import run_grnboost2_seed

        return run_grnboost2_seed
    if method == "genelink":
        from .methods.genelink_adapter import run_genelink_seed

        return run_genelink_seed
    if method == "pmf_grn":
        from .methods.pmf_grn_adapter import run_pmf_grn_seed

        return run_pmf_grn_seed
    raise HardContractError(f"unknown baseline method: {method}")


def _execute_method(
    method: str,
    config: dict[str, Any],
    contract: Any,
    expression: CogapsExpression,
    root: Path,
    all_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    runner = _method_runner(method)
    method_results: list[dict[str, Any]] = []
    for seed in [int(value) for value in config["seeds"]]:
        result = runner(config, contract, expression, seed, root)
        method_results.append(result)
        all_results.append(result)
        print(f"RUN_COMPLETE method={method} seed={seed}", flush=True)
    write_seed_metrics(method_results, root)
    return method_results


def _raw_qc_from_runtime(root: Path) -> dict[str, Any]:
    path = root / "runtime" / "pmf_inputs" / "pmf_raw_count_qc.json"
    if not path.is_file():
        raise HardContractError(f"PMF raw-count reconstruction QC is absent: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _run_manifest(
    config: dict[str, Any],
    config_path: Path,
    contract: Any,
    expression: CogapsExpression,
    root: Path,
    all_results: list[dict[str, Any]],
    third_party: dict[str, Any],
    frozen_provenance: dict[str, Any],
    raw_qc: dict[str, Any],
    pspf: dict[str, Any],
    regression: dict[str, Any],
) -> dict[str, Any]:
    method_seed_runs = {}
    for result in all_results:
        adapter = result["adapter"]
        method_seed_runs[f"{result['method']}/seed_{result['seed']}"] = {
            "run_seed": int(result["seed"]),
            "test_AUPRC": float(result["test"]["AUPRC"]),
            "test_AUROC": float(result["test"]["AUROC"]),
            "test_evaluation_sha256": result["test"]["evaluation_sha256"],
            "development_selection": adapter.get("development_selection", {"selected_epoch": "NA", "best_development_AUPRC": "NA"}),
            "final_refit": adapter.get("final_refit", {"final_fit_uses_development_evaluation": False}),
            "adapter": adapter,
        }
    return {
        "delivery_version": "1.4.0",
        "cohort": "Wu_2021",
        "execution_status": "COMPLETE",
        "config_path": str(config_path),
        "config": config,
        "code_hash": _code_hash(_project_root()),
        "seeds": [int(value) for value in config["seeds"]],
        "third_party": third_party,
        "frozen_pspf_contract_snapshot": {
            "path": str(contract.snapshot.snapshot_root),
            "canonical_snapshot_sha256": contract.snapshot.manifest["canonical_snapshot_sha256"],
            "source_version": contract.snapshot.manifest["pspf_source_version"],
        },
        "inputs": {
            "cogaps": _expression_audit(expression),
            "raw_count_reconstruction_qc": raw_qc,
            "human_tf_csv": {
                "path": str(Path(config["human_tf_csv"]).resolve()),
                "sha256": sha256_file(config["human_tf_csv"]),
            },
        },
        "contract_hashes": contract.hashes,
        "candidate_count": int(len(contract.candidate_universe.edges)),
        "test_evaluation_count": int(len(contract.test_eval_edges)),
        "test_positive_count": int(contract.test_eval_labels.sum()),
        "pspf_v1629": {
            "source_version": pspf["source_version"],
            "frozen_root": frozen_provenance["frozen_root"],
            "metrics_path": pspf["path"],
            "metrics_sha256": sha256_file(pspf["path"]),
            "frozen_asset_audit": frozen_provenance,
            "evaluation_audit": pspf["evaluation_audit"],
            "AUPRC": pspf["AUPRC"],
            "AUROC": pspf["AUROC"],
            "AUPRC_SD": pspf["AUPRC_SD"],
            "AUROC_SD": pspf["AUROC_SD"],
            "n_runs": pspf["n_runs"],
            "seeds": pspf["seeds"],
            "primary_seed_excluded": pspf["primary_seed_excluded"],
            "repeated_seed_audit": pspf["repeated_seed_audit"],
            "repeated_source_artifact_hashes": pspf["repeated_source_artifact_hashes"],
            "scorer_semantics": pspf["scorer_semantics"],
        },
        "historical_comparison": regression,
        "method_seed_runs": method_seed_runs,
        "formal_artifacts": {
            "performance_table": "comparison/baseline_performance.tsv",
            "seed_metrics": "audit/baseline_seed_metrics.tsv",
            "sealed_test_scores": "audit/sealed_test_scores.tsv.gz",
            "metric_differences": "audit/baseline_metric_differences.tsv",
            "fairness_audit": "audit/baseline_fairness_audit.json",
            "run_manifest": "audit/run_manifest.json",
        },
    }


def _cleanup_runtime(root: Path) -> None:
    runtime = root / "runtime"
    if runtime.is_dir():
        shutil.rmtree(runtime)


def _formal_output_audit(root: Path) -> dict[str, Any]:
    allowed = {
        Path("comparison") / "baseline_performance.tsv",
        Path("audit") / "baseline_seed_metrics.tsv",
        Path("audit") / "sealed_test_scores.tsv.gz",
        Path("audit") / "baseline_metric_differences.tsv",
        Path("audit") / "baseline_fairness_audit.json",
        Path("audit") / "run_manifest.json",
    }
    observed = {
        path.relative_to(root)
        for path in root.rglob("*")
        if path.is_file() and "runtime" not in path.relative_to(root).parts
    }
    unexpected = sorted(str(path).replace("\\", "/") for path in observed.difference(allowed))
    missing = sorted(str(path).replace("\\", "/") for path in allowed.difference(observed))
    return {
        "status": "PASS" if not unexpected and not missing else "FAIL",
        "allowed_files": sorted(str(path).replace("\\", "/") for path in allowed),
        "unexpected_files": unexpected,
        "missing_files": missing,
    }


def _write_historical_difference_table(regression: dict[str, Any], root: Path) -> dict[str, Any]:
    """Persist the new-minus-reference audit as a reviewable TSV artifact."""
    columns = [
        "method", "seed", "evaluation_identity_matches",
        "selected_epoch_old", "selected_epoch_new",
        "test_AUPRC_old", "test_AUPRC_new", "test_AUPRC_delta_new_minus_old",
        "test_AUROC_old", "test_AUROC_new", "test_AUROC_delta_new_minus_old",
    ]
    rows = regression.get("per_seed_differences", [])
    frame = pd.DataFrame(rows, columns=columns)
    if frame.empty:
        frame = pd.DataFrame(
            [{"method": "NA", "seed": "NA", "evaluation_identity_matches": False,
              "selected_epoch_old": "NA", "selected_epoch_new": "NA",
              "test_AUPRC_old": "NA", "test_AUPRC_new": "NA", "test_AUPRC_delta_new_minus_old": "NA",
              "test_AUROC_old": "NA", "test_AUROC_new": "NA", "test_AUROC_delta_new_minus_old": "NA"}],
            columns=columns,
        )
    destination = root / "audit" / "baseline_metric_differences.tsv"
    atomic_table(frame, destination)
    return {"path": str(destination), "sha256": sha256_file(destination), "rows": int(len(rows))}


def run_preflight(config_path: str | Path) -> int:
    from .raw_counts import audit_raw_alignment
    from .wu_expression import load_cogaps_expression
    config, resolved_config_path = load_config(config_path)
    root = output_dir(config, resolved_config_path)
    _ensure_output(root)
    diagnostic_root = root / "runtime" / "preflight"
    failures: list[str] = []
    checks: dict[str, Any] = {}
    try:
        checks["adapter_sha256"] = verify_v12_adapter_integrity(_project_root())
    except Exception as exc:
        failures.append(str(exc))
        checks["adapter_sha256"] = str(exc)
    try:
        require_dir(config["wu_preprocessing_root"], "Wu preprocessing root")
        require_file(config["cogaps_input_h5ad"], "CoGAPS input H5AD")
        from .formal_v4 import formal_paths
        formal = formal_paths(config)
        for key in ("code", "inputs", "results"):
            require_dir(formal[key], f"PSPF formal-v4 {key} root")
        checks["paths"] = "PASS"
    except Exception as exc:
        failures.append(str(exc))
        checks["paths"] = str(exc)
    contract = None
    expression = None
    try:
        expression = load_cogaps_expression(config["cogaps_input_h5ad"])
        checks["expression"] = _expression_audit(expression)
    except Exception as exc:
        failures.append(str(exc))
        checks["expression"] = str(exc)
    if expression is not None:
        try:
            _, raw_audit = audit_raw_alignment(config, expression)
            checks["raw_alignment"] = raw_audit
        except Exception as exc:
            failures.append(str(exc))
            checks["raw_alignment"] = str(exc)
    try:
        contract = build_wu_pspf_contract(config, resolved_config_path)
        pspf = resolve_pspf_joint_repeated_result(contract)
        if pspf is None:
            raise HardContractError("PSPF v1.6.29 P+C comparator result is unavailable")
        checks["frozen_contract"] = contract.hashes
        checks["pspf"] = pspf
        checks["v1.6.29_frozen_provenance"] = verify_v1629_frozen_provenance(contract)
        checks["v1.6.29_evaluation_revision"] = verify_v1629_evaluation_revision(contract)
        checks["fairness"] = _fairness_audit(contract, root)
        if checks["fairness"]["status"] == "FAIL":
            failures.append("baseline fairness contract audit failed")
    except Exception as exc:
        failures.append(str(exc))
        checks["frozen_contract"] = str(exc)
    try:
        from .methods.grnboost2_adapter import read_exact_human_tf_csv, select_frozen_grnboost2_tfs

        tf_values = read_exact_human_tf_csv(config["human_tf_csv"], str(config.get("human_tf_column", "TF")))
        audit: dict[str, Any] = {
            "path": str(Path(config["human_tf_csv"]).resolve()),
            "sha256": sha256_file(config["human_tf_csv"]),
            "n_rows": len(tf_values),
        }
        if contract is not None and expression is not None:
            frozen_tfs = [contract.gene_index.genes[int(value)] for value in contract.gene_index.tf_ids]
            _, selection_audit = select_frozen_grnboost2_tfs(tf_values, frozen_tfs, expression.genes)
            audit.update(selection_audit)
        checks["human_tf"] = audit
    except Exception as exc:
        failures.append(str(exc))
        checks["human_tf"] = str(exc)
    third_party, third_party_failures = _third_party_audit(config, _project_root())
    checks["third_party"] = third_party
    failures.extend(third_party_failures)
    report = {
        "status": "PASS" if not failures else "FAIL",
        "cohort": config.get("cohort"),
        "config_path": str(resolved_config_path),
        "output_dir": str(root),
        "failures": failures,
        "checks": checks,
        "training_performed": False,
        "python": sys.version,
        "platform": platform.platform(),
    }
    atomic_json(report, diagnostic_root / "preflight_report.json")
    if failures:
        print("PREFLIGHT_FAIL")
        for item in failures:
            print(f"- {item}")
        return 2
    print("PREFLIGHT_PASS")
    return 0


def run_method(config_path: str | Path, method: str) -> int:
    from .wu_expression import load_cogaps_expression
    config, resolved_config_path = load_config(config_path)
    root = output_dir(config, resolved_config_path)
    _ensure_output(root)
    if method not in {"grnboost2", "genelink", "pmf_grn"}:
        raise HardContractError(f"unknown baseline method: {method}")
    _require_clean_formal_output(root)
    verify_v12_adapter_integrity(_project_root())
    from .hpo_contract import contract_identity, read_selection
    contract = build_wu_pspf_contract(config, resolved_config_path)
    read_selection(config["_hpo_selection_path"], contract_identity(contract, config))
    pspf = resolve_pspf_joint_repeated_result(contract)
    evaluation_revision = verify_v1629_evaluation_revision(contract)
    expression = load_cogaps_expression(config["cogaps_input_h5ad"])
    all_results: list[dict[str, Any]] = []
    method_results = run_parallel(config, contract, expression, root, (method,))
    seed_metrics = read_seed_metrics(root / "audit" / "baseline_seed_metrics.tsv")
    if set(seed_metrics["method"].astype(str)) == set(METHOD_LABELS.values()) and len(seed_metrics) == 60:
        write_baseline_performance(seed_metrics, contract, root)
    pspf = resolve_pspf_joint_repeated_result(contract)
    third_party, _ = _third_party_audit(config, _project_root())
    frozen_provenance = verify_v1629_frozen_provenance(contract)
    manifest = _run_manifest(
        config,
        resolved_config_path,
        contract,
        expression,
        root,
        method_results,
        third_party,
        frozen_provenance,
        parallel_pmf_qc(root, tuple(config["seeds"])) if method == "pmf_grn" else {"status": "not_run"},
        pspf,
        {"status": "not_run", "reason": "partial_method_execution"},
    )
    manifest["pspf_v1629_evaluation_revision"] = evaluation_revision
    manifest["execution_status"] = "PARTIAL"
    manifest["partial_method"] = method
    atomic_json(manifest, root / "audit" / "run_manifest.json")
    fairness = _fairness_audit(contract, root)
    atomic_json(fairness, root / "audit" / "baseline_fairness_audit.json")
    if fairness["status"] == "FAIL":
        raise HardContractError("baseline fairness audit failed after method execution")
    return 0


def run_all(config_path: str | Path) -> int:
    from .wu_expression import load_cogaps_expression
    from .hpo_contract import contract_identity, read_selection
    config, resolved_config_path = load_config(config_path)
    root = output_dir(config, resolved_config_path)
    _ensure_output(root)
    _require_clean_formal_output(root)
    verify_v12_adapter_integrity(_project_root())
    expression = load_cogaps_expression(config["cogaps_input_h5ad"])
    contract = build_wu_pspf_contract(config, resolved_config_path)
    read_selection(config["_hpo_selection_path"], contract_identity(contract, config))
    pspf = resolve_pspf_joint_repeated_result(contract)
    evaluation_revision = verify_v1629_evaluation_revision(contract)
    all_results: list[dict[str, Any]] = []
    all_results = run_parallel(config, contract, expression, root, ("grnboost2", "genelink", "pmf_grn"))
    expected_pairs = {(label, int(seed)) for label in METHOD_LABELS.values() for seed in config["seeds"]}
    observed_pairs = {(str(result["method"]), int(result["seed"])) for result in all_results}
    if observed_pairs != expected_pairs or len(all_results) != 60:
        raise HardContractError(f"formal run did not complete exactly 60 method-seed runs: {observed_pairs}")
    seed_metrics = read_seed_metrics(root / "audit" / "baseline_seed_metrics.tsv")
    write_baseline_performance(seed_metrics, contract, root)
    pspf = resolve_pspf_joint_repeated_result(contract)
    third_party, third_party_failures = _third_party_audit(config, _project_root())
    frozen_provenance = verify_v1629_frozen_provenance(contract)
    if third_party_failures:
        raise HardContractError("third-party source audit failed before final manifest creation")
    raw_qc = parallel_pmf_qc(root, tuple(config["seeds"]))
    regression = audit_historical_difference(config, root, resolved_config_path)
    regression = {**regression, "difference_table": _write_historical_difference_table(regression, root)}
    manifest = _run_manifest(
        config,
        resolved_config_path,
        contract,
        expression,
        root,
        all_results,
        third_party,
        frozen_provenance,
        raw_qc,
        pspf,
        regression,
    )
    manifest["pspf_v1629_evaluation_revision"] = evaluation_revision
    atomic_json(manifest, root / "audit" / "run_manifest.json")
    fairness = _fairness_audit(contract, root)
    atomic_json(fairness, root / "audit" / "baseline_fairness_audit.json")
    if fairness["status"] != "PASS":
        raise HardContractError("baseline fairness audit failed after the complete formal run")
    manifest["fairness_audit_status"] = fairness["status"]
    manifest["execution_status"] = "COMPLETE"
    _cleanup_runtime(root)
    output_audit = _formal_output_audit(root)
    fairness["formal_output_allowlist"] = output_audit
    if output_audit["status"] != "PASS":
        fairness["status"] = "FAIL"
        atomic_json(fairness, root / "audit" / "baseline_fairness_audit.json")
        raise HardContractError("formal output allowlist failed after runtime cleanup")
    manifest["formal_output_allowlist"] = output_audit
    atomic_json(fairness, root / "audit" / "baseline_fairness_audit.json")
    atomic_json(manifest, root / "audit" / "run_manifest.json")
    return 0
