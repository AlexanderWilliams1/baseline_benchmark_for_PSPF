"""Compatibility facade for the byte-preserved baseline adapters.

The filename remains because the v1.2 adapters import it. It now loads the
exported v1.6.28 contract snapshot; PSPF code is neither copied nor imported
while a benchmark is running.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import path_from_config
from .pspf_repeated import audit_repeated_joint
from .contracts import HardContractError, require_dir, require_file, sha256_file
from .evaluation.exact_metrics import metric_row
from .frozen_contract import (
    CandidateUniverse,
    Catalog,
    EdgeSplit,
    GeneIndex,
    SnapshotContract,
    SupervisionCatalog,
    load_frozen_contract,
)


PSPF_SOURCE_VERSION = "1.6.28"
JOINT_METRICS_RELATIVE = Path("cohort_runs/wu_2021/results/view_a/deterministic_models/sealed_test_metrics.tsv")
SEALED_PREDICTIONS_RELATIVE = Path("cohort_runs/wu_2021/results/view_a/deterministic_models/sealed_test_predictions.tsv")


@dataclass(frozen=True)
class WuPSPFContract:
    baseline_config: dict[str, Any]
    baseline_config_path: Path
    formal_config: dict[str, Any]
    formal_config_path: Path
    gene_index: GeneIndex
    node_table: pd.DataFrame
    tf_universe: pd.DataFrame
    prior: Catalog
    supervision: SupervisionCatalog
    split: EdgeSplit
    candidate_universe: CandidateUniverse
    development_prior: Catalog
    final_prior: Catalog
    development_eval_edges: np.ndarray
    development_eval_labels: np.ndarray
    test_eval_edges: np.ndarray
    test_eval_labels: np.ndarray
    development_eval_audit: dict[str, Any]
    test_eval_audit: dict[str, Any]
    edge_effects: pd.DataFrame
    isolation_audit: dict[str, Any]
    development_mask_audit: dict[str, Any]
    final_mask_audit: dict[str, Any]
    hashes: dict[str, str]
    snapshot: SnapshotContract

    def names_for_edges(self, edges: np.ndarray) -> pd.DataFrame:
        values = np.asarray(edges, dtype=np.int64)
        return pd.DataFrame(
            {
                "source_id": values[:, 0],
                "target_id": values[:, 1],
                "TF": [self.gene_index.genes[int(value)] for value in values[:, 0]],
                "target": [self.gene_index.genes[int(value)] for value in values[:, 1]],
            }
        )


def build_wu_pspf_contract(baseline_config: dict[str, Any], baseline_config_path: str | Path) -> WuPSPFContract:
    snapshot_path = path_from_config(baseline_config, "pspf_contract_snapshot", baseline_config_path)
    snapshot = load_frozen_contract(snapshot_path)
    path = Path(baseline_config_path).resolve()
    return WuPSPFContract(
        baseline_config=baseline_config,
        baseline_config_path=path,
        formal_config={"study": {"cohort": "wu_2021", "compartment": "malignant_cell"}, "inference": {"precision_k": 100}},
        formal_config_path=snapshot.snapshot_root / "manifest.json",
        gene_index=snapshot.gene_index,
        node_table=snapshot.node_table,
        tf_universe=snapshot.tf_universe,
        prior=snapshot.prior,
        supervision=snapshot.supervision,
        split=snapshot.split,
        candidate_universe=snapshot.candidate_universe,
        development_prior=snapshot.development_prior,
        final_prior=snapshot.final_prior,
        development_eval_edges=snapshot.development_eval_edges,
        development_eval_labels=snapshot.development_eval_labels,
        test_eval_edges=snapshot.test_eval_edges,
        test_eval_labels=snapshot.test_eval_labels,
        development_eval_audit=snapshot.development_eval_audit,
        test_eval_audit=snapshot.test_eval_audit,
        edge_effects=pd.DataFrame(),
        isolation_audit=snapshot.isolation_audit,
        development_mask_audit=snapshot.development_mask_audit,
        final_mask_audit=snapshot.final_mask_audit,
        hashes=snapshot.hashes,
        snapshot=snapshot,
    )


def _frozen_root(contract: WuPSPFContract) -> Path:
    root = path_from_config(contract.baseline_config, "pspf_v1628_frozen_root", contract.baseline_config_path)
    if root.name not in {"v1_6_28", "v1.6.28"}:
        raise HardContractError(f"PSPF frozen root must be the explicit v1.6.28 archive directory (v1_6_28 or v1.6.28): {root}")
    return require_dir(root, "PSPF v1.6.28 frozen root")


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(require_file(path, label).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HardContractError(f"invalid {label}: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise HardContractError(f"{label} must be a JSON object: {path}")
    return value


def verify_v1628_frozen_provenance(contract: WuPSPFContract) -> dict[str, Any]:
    """Fail closed unless the configured read-only frozen root matches snapshot provenance."""
    root = _frozen_root(contract)
    expected = contract.snapshot.manifest["source_artifact_hashes"]
    artifact_paths = {
        "run_config.generated.json": root / "cohort_runs/wu_2021/run_config.generated.json",
        "frozen_asset_hashes.json": root / "cohort_runs/wu_2021/results/frozen_inputs/frozen_asset_hashes.json",
        "sealed_test_metrics.tsv": root / JOINT_METRICS_RELATIVE,
        "sealed_test_predictions.tsv": root / SEALED_PREDICTIONS_RELATIVE,
        "primary_view_a_manifest.json": root / "cohort_runs/wu_2021/results/view_a/view_a_manifest.json",
        "prepared_inputs_manifest.json": root / "cohort_runs/wu_2021/prepared_inputs/prepared_inputs_manifest.json",
        "release_manifest.json": root / "v1_6_28_release_manifest.json",
    }
    observed_hashes: dict[str, str] = {}
    for name, path in artifact_paths.items():
        require_file(path, f"PSPF v{PSPF_SOURCE_VERSION} {name}")
        observed_hashes[name] = sha256_file(path)
        if observed_hashes[name].casefold() != str(expected[name]).casefold():
            raise HardContractError(f"PSPF v{PSPF_SOURCE_VERSION} {name} hash differs from the committed contract snapshot")
    zip_spec = contract.snapshot.manifest["pspf_source_zip"]
    source_zip = root / str(zip_spec["name"])
    if sha256_file(require_file(source_zip, "verified PSPF v1.6.28 source ZIP")).casefold() != str(zip_spec["sha256"]).casefold():
        raise HardContractError("verified PSPF v1.6.28 source ZIP hash differs from the committed contract snapshot")
    assets = _read_json(artifact_paths["frozen_asset_hashes.json"], "PSPF frozen asset manifest")
    expected_assets = contract.snapshot.manifest["frozen_asset_hashes"]
    mismatches = {
        name: {"expected": expected_assets.get(name), "observed": assets.get(name)}
        for name in ("candidate_sha256", "gene_index_sha256", "split_sha256", "tf_census_sha256", "candidates", "nodes", "tfs")
        if str(assets.get(name)) != str(expected_assets.get(name))
    }
    if mismatches:
        raise HardContractError(f"PSPF v1.6.28 frozen assets differ from the committed contract snapshot: {mismatches}")
    run_config = _read_json(artifact_paths["run_config.generated.json"], "PSPF v1.6.28 run config")
    if run_config.get("study", {}).get("cohort") != "wu_2021":
        raise HardContractError("PSPF v1.6.28 run config is not Wu_2021")
    if run_config.get("training", {}).get("seed") != 4217:
        raise HardContractError("PSPF primary run seed must remain 4217")
    release_manifest = _read_json(artifact_paths["release_manifest.json"], "PSPF v1.6.28 release manifest")
    if release_manifest.get("release_version") != PSPF_SOURCE_VERSION or release_manifest.get("status") != "COMPLETE":
        raise HardContractError("PSPF v1.6.28 release manifest is not a complete release")
    if tuple(int(value) for value in release_manifest.get("repeated_benchmark_seeds", ())) != (17, 42, 101):
        raise HardContractError("PSPF v1.6.28 release manifest seed declaration differs")
    primary_view = _read_json(artifact_paths["primary_view_a_manifest.json"], "PSPF primary View A manifest")
    repeated_expected = contract.snapshot.manifest["repeated_joint_result_contract"]
    if primary_view.get("frozen_hyperparameters_sha256") != repeated_expected["frozen_hyperparameters_sha256"]:
        raise HardContractError("PSPF repeated Joint hyperparameters differ from the primary frozen rule")
    primary_joint_epoch = primary_view.get("epoch_rules", {}).get("joint")
    if not isinstance(primary_joint_epoch, int) or primary_joint_epoch <= 0:
        raise HardContractError("PSPF primary Joint epoch rule is invalid")
    input_hashes = contract.snapshot.manifest["prepared_input_sha256"]
    observed_inputs: dict[str, str] = {}
    for name, expected_hash in input_hashes.items():
        raw = run_config.get("inputs", {}).get(name)
        if not raw:
            raise HardContractError(f"PSPF v1.6.28 run config omits prepared input: {name}")
        path = Path(str(raw))
        observed_inputs[name] = sha256_file(require_file(path, f"PSPF v1.6.28 prepared input {name}"))
        if observed_inputs[name].casefold() != str(expected_hash).casefold():
            raise HardContractError(f"PSPF v1.6.28 prepared input hash differs for {name}")
    return {
        "status": "PASS",
        "source_version": PSPF_SOURCE_VERSION,
        "frozen_root": str(root),
        "source_artifact_hashes": observed_hashes,
        "verified_source_zip": {"path": str(source_zip), "sha256": sha256_file(source_zip)},
        "prepared_input_sha256": observed_inputs,
        "validated_hashes": {key: contract.hashes[key] for key in ("candidate_sha256", "gene_index_sha256", "split_sha256", "tf_census_sha256")},
    }


def verify_v1628_evaluation_revision(contract: WuPSPFContract) -> dict[str, Any]:
    """Independently verify the local, non-destructive PSPF metric revision."""
    revision_root = path_from_config(
        contract.baseline_config, "pspf_v1628_eval_revision_dir", contract.baseline_config_path
    )
    manifest_path = require_file(revision_root / "revision_manifest.json", "PSPF v1.6.28 evaluation revision manifest")
    manifest = _read_json(manifest_path, "PSPF v1.6.28 evaluation revision manifest")
    if manifest.get("source_version") != PSPF_SOURCE_VERSION or manifest.get("status") != "COMPLETE":
        raise HardContractError("PSPF evaluation revision identifies an unexpected source or status")
    source = manifest.get("source", {})
    provenance = verify_v1628_frozen_provenance(contract)
    expected_source_hashes = provenance["source_artifact_hashes"]
    for field, artifact in (
        ("predictions_sha256", "sealed_test_predictions.tsv"),
        ("original_metrics_sha256", "sealed_test_metrics.tsv"),
        ("release_manifest_sha256", "release_manifest.json"),
    ):
        if str(source.get(field, "")).casefold() != str(expected_source_hashes[artifact]).casefold():
            raise HardContractError(f"PSPF evaluation revision is not tied to frozen {artifact}")
    if str(source.get("snapshot_canonical_sha256", "")).casefold() != str(contract.snapshot.manifest["canonical_snapshot_sha256"]).casefold():
        raise HardContractError("PSPF evaluation revision snapshot identity differs")
    if str(source.get("evaluation_sha256", "")).casefold() != str(contract.hashes["test_evaluation_sha256"]).casefold():
        raise HardContractError("PSPF evaluation revision evaluation hash differs")
    if int(source.get("n_examples", -1)) != len(contract.test_eval_edges) or int(source.get("n_positive", -1)) != int(contract.test_eval_labels.sum()):
        raise HardContractError("PSPF evaluation revision dimensions differ from the contract")
    metrics_path = require_file(revision_root / str(manifest.get("metrics_file", "revised_sealed_test_metrics.tsv")), "PSPF revised metrics")
    revised = pd.read_csv(metrics_path, sep="\t", keep_default_na=False)
    required = {"model_name", "split", "AUPRC", "AUROC", "precision_at_k", "recall_at_k", "evaluation_semantics"}
    if not required.issubset(revised.columns):
        raise HardContractError(f"PSPF revised metric schema is incomplete: {metrics_path}")
    frozen_root = _frozen_root(contract)
    prediction_path = frozen_root / SEALED_PREDICTIONS_RELATIVE
    prediction = pd.read_csv(require_file(prediction_path, "PSPF primary sealed predictions"), sep="\t")
    for model, score_column in {
        "prior": "score_prior", "context": "score_context", "cp_eds": "score_cp_eds",
        "joint": "score_joint", "joint_rewired": "score_joint_rewired",
    }.items():
        rows = revised.loc[revised["model_name"].astype(str).str.casefold().eq(model) & revised["split"].astype(str).str.casefold().eq("test")]
        if len(rows) != 1 or score_column not in prediction.columns:
            raise HardContractError(f"PSPF revised metrics missing exactly one row for {model}")
        recomputed = metric_row(contract.test_eval_labels, pd.to_numeric(prediction[score_column], errors="raise").to_numpy(float), model, "test", 100)
        row = rows.iloc[0]
        for field in ("AUPRC", "AUROC", "precision_at_k", "recall_at_k"):
            if not np.isclose(float(row[field]), float(recomputed[field]), rtol=1e-12, atol=1e-14):
                raise HardContractError(f"PSPF revised {model} {field} differs from frozen predictions")
    return {
        "status": "PASS",
        "path": str(revision_root),
        "manifest_sha256": sha256_file(manifest_path),
        "metrics_sha256": sha256_file(metrics_path),
        "source": source,
        "source_actual_seed": int(source.get("actual_seed", 4217)),
        "source_run_count": int(source.get("run_count", 1)),
        "comparison_source": "repeated_seed_benchmark for main table; primary revision retained separately",
    }



def resolve_pspf_joint_repeated_result(contract: WuPSPFContract) -> dict[str, Any]:
    provenance = verify_v1628_frozen_provenance(contract)
    metrics_path = path_from_config(
        contract.baseline_config, "pspf_v1628_repeated_seed_metrics", contract.baseline_config_path
    )
    audit_rows, summary, files = audit_repeated_joint(
        metrics_path, contract.test_eval_edges, contract.test_eval_labels, contract.hashes
    )
    manifest = contract.snapshot.manifest
    expected = manifest.get("repeated_joint_result_contract")
    if expected is None or files != manifest.get("repeated_source_artifact_hashes"):
        raise HardContractError("PSPF repeated artifacts differ from the exported v1.6.28 snapshot")
    for name, value in summary.items():
        if isinstance(value, float):
            matches = np.isclose(value, float(expected.get(name, np.nan)), rtol=1e-14, atol=1e-15)
        else:
            matches = value == expected.get(name)
        if not matches:
            raise HardContractError(f"PSPF repeated result contract differs for {name}")
    return {
        "method": "PSPF P+C",
        "information_regime": "raw P+C scorer on the complete sealed-test universe",
        "AUPRC": summary["AUPRC_mean"],
        "AUPRC_SD": summary["AUPRC_sd_sample"],
        "AUROC": summary["AUROC_mean"],
        "AUROC_SD": summary["AUROC_sd_sample"],
        "n_runs": 3, "seeds": summary["seeds"],
        "primary_seed_excluded": True,
        "aggregation": "mean_sd_across_3_seeds",
        "path": str(metrics_path),
        "test_evaluation_sha256": contract.hashes["test_evaluation_sha256"],
        "source_version": PSPF_SOURCE_VERSION,
        "scorer_semantics": "raw P+C Joint scorer over the complete sealed-test universe",
        "frozen_asset_audit": provenance,
        "repeated_seed_audit": audit_rows.to_dict("records"),
        "repeated_source_artifact_hashes": files,
        "evaluation_audit": {
            "status": "PASS", "n_examples": len(contract.test_eval_edges),
            "n_positive": int(contract.test_eval_labels.sum()),
            "semantics": "held-out positive vs complete unique frozen unlabeled universe",
            "evaluation_sha256": contract.hashes["test_evaluation_sha256"],
            "evaluation_hash_matches": True,
            "hash_source": "independently_verified_repeated_predictions",
        },
    }
