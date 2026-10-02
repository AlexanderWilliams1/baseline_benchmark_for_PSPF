"""Compatibility facade for the byte-preserved baseline adapters.

The filename remains because the v1.2 adapters import it. It now loads the
committed v1.6.23 contract snapshot; PSPF code is neither copied nor imported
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
from .contracts import HardContractError, require_dir, require_file, sha256_file
from .frozen_contract import (
    CandidateUniverse,
    Catalog,
    EdgeSplit,
    GeneIndex,
    SnapshotContract,
    SupervisionCatalog,
    load_frozen_contract,
)


PSPF_SOURCE_VERSION = "1.6.23"
JOINT_METRICS_RELATIVE = Path("cohort_runs/wu_2021/results/view_a/deterministic_models/sealed_test_metrics.tsv")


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
    snapshot = load_frozen_contract()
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
    root = path_from_config(contract.baseline_config, "pspf_v1623_frozen_root", contract.baseline_config_path)
    if root.name != "v1.6.23":
        raise HardContractError(f"PSPF frozen root must be the explicit v1.6.23 directory: {root}")
    return require_dir(root, "PSPF v1.6.23 frozen root")


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(require_file(path, label).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HardContractError(f"invalid {label}: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise HardContractError(f"{label} must be a JSON object: {path}")
    return value


def verify_v1623_frozen_provenance(contract: WuPSPFContract) -> dict[str, Any]:
    """Fail closed unless the configured read-only frozen root matches snapshot provenance."""
    root = _frozen_root(contract)
    expected = contract.snapshot.manifest["source_artifact_hashes"]
    artifact_paths = {
        "run_config.generated.json": root / "cohort_runs/wu_2021/run_config.generated.json",
        "frozen_asset_hashes.json": root / "cohort_runs/wu_2021/results/frozen_inputs/frozen_asset_hashes.json",
        "sealed_test_metrics.tsv": root / JOINT_METRICS_RELATIVE,
        "prepared_inputs_manifest.json": root / "cohort_runs/wu_2021/prepared_inputs/prepared_inputs_manifest.json",
    }
    observed_hashes: dict[str, str] = {}
    for name, path in artifact_paths.items():
        require_file(path, f"PSPF v{PSPF_SOURCE_VERSION} {name}")
        observed_hashes[name] = sha256_file(path)
        if observed_hashes[name].casefold() != str(expected[name]).casefold():
            raise HardContractError(f"PSPF v{PSPF_SOURCE_VERSION} {name} hash differs from the committed contract snapshot")
    zip_spec = contract.snapshot.manifest["pspf_source_zip"]
    source_zip = root / str(zip_spec["name"])
    if sha256_file(require_file(source_zip, "verified PSPF v1.6.23 source ZIP")).casefold() != str(zip_spec["sha256"]).casefold():
        raise HardContractError("verified PSPF v1.6.23 source ZIP hash differs from the committed contract snapshot")
    assets = _read_json(artifact_paths["frozen_asset_hashes.json"], "PSPF frozen asset manifest")
    expected_assets = contract.snapshot.manifest["frozen_asset_hashes"]
    mismatches = {
        name: {"expected": expected_assets.get(name), "observed": assets.get(name)}
        for name in ("candidate_sha256", "gene_index_sha256", "split_sha256", "tf_census_sha256", "candidates", "nodes", "tfs")
        if str(assets.get(name)) != str(expected_assets.get(name))
    }
    if mismatches:
        raise HardContractError(f"PSPF v1.6.23 frozen assets differ from the committed contract snapshot: {mismatches}")
    run_config = _read_json(artifact_paths["run_config.generated.json"], "PSPF v1.6.23 run config")
    if run_config.get("study", {}).get("cohort") != "wu_2021":
        raise HardContractError("PSPF v1.6.23 run config is not Wu_2021")
    input_hashes = contract.snapshot.manifest["prepared_input_sha256"]
    observed_inputs: dict[str, str] = {}
    for name, expected_hash in input_hashes.items():
        raw = run_config.get("inputs", {}).get(name)
        if not raw:
            raise HardContractError(f"PSPF v1.6.23 run config omits prepared input: {name}")
        path = Path(str(raw))
        observed_inputs[name] = sha256_file(require_file(path, f"PSPF v1.6.23 prepared input {name}"))
        if observed_inputs[name].casefold() != str(expected_hash).casefold():
            raise HardContractError(f"PSPF v1.6.23 prepared input hash differs for {name}")
    return {
        "status": "PASS",
        "source_version": PSPF_SOURCE_VERSION,
        "frozen_root": str(root),
        "source_artifact_hashes": observed_hashes,
        "verified_source_zip": {"path": str(source_zip), "sha256": sha256_file(source_zip)},
        "prepared_input_sha256": observed_inputs,
        "validated_hashes": {key: contract.hashes[key] for key in ("candidate_sha256", "gene_index_sha256", "split_sha256", "tf_census_sha256")},
    }


def resolve_pspf_joint_result(contract: WuPSPFContract) -> dict[str, Any]:
    provenance = verify_v1623_frozen_provenance(contract)
    metrics_path = Path(provenance["frozen_root"]) / JOINT_METRICS_RELATIVE
    frame = pd.read_csv(metrics_path, sep="\t")
    required = {"model_name", "evaluation_semantics", "n_examples", "n_positive", "AUPRC", "AUROC"}
    if not required.issubset(frame.columns):
        raise HardContractError(f"PSPF v1.6.23 metrics schema is incomplete: {metrics_path}")
    rows = frame.loc[frame["model_name"].astype(str).str.casefold().eq("joint")]
    if len(rows) != 1:
        raise HardContractError(f"PSPF v1.6.23 metrics must contain exactly one Joint row: {metrics_path}")
    row = rows.iloc[0]
    expected = contract.snapshot.manifest["joint_result_contract"]
    for name in ("evaluation_semantics", "n_examples", "n_positive"):
        if str(row[name]) != str(expected[name]):
            raise HardContractError(f"PSPF v1.6.23 Joint contract differs for {name}: {row[name]} != {expected[name]}")
    for name in ("AUPRC", "AUROC"):
        value = float(row[name])
        if not np.isfinite(value) or not np.isclose(value, float(expected[name]), rtol=1e-14, atol=1e-15):
            raise HardContractError(f"PSPF v1.6.23 Joint contract differs for {name}: {value} != {expected[name]}")
    if int(row["n_examples"]) != len(contract.test_eval_edges) or int(row["n_positive"]) != int(contract.test_eval_labels.sum()):
        raise HardContractError("PSPF v1.6.23 Joint result is not aligned to the committed sealed test contract")
    return {
        "method": "PSPF P+C",
        "information_regime": "raw P+C scorer on the complete sealed-test universe",
        "AUPRC": float(row["AUPRC"]),
        "AUROC": float(row["AUROC"]),
        "aggregation": "single_frozen_run",
        "path": str(metrics_path),
        "test_evaluation_sha256": contract.hashes["test_evaluation_sha256"],
        "source_version": PSPF_SOURCE_VERSION,
        "scorer_semantics": "raw P+C Joint scorer over the complete sealed-test universe",
        "frozen_asset_audit": provenance,
        "evaluation_audit": {
            "status": "PASS",
            "n_examples": len(contract.test_eval_edges),
            "n_positive": int(contract.test_eval_labels.sum()),
            "semantics": expected["evaluation_semantics"],
            "evaluation_sha256": contract.hashes["test_evaluation_sha256"],
            "evaluation_hash_matches": True,
            "hash_source": "committed_v1.6.23_contract_snapshot",
        },
    }
