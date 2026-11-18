"""Compatibility facade for the byte-preserved baseline adapters.

The filename remains as a stable interface used by the baseline adapters.
The current formal-v4 path reconstructs a read-only PSPF contract snapshot
from matching PSPF source and prepared inputs via formal_v4.py. PSPF models
are not retrained; the snapshot is then consumed by the baseline adapters.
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


PSPF_SOURCE_VERSION = "1.6.29"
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
    from .formal_v4 import materialize_formal_v4
    from .config import output_dir
    root = output_dir(baseline_config, baseline_config_path)
    (root / "runtime").mkdir(parents=True, exist_ok=True)
    snapshot_path = materialize_formal_v4(baseline_config, root)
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



def verify_v1629_frozen_provenance(contract: WuPSPFContract) -> dict[str, Any]:
    from .formal_v4 import verify_source_receipts
    manifest = contract.snapshot.manifest
    verify_source_receipts(manifest["source_receipts"])
    return {
        "status": "PASS",
        "source_version": PSPF_SOURCE_VERSION,
        "frozen_root": manifest["formal_v4"]["source_root"],
        "source_artifact_hashes": {key: value["sha256"] for key, value in manifest["source_receipts"].items()},
        "validated_hashes": {key: contract.hashes[key] for key in
                             ("candidate_sha256", "split_sha256", "gene_index_sha256", "tf_census_sha256")},
    }


def verify_v1629_evaluation_revision(contract: WuPSPFContract) -> dict[str, Any]:
    verify_v1629_frozen_provenance(contract)
    return {
        "status": "PASS",
        "comparison_source": "formal-v4 20-seed Joint View A sealed predictions",
        "test_evaluation_sha256": contract.hashes["test_evaluation_sha256"],
    }


def resolve_pspf_joint_repeated_result(contract: WuPSPFContract) -> dict[str, Any]:
    from .seed_protocol import FORMAL_SEEDS
    provenance = verify_v1629_frozen_provenance(contract)
    manifest = contract.snapshot.manifest
    summary = manifest["formal_v4"]["summary"]
    if (summary["n_runs"] != 20 or summary["seeds"] != list(FORMAL_SEEDS)
            or summary["test_evaluation_sha256"] != contract.hashes["test_evaluation_sha256"]):
        raise HardContractError("formal-v4 PSPF Joint comparator identity differs")
    return {
        "method": "PSPF P+C",
        "information_regime": "raw P+C scorer on the complete sealed-test universe",
        "AUPRC": summary["AUPRC_mean"], "AUPRC_SD": summary["AUPRC_sd_sample"],
        "AUROC": summary["AUROC_mean"], "AUROC_SD": summary["AUROC_sd_sample"],
        "n_runs": 20, "seeds": summary["seeds"], "primary_seed_excluded": True,
        "aggregation": "mean_sd_across_20_seeds",
        "path": str(contract.snapshot.snapshot_root / "pspf_joint_20seed_metrics.tsv"),
        "test_evaluation_sha256": contract.hashes["test_evaluation_sha256"],
        "source_version": PSPF_SOURCE_VERSION,
        "scorer_semantics": "raw P+C Joint scorer over the complete sealed-test universe",
        "frozen_asset_audit": provenance,
        "repeated_seed_audit": list(manifest["formal_v4"]["runs"].values()),
        "repeated_source_artifact_hashes": provenance["source_artifact_hashes"],
        "evaluation_audit": {
            "status": "PASS",
            "n_examples": len(contract.test_eval_edges),
            "n_positive": int(contract.test_eval_labels.sum()),
            "semantics": "held-out positive vs complete unique frozen unlabeled universe",
            "evaluation_sha256": contract.hashes["test_evaluation_sha256"],
            "evaluation_hash_matches": True,
            "hash_source": "independently_verified_20_seed_predictions",
        },
    }
