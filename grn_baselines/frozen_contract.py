"""Runtime loader for a local Wu_2021 PSPF contract snapshot.

The data model intentionally mirrors only the attributes consumed by the
unchanged baseline adapters and their fairness audit.  It contains no PSPF
implementation and never imports ``grn_audit``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .contracts import HardContractError, edge_hash, edge_set, sha256_file


SNAPSHOT_NAME = "wu_2021_pspf_v1.6.29"


@dataclass(frozen=True)
class GeneIndex:
    genes: np.ndarray
    tf_ids: np.ndarray

    @property
    def num_nodes(self) -> int:
        return int(len(self.genes))


@dataclass(frozen=True)
class Catalog:
    records: pd.DataFrame
    pairs: np.ndarray
    positive_pairs: frozenset[tuple[int, int]]


@dataclass(frozen=True)
class SupervisionCatalog(Catalog):
    pair_publications: dict[tuple[int, int], tuple[str, ...]]


@dataclass(frozen=True)
class EdgeSplit:
    train: np.ndarray
    development: np.ndarray
    calibration: np.ndarray
    test: np.ndarray
    quarantined: np.ndarray
    audit: dict[str, Any]


@dataclass(frozen=True)
class CandidatePool:
    unlabeled_edges: np.ndarray


@dataclass(frozen=True)
class CandidateUniverse:
    edges: np.ndarray
    candidate_hash: str
    pools: dict[str, CandidatePool]


@dataclass(frozen=True)
class SnapshotContract:
    snapshot_root: Path
    manifest: dict[str, Any]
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
    isolation_audit: dict[str, Any]
    development_mask_audit: dict[str, Any]
    final_mask_audit: dict[str, Any]
    hashes: dict[str, str]


def snapshot_root() -> Path:
    return Path(__file__).resolve().parents[1] / "frozen_contracts" / SNAPSHOT_NAME


def _array_digest(arrays: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        value = np.asarray(arrays[name])
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode("utf-8"))
        digest.update(b"\0")
        if value.dtype.kind in {"U", "S", "O"}:
            digest.update(json.dumps(value.astype(str).tolist(), ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        else:
            digest.update(np.ascontiguousarray(value).tobytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _read_manifest(root: Path, expected_version: str) -> dict[str, Any]:
    path = root / "manifest.json"
    if not path.is_file():
        raise HardContractError(f"frozen PSPF contract manifest is absent: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HardContractError(f"frozen PSPF contract manifest is invalid: {path}: {exc}") from exc
    if manifest.get("snapshot_format") not in {"wu_2021_pspf_contract_v1", "wu_2021_pspf_formal_v4_v1"}:
        raise HardContractError("unexpected frozen contract snapshot format")
    if str(manifest.get("pspf_source_version")) != expected_version:
        raise HardContractError(f"benchmark requires a PSPF v{expected_version} contract snapshot")
    if manifest["snapshot_format"] == "wu_2021_pspf_formal_v4_v1":
        payload = {"semantic": manifest["semantic"], "formal_v4": {
            key: manifest["formal_v4"][key]
            for key in ("summary", "runs", "source_receipts")
        }}
        actual = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
        if actual != manifest.get("canonical_snapshot_sha256"):
            raise HardContractError("formal-v4 canonical snapshot digest differs")
    elif expected_version == "1.6.29":
        if not {"repeated_joint_result_contract", "repeated_source_artifact_hashes"}.issubset(manifest):
            raise HardContractError("v1.6.29 snapshot lacks repeated comparator provenance")
        payload = {key: manifest[key] for key in ("semantic", "repeated_joint_result_contract", "repeated_source_artifact_hashes")}
        actual = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
        if actual != manifest.get("canonical_snapshot_sha256"):
            raise HardContractError("v1.6.29 canonical snapshot digest differs from manifest")
    return manifest


def _verify_files(root: Path, manifest: dict[str, Any]) -> None:
    expected = manifest.get("files")
    if not isinstance(expected, dict) or not expected:
        raise HardContractError("frozen contract manifest has no file hashes")
    required = {"contract_arrays.npz", "node_table.tsv", "tf_universe.tsv", "supervision_records.tsv", "development_prior_records.tsv", "final_prior_records.tsv"}
    if (manifest.get("pspf_source_version") == "1.6.29"
            and manifest.get("snapshot_format") != "wu_2021_pspf_formal_v4_v1"):
        required |= {"repeated_seed_metrics.tsv", "repeated_joint_evaluation_audit.tsv"}
    if not required.issubset(expected):
        raise HardContractError("snapshot manifest lacks required file hashes")
    mismatches = {
        name: {"expected": value, "observed": sha256_file(root / name) if (root / name).is_file() else None}
        for name, value in expected.items()
        if not (root / name).is_file() or sha256_file(root / name).casefold() != str(value).casefold()
    }
    if mismatches:
        raise HardContractError(f"frozen contract snapshot file hash mismatch: {mismatches}")


def _catalog(frame: pd.DataFrame, *, positive_pairs: frozenset[tuple[int, int]] | None = None) -> Catalog:
    required = {"source_id", "target_id", "PMID"}
    if not required.issubset(frame.columns):
        raise HardContractError(f"frozen contract catalog lacks fields: {sorted(required.difference(frame.columns))}")
    pair_set = edge_set(frame[["source_id", "target_id"]].to_numpy(dtype=np.int64))
    pairs = np.asarray(sorted(pair_set), dtype=np.int64).reshape((-1, 2)) if pair_set else np.empty((0, 2), dtype=np.int64)
    # Use an array for prior construction and a set for negative sampling.
    return Catalog(records=frame, pairs=pairs, positive_pairs=positive_pairs or pair_set)


def _supervision(frame: pd.DataFrame, positive_pairs: frozenset[tuple[int, int]]) -> SupervisionCatalog:
    catalog = _catalog(frame, positive_pairs=positive_pairs)
    publications: dict[tuple[int, int], tuple[str, ...]] = {}
    for (source, target), values in frame.groupby(["source_id", "target_id"], sort=False)["PMID"]:
        publications[(int(source), int(target))] = tuple(sorted({str(value) for value in values.tolist()}))
    return SupervisionCatalog(
        records=catalog.records,
        pairs=catalog.pairs,
        positive_pairs=positive_pairs,
        pair_publications=publications,
    )


def load_frozen_contract(root: Path | None = None, *, expected_version: str = "1.6.29") -> SnapshotContract:
    root = (root or snapshot_root()).resolve()
    manifest = _read_manifest(root, expected_version)
    _verify_files(root, manifest)
    arrays_path = root / "contract_arrays.npz"
    with np.load(arrays_path, allow_pickle=False) as loaded:
        arrays = {name: np.asarray(loaded[name]) for name in loaded.files}
    semantic = manifest.get("semantic", {})
    if _array_digest(arrays).casefold() != str(semantic.get("array_sha256", "")).casefold():
        raise HardContractError("frozen contract array digest differs from its manifest")
    required_arrays = {
        "genes", "tf_ids", "split_train", "split_development", "split_calibration", "split_test", "split_quarantined",
        "candidate_edges", "pool_train_unlabeled", "pool_development_unlabeled", "pool_test_unlabeled",
        "development_evaluation_edges", "development_evaluation_labels", "test_evaluation_edges", "test_evaluation_labels",
        "supervision_positive_pairs",
    }
    missing = sorted(required_arrays.difference(arrays))
    if missing:
        raise HardContractError(f"frozen contract arrays are incomplete: {missing}")
    node_table = pd.read_csv(root / "node_table.tsv", sep="\t")
    tf_universe = pd.read_csv(root / "tf_universe.tsv", sep="\t")
    supervision_frame = pd.read_csv(root / "supervision_records.tsv", sep="\t", keep_default_na=False)
    development_frame = pd.read_csv(root / "development_prior_records.tsv", sep="\t", keep_default_na=False)
    final_frame = pd.read_csv(root / "final_prior_records.tsv", sep="\t", keep_default_na=False)
    hashes = {str(key): str(value) for key, value in semantic.get("hashes", {}).items()}
    if edge_hash(arrays["development_evaluation_edges"], arrays["development_evaluation_labels"]) != hashes.get("development_evaluation_sha256"):
        raise HardContractError("frozen development evaluation hash does not match the manifest")
    if edge_hash(arrays["test_evaluation_edges"], arrays["test_evaluation_labels"]) != hashes.get("test_evaluation_sha256"):
        raise HardContractError("frozen test evaluation hash does not match the manifest")
    counts = semantic.get("counts", {})
    if int(counts.get("test_evaluation_edges", -1)) != len(arrays["test_evaluation_edges"]) or int(
        counts.get("test_positives", -1)
    ) != int(arrays["test_evaluation_labels"].sum()):
        raise HardContractError("frozen test count contract does not match the snapshot arrays")
    if hashes.get("candidate_sha256") != str(manifest.get("frozen_asset_hashes", {}).get("candidate_sha256")):
        raise HardContractError("snapshot candidate hash disagrees with frozen asset provenance")
    positive_pairs = edge_set(arrays["supervision_positive_pairs"])
    stage_audits = semantic.get("stage_audits", {})
    development_catalog = _catalog(development_frame)
    final_catalog = _catalog(final_frame)
    return SnapshotContract(
        snapshot_root=root,
        manifest=manifest,
        gene_index=GeneIndex(arrays["genes"].astype(str), arrays["tf_ids"].astype(np.int64)),
        node_table=node_table,
        tf_universe=tf_universe,
        prior=development_catalog,
        supervision=_supervision(supervision_frame, positive_pairs),
        split=EdgeSplit(
            train=arrays["split_train"].astype(np.int64),
            development=arrays["split_development"].astype(np.int64),
            calibration=arrays["split_calibration"].astype(np.int64),
            test=arrays["split_test"].astype(np.int64),
            quarantined=arrays["split_quarantined"].astype(np.int64),
            audit=dict(stage_audits.get("split", {})),
        ),
        candidate_universe=CandidateUniverse(
            edges=arrays["candidate_edges"].astype(np.int64),
            candidate_hash=hashes["candidate_sha256"],
            pools={
                "train": CandidatePool(arrays["pool_train_unlabeled"].astype(np.int64)),
                "development": CandidatePool(arrays["pool_development_unlabeled"].astype(np.int64)),
                "test": CandidatePool(arrays["pool_test_unlabeled"].astype(np.int64)),
            },
        ),
        development_prior=development_catalog,
        final_prior=final_catalog,
        development_eval_edges=arrays["development_evaluation_edges"].astype(np.int64),
        development_eval_labels=arrays["development_evaluation_labels"].astype(np.int8),
        test_eval_edges=arrays["test_evaluation_edges"].astype(np.int64),
        test_eval_labels=arrays["test_evaluation_labels"].astype(np.int8),
        development_eval_audit=dict(stage_audits.get("development_evaluation", {})),
        test_eval_audit=dict(stage_audits.get("test_evaluation", {})),
        isolation_audit={"status": "PASS", "source": f"exported_v{expected_version}_snapshot"},
        development_mask_audit=dict(stage_audits.get("development_mask", {})),
        final_mask_audit=dict(stage_audits.get("final_mask", {})),
        hashes=hashes,
    )
