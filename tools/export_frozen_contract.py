#!/usr/bin/env python
"""Export or verify the small Wu_2021 PSPF v1.6.29 benchmark contract.

This is a historical maintenance utility for exporting and checking a PSPF
contract snapshot. The current formal benchmark instead rebuilds and validates
the matched PSPF contract at runtime; grn_baselines.formal_v4 dynamically loads
PSPF source modules read-only. This tool is not the current formal-v4 path.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grn_baselines.pspf_repeated import audit_repeated_joint


SOURCE_VERSION = "1.6.29"

SNAPSHOT_FILES = (
    "contract_arrays.npz",
    "node_table.tsv",
    "tf_universe.tsv",
    "supervision_records.tsv",
    "development_prior_records.tsv",
    "final_prior_records.tsv",
    "repeated_seed_metrics.tsv",
    "repeated_joint_evaluation_audit.tsv",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    """Convert frozen-core audit objects into deterministic JSON values."""
    if dataclasses.is_dataclass(value):
        return _json_safe(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dict__"):
        return _json_safe(vars(value))
    return value


def _canonical_json(value: Any) -> bytes:
    return json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _array_digest(arrays: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        value = np.asarray(arrays[name])
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(_canonical_json(list(value.shape)))
        digest.update(b"\0")
        if value.dtype.kind in {"U", "S", "O"}:
            digest.update(_canonical_json(value.astype(str).tolist()))
        else:
            digest.update(np.ascontiguousarray(value).tobytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _write_table(frame: pd.DataFrame, path: Path) -> str:
    frame.to_csv(path, sep="\t", index=False, lineterminator="\n")
    return _sha256_file(path)


def _load_frozen_api(frozen_root: Path) -> tuple[Any, Any, Any, Any]:
    code_root = frozen_root / "code"
    if not (code_root / "grn_audit" / "_frozen_core.py").is_file():
        raise RuntimeError(f"v{SOURCE_VERSION} frozen code is missing grn_audit: {code_root}")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(code_root))
    from grn_audit.version import SCRIPT_VERSION
    if SCRIPT_VERSION != SOURCE_VERSION:
        raise RuntimeError(f"PSPF source version differs: {SCRIPT_VERSION} != {SOURCE_VERSION}")
    from grn_audit import _frozen_core as core  # maintenance import only
    from grn_audit import evidence, features, splits  # maintenance import only

    return core, evidence, features, splits


def _invisible_pairs(*arrays: np.ndarray) -> frozenset[tuple[int, int]]:
    directed = {(int(source), int(target)) for array in arrays for source, target in np.asarray(array).tolist()}
    return frozenset(directed | {(target, source) for source, target in directed})


def _prepared_input_hashes(run_config: dict[str, Any]) -> dict[str, str]:
    output: dict[str, str] = {}
    for key, value in sorted(run_config["inputs"].items()):
        if value:
            path = Path(value)
            if not path.is_file():
                raise RuntimeError(f"prepared input is unavailable: {key}: {path}")
            output[key] = _sha256_file(path)
    return output


def _build_contract(frozen_root: Path) -> dict[str, Any]:
    core, evidence, features, splits = _load_frozen_api(frozen_root)
    config_path = frozen_root / "cohort_runs" / "wu_2021" / "run_config.generated.json"
    result_root = frozen_root / "cohort_runs" / "wu_2021" / "results"
    run_config = json.loads(config_path.read_text(encoding="utf-8"))
    if run_config.get("study", {}).get("cohort") != "wu_2021":
        raise RuntimeError("frozen run config is not the Wu_2021 contract")
    if run_config.get("training", {}).get("seed") != 4217:
        raise RuntimeError("Wu primary seed must remain 4217")
    inputs = {
        key: core.read_table(Path(value))
        for key, value in run_config["inputs"].items()
        if value is not None
    }
    gene_index, node_table = features.build_gene_index(
        inputs["gene_table"], inputs["tf_universe"], inputs["marker_gate"], run_config
    )
    prior = core.build_prior_catalog(inputs["direct_priors"], gene_index, run_config)
    supervision = core.build_supervision_catalog(inputs["supervision_labels"], gene_index)
    core.validate_collectri_edge_effects(inputs["collectri_edge_effects"], prior, gene_index)
    evidence.validate_evidence_isolation(supervision, prior, run_config)
    split = splits.build_or_load_split(supervision, prior, gene_index, run_config, inputs.get("split_manifest"))
    candidate_universe = splits.build_candidate_universe(gene_index, split, run_config)
    development_edges, development_labels, development_audit = core.make_evaluation_set(
        split.development, candidate_universe.pools["development"]
    )
    test_edges, test_labels, test_audit = core.make_evaluation_set(split.test, candidate_universe.pools["test"])
    development_prior, development_mask_audit = core.stage_specific_prior_catalog(
        prior,
        supervision,
        _invisible_pairs(split.development, split.calibration, split.test, split.quarantined),
        stage_name="development",
    )
    final_prior, final_mask_audit = core.stage_specific_prior_catalog(
        prior,
        supervision,
        _invisible_pairs(split.calibration, split.test, split.quarantined),
        stage_name="final",
    )
    return {
        "config_path": config_path,
        "result_root": result_root,
        "run_config": run_config,
        "gene_index": gene_index,
        "node_table": node_table,
        "tf_universe": inputs["tf_universe"],
        "supervision": supervision,
        "split": split,
        "candidate_universe": candidate_universe,
        "development_prior": development_prior,
        "final_prior": final_prior,
        "development_edges": development_edges,
        "development_labels": development_labels,
        "test_edges": test_edges,
        "test_labels": test_labels,
        "development_audit": development_audit,
        "test_audit": test_audit,
        "development_mask_audit": development_mask_audit,
        "final_mask_audit": final_mask_audit,
        "prepared_input_hashes": _prepared_input_hashes(run_config),
        "split_sha256": splits.split_sha256(split),
        "gene_index_sha256": features.gene_index_sha256(gene_index),
        "tf_census_sha256": features.tf_census_sha256(inputs["tf_universe"]),
    }


def _write_snapshot(frozen_root: Path, destination: Path, repeated_metrics: Path, source_zip: Path) -> dict[str, Any]:
    source = _build_contract(frozen_root)
    destination.mkdir(parents=True, exist_ok=False)
    split = source["split"]
    candidates = source["candidate_universe"]
    arrays = {
        "genes": np.asarray(source["gene_index"].genes, dtype="U"),
        "tf_ids": np.asarray(source["gene_index"].tf_ids, dtype=np.int64),
        "split_train": np.asarray(split.train, dtype=np.int64),
        "split_development": np.asarray(split.development, dtype=np.int64),
        "split_calibration": np.asarray(split.calibration, dtype=np.int64),
        "split_test": np.asarray(split.test, dtype=np.int64),
        "split_quarantined": np.asarray(split.quarantined, dtype=np.int64),
        "candidate_edges": np.asarray(candidates.edges, dtype=np.int64),
        "pool_train_unlabeled": np.asarray(candidates.pools["train"].unlabeled_edges, dtype=np.int64),
        "pool_development_unlabeled": np.asarray(candidates.pools["development"].unlabeled_edges, dtype=np.int64),
        "pool_test_unlabeled": np.asarray(candidates.pools["test"].unlabeled_edges, dtype=np.int64),
        "development_evaluation_edges": np.asarray(source["development_edges"], dtype=np.int64),
        "development_evaluation_labels": np.asarray(source["development_labels"], dtype=np.int8),
        "test_evaluation_edges": np.asarray(source["test_edges"], dtype=np.int64),
        "test_evaluation_labels": np.asarray(source["test_labels"], dtype=np.int8),
        "supervision_positive_pairs": np.asarray(sorted(source["supervision"].positive_pairs), dtype=np.int64),
    }
    np.savez_compressed(destination / "contract_arrays.npz", **arrays)
    table_hashes = {
        "node_table.tsv": _write_table(source["node_table"], destination / "node_table.tsv"),
        "tf_universe.tsv": _write_table(source["tf_universe"], destination / "tf_universe.tsv"),
        "supervision_records.tsv": _write_table(source["supervision"].records, destination / "supervision_records.tsv"),
        "development_prior_records.tsv": _write_table(
            source["development_prior"].records, destination / "development_prior_records.tsv"
        ),
        "final_prior_records.tsv": _write_table(source["final_prior"].records, destination / "final_prior_records.tsv"),
    }
    assets_path = source["result_root"] / "frozen_inputs" / "frozen_asset_hashes.json"
    metrics_path = source["result_root"] / "view_a" / "deterministic_models" / "sealed_test_metrics.tsv"
    primary_view_path = source["result_root"] / "view_a" / "view_a_manifest.json"
    predictions_path = source["result_root"] / "view_a" / "deterministic_models" / "sealed_test_predictions.tsv"
    prepared_manifest = frozen_root / "cohort_runs" / "wu_2021" / "prepared_inputs" / "prepared_inputs_manifest.json"
    release_manifest_path = frozen_root / "v1_6_29_release_manifest.json"
    if source_zip.parent != frozen_root:
        raise RuntimeError("source ZIP must be inside the frozen v1.6.29 root")
    for path in (assets_path, metrics_path, predictions_path, primary_view_path, prepared_manifest, release_manifest_path, source_zip):
        if not path.is_file():
            raise RuntimeError(f"required frozen v{SOURCE_VERSION} artifact is missing: {path}")
    frozen_assets = json.loads(assets_path.read_text(encoding="utf-8"))
    hashes = {
        "candidate_sha256": str(candidates.candidate_hash),
        "gene_index_sha256": source["gene_index_sha256"],
        "split_sha256": source["split_sha256"],
        "tf_census_sha256": source["tf_census_sha256"],
        "development_evaluation_sha256": hashlib.sha256(
            pd.DataFrame(source["development_edges"], columns=["source_id", "target_id"])
            .assign(label=np.asarray(source["development_labels"], dtype=np.int64))
            .to_csv(index=False, lineterminator="\n")
            .encode("utf-8")
        ).hexdigest(),
        "test_evaluation_sha256": hashlib.sha256(
            pd.DataFrame(source["test_edges"], columns=["source_id", "target_id"])
            .assign(label=np.asarray(source["test_labels"], dtype=np.int64))
            .to_csv(index=False, lineterminator="\n")
            .encode("utf-8")
        ).hexdigest(),
    }
    if {key: str(frozen_assets.get(key, "")) for key in frozen_assets if key.endswith("sha256")} != {
        key: value for key, value in hashes.items() if key in frozen_assets
    }:
        raise RuntimeError("frozen asset manifest and reconstructed source contract disagree")
    if len(source["test_edges"]) != 8246 or int(np.asarray(source["test_labels"]).sum()) != 13:
        raise RuntimeError("reconstructed Wu test contract must contain 8,246 edges and 13 positives")
    repeated_audit, repeated_summary, repeated_hashes = audit_repeated_joint(
        repeated_metrics, source["test_edges"], source["test_labels"], hashes
    )
    primary_view = json.loads(primary_view_path.read_text(encoding="utf-8"))
    if primary_view.get("frozen_hyperparameters_sha256") != repeated_summary["frozen_hyperparameters_sha256"]:
        raise RuntimeError("repeated Joint hyperparameters differ from primary frozen rules")
    if not isinstance(primary_view.get("epoch_rules", {}).get("joint"), int) or primary_view["epoch_rules"]["joint"] <= 0:
        raise RuntimeError("primary Joint epoch rule is invalid")
    shutil.copyfile(repeated_metrics, destination / "repeated_seed_metrics.tsv")
    _write_table(repeated_audit, destination / "repeated_joint_evaluation_audit.tsv")
    semantic = {
        "array_sha256": _array_digest(arrays),
        "table_sha256": table_hashes,
        "hashes": hashes,
        "counts": {
            "nodes": int(source["gene_index"].num_nodes),
            "tfs": int(len(source["gene_index"].tf_ids)),
            "candidates": int(len(candidates.edges)),
            "development_evaluation_edges": int(len(source["development_edges"])),
            "development_positives": int(np.asarray(source["development_labels"]).sum()),
            "test_evaluation_edges": int(len(source["test_edges"])),
            "test_positives": int(np.asarray(source["test_labels"]).sum()),
        },
        # Evaluation arrays live in contract_arrays.npz.  The manifest keeps
        # only their concise audit summary, rather than repeating thousands of
        # edge rows in a supposedly human-readable provenance file.
        "stage_audits": {
            "split": split.audit,
            "development_evaluation": {
                "n_examples": int(len(source["development_edges"])),
                "n_positive": int(np.asarray(source["development_labels"]).sum()),
                "n_unlabeled": int(len(source["development_edges"]) - np.asarray(source["development_labels"]).sum()),
            },
            "test_evaluation": {
                "n_examples": int(len(source["test_edges"])),
                "n_positive": int(np.asarray(source["test_labels"]).sum()),
                "n_unlabeled": int(len(source["test_edges"]) - np.asarray(source["test_labels"]).sum()),
            },
            "development_mask": source["development_mask_audit"],
            "final_mask": source["final_mask_audit"],
        },
    }
    canonical_hash = hashlib.sha256(_canonical_json({
        "semantic": semantic, "repeated_joint_result_contract": repeated_summary,
        "repeated_source_artifact_hashes": repeated_hashes,
    })).hexdigest()
    manifest = {
        "snapshot_format": "wu_2021_pspf_contract_v1",
        "pspf_source_version": SOURCE_VERSION,
        "pspf_source_zip": {
            "name": source_zip.name,
            "sha256": _sha256_file(source_zip),
        },
        "source_artifact_hashes": {
            "run_config.generated.json": _sha256_file(source["config_path"]),
            "frozen_asset_hashes.json": _sha256_file(assets_path),
        "sealed_test_metrics.tsv": _sha256_file(metrics_path),
        "sealed_test_predictions.tsv": _sha256_file(predictions_path),
        "primary_view_a_manifest.json": _sha256_file(primary_view_path),
        "prepared_inputs_manifest.json": _sha256_file(prepared_manifest),
        "release_manifest.json": _sha256_file(release_manifest_path),
        },
        "prepared_input_sha256": source["prepared_input_hashes"],
        "frozen_asset_hashes": frozen_assets,
        "semantic": semantic,
        "repeated_joint_result_contract": repeated_summary,
        "repeated_source_artifact_hashes": repeated_hashes,
        "canonical_snapshot_sha256": canonical_hash,
        "files": {name: _sha256_file(destination / name) for name in SNAPSHOT_FILES},
        "provenance": "Exported read-only from frozen/v1.6.29; PSPF is a frozen comparator, never trained by this benchmark.",
    }
    (destination / "manifest.json").write_text(
        json.dumps(_json_safe(manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest



def _export(frozen_root: Path, destination: Path, repeated_metrics: Path, source_zip: Path) -> dict[str, Any]:
    if destination.exists():
        raise RuntimeError(f"refusing to overwrite snapshot destination: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pspf_export_", dir=destination.parent) as temporary:
        staged = Path(temporary) / "snapshot"
        manifest = _write_snapshot(frozen_root, staged, repeated_metrics, source_zip)
        staged.rename(destination)
    return manifest

def _verify(frozen_root: Path, committed: Path, repeated_metrics: Path, source_zip: Path) -> None:
    manifest_path = committed / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"committed snapshot manifest is missing: {manifest_path}")
    expected = json.loads(manifest_path.read_text(encoding="utf-8"))["canonical_snapshot_sha256"]
    with tempfile.TemporaryDirectory(prefix="wu_pspf_contract_") as temporary:
        regenerated = _export(frozen_root, Path(temporary) / "snapshot", repeated_metrics, source_zip)
    if regenerated["canonical_snapshot_sha256"] != expected:
        raise RuntimeError(
            "regenerated snapshot canonical hash differs from the committed snapshot: "
            f"{regenerated['canonical_snapshot_sha256']} != {expected}"
        )
    print(f"SNAPSHOT_VERIFY_PASS {expected}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeated-seed-metrics", required=True, type=Path)
    parser.add_argument("--source-zip", required=True, type=Path)
    parser.add_argument("--verify", action="store_true", help="regenerate in a temporary directory and compare canonical hash")
    args = parser.parse_args()
    frozen_root = args.frozen_root.resolve()
    if frozen_root.name not in {"v1_6_29", "v1.6.29"}:
        raise RuntimeError("frozen root must be the explicit v1.6.29 archive directory (v1_6_29 or v1.6.29)")
    destination = args.output.resolve()
    if destination == frozen_root or frozen_root in destination.parents:
        raise RuntimeError("refusing to write a snapshot inside the read-only PSPF root")
    if args.verify:
        _verify(frozen_root, destination, args.repeated_seed_metrics.resolve(), args.source_zip.resolve())
    else:
        if args.output.exists():
            raise RuntimeError(f"refusing to overwrite snapshot destination: {args.output}")
        manifest = _export(frozen_root, destination, args.repeated_seed_metrics.resolve(), args.source_zip.resolve())
        print(f"SNAPSHOT_EXPORT_PASS {manifest['canonical_snapshot_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
