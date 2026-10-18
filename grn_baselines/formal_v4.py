"""Audited, read-only PSPF formal-v4 Wu contract materialization.

The PSPF archive supplies the original code, prepared inputs and completed
20-seed View A results. We NEVER synthesize a release ZIP or a comparator.
Only the baseline output/runtime directory is written.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

import numpy as np
import pandas as pd

from .contracts import HardContractError, edge_hash, require_file, sha256_file
from .evaluation.common_evaluator import evaluate_edges
from .frozen_contract import _array_digest
from .seed_protocol import FORMAL_SEEDS

REGISTRY_SHA256 = "c8d78728bc444a64c23d505d946fc86c6d7759ea3f351cefaad79cfe7941c999"
HPO_SHA256 = "980328e88e39bb60451f09a336bed4e7aa1e59e84a67205438292749b6573141"
SNAPSHOT_FORMAT = "wu_2021_pspf_formal_v4_v1"
PSPF_PROTOCOL = "prior-context-support-provenance-v3.11"
PRIOR_ROUTING = "P_EDS_Joint_Rewired_decoder_publication__GAT_message_pair_masked_v2"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(require_file(path, "formal PSPF JSON").read_text(encoding="utf-8"))
    except (ValueError, UnicodeError) as exc:
        raise HardContractError(f"invalid formal PSPF JSON: {path}") from exc
    if not isinstance(value, dict):
        raise HardContractError(f"formal PSPF JSON must be an object: {path}")
    return value


def _path(config: dict[str, Any], key: str, default: Path) -> Path:
    raw = config.get(key)
    return Path(raw).expanduser().resolve() if raw else default.resolve()


def formal_paths(config: dict[str, Any]) -> dict[str, Path]:
    raw = config.get("pspf_formal_root")
    if not isinstance(raw, str) or not raw.strip():
        raise HardContractError("set pspf_formal_root to the real PSPF_reproduction_rerun_20261016_01 directory")
    base = Path(raw).expanduser().resolve()
    return {
        "root": base,
        "code": _path(config, "pspf_formal_code_root", base / "code"),
        "inputs": _path(config, "pspf_wu_prepared_inputs_root", base / "prepared_inputs" / "wu_2021"),
        "results": _path(config, "pspf_wu_results_root", base / "formal_results_10workers" / "wu_2021"),
        "base_config": _path(config, "pspf_wu_base_config", base / "prepared_configs" / "wu_2021" / "run_config.generated.json"),
    }


def _receipt(path: Path) -> dict[str, str]:
    path = require_file(path, "formal PSPF source artifact")
    return {"path": str(path.resolve()), "sha256": sha256_file(path)}


def verify_source_receipts(receipts: dict[str, Any]) -> None:
    if not isinstance(receipts, dict) or not receipts:
        raise HardContractError("formal-v4 source receipts are absent")
    for key, receipt in receipts.items():
        if not isinstance(receipt, dict) or set(receipt) != {"path", "sha256"}:
            raise HardContractError(f"invalid formal-v4 source receipt: {key}")
        path = require_file(Path(receipt["path"]), f"formal-v4 source {key}")
        if sha256_file(path) != receipt["sha256"]:
            raise HardContractError(f"formal-v4 source artifact changed since snapshot: {key}")


def _pspf_api(code: Path):
    if not (code / "grn_audit" / "_frozen_core.py").is_file():
        raise HardContractError(f"PSPF formal-v4 source code is absent: {code}")
    source = str(code)
    if "grn_audit" in sys.modules:
        loaded = getattr(sys.modules["grn_audit"], "__file__", "") or ""
        if not Path(loaded).resolve().is_relative_to(code):
            raise HardContractError("another PSPF grn_audit package is already loaded")
    else:
        sys.path.insert(0, source)
    core = importlib.import_module("grn_audit._frozen_core")
    evidence = importlib.import_module("grn_audit.evidence")
    features = importlib.import_module("grn_audit.features")
    splits = importlib.import_module("grn_audit.splits")
    configuration = importlib.import_module("grn_audit.config")
    version = importlib.import_module("grn_audit.version")
    if version.SCRIPT_VERSION != "1.6.29":
        raise HardContractError(f"unexpected PSPF formal source version: {version.SCRIPT_VERSION}")
    return core, evidence, features, splits, configuration


def _invisible(*parts: np.ndarray) -> frozenset[tuple[int, int]]:
    direct = {(int(a), int(b)) for p in parts for a, b in np.asarray(p).tolist()}
    return frozenset(direct | {(b, a) for a, b in direct})


def _write_table(frame: pd.DataFrame, path: Path) -> str:
    frame.to_csv(path, sep="\t", index=False, lineterminator="\n")
    return sha256_file(path)


def _canonical_hash(value: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                                     default=lambda x: x.item() if isinstance(x, np.generic) else str(x)
                                     ).encode("utf-8")).hexdigest()


def _rebuild(paths: dict[str, Path]) -> dict[str, Any]:
    core, evidence, features, splits, configuration = _pspf_api(paths["code"])
    base = paths["base_config"]
    config, _, warnings = configuration.load_config(base)
    if warnings or config["study"]["cohort"] != "wu_2021" or config["study"]["protocol_version"] != PSPF_PROTOCOL:
        raise HardContractError(f"PSPF formal-v4 base run config is incompatible: {warnings}")
    if config["training"]["seed"] != 4217 or config["run"]["run_role"] != "primary" or float(config["run"]["pi_run"]) != 0.05:
        raise HardContractError("Wu PSPF base config is not the frozen primary scaffold")
    # Do not follow stale absolute prepared-input paths from a copied release.
    # Rebind ONLY file locations, retaining every other scientific configuration.
    source_paths = {key: paths["inputs"] / Path(raw).name
                    for key, raw in config["inputs"].items() if raw is not None}
    tables = {key: core.read_table(require_file(path, f"PSPF prepared {key}"))
              for key, path in source_paths.items()}
    gene_index, nodes = features.build_gene_index(
        tables["gene_table"], tables["tf_universe"], tables["marker_gate"], config)
    prior = evidence.build_base_prior_catalog(tables["direct_priors"], gene_index, config)
    supervision = evidence.build_supervision_catalog(tables["supervision_labels"], gene_index)
    evidence.validate_collectri_edge_effects(tables["collectri_edge_effects"], prior, gene_index)
    evidence.validate_evidence_isolation(supervision, prior, config)
    split = splits.build_or_load_split(supervision, prior, gene_index, config, tables.get("split_manifest"))
    universe = splits.build_candidate_universe(gene_index, split, config)
    dev_edges, dev_labels, _ = core.make_evaluation_set(
        split.development, universe.pools["development"])
    test_edges, test_labels, _ = core.make_evaluation_set(split.test, universe.pools["test"])
    dev_prior, dev_audit = core.stage_specific_prior_catalog(
        prior, supervision,
        _invisible(split.development, split.calibration, split.test, split.quarantined),
        stage_name="development")
    final_prior, final_audit = core.stage_specific_prior_catalog(
        prior, supervision, _invisible(split.calibration, split.test, split.quarantined),
        stage_name="final")
    candidates = universe.edges
    hashes = {
        "candidate_sha256": universe.candidate_hash,
        "gene_index_sha256": features.gene_index_sha256(gene_index),
        "tf_census_sha256": features.tf_census_sha256(tables["tf_universe"]),
        "split_sha256": splits.split_sha256(split),
        "development_evaluation_sha256": edge_hash(dev_edges, dev_labels),
        "test_evaluation_sha256": edge_hash(test_edges, test_labels),
    }
    if len(candidates) != 82474 or len(gene_index.genes) != 960 or len(gene_index.tf_ids) != 86:
        raise HardContractError("Wu formal-v4 gene/TF/candidate universe is not frozen")
    if len(test_edges) != 8246 or int(test_labels.sum()) != 13:
        raise HardContractError("Wu formal-v4 sealed-test count differs from the frozen contract")
    return locals()


def _comparator(source: dict[str, Any], paths: dict[str, Path],
                receipts: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    code, results = paths["code"], paths["results"]
    registry_path = code / "frozen_inputs" / "formal_seed_registry_20261015.json"
    hpo_path = code / "frozen_inputs" / "formal_v4_hyperparameters_20261015.json"
    if sha256_file(require_file(registry_path, "frozen seed registry")) != REGISTRY_SHA256:
        raise HardContractError("PSPF formal 20-seed roster fingerprint differs")
    if sha256_file(require_file(hpo_path, "frozen formal-v4 HPO")) != HPO_SHA256:
        raise HardContractError("PSPF formal-v4 HPO fingerprint differs")
    registry = _read_json(registry_path)
    if (registry.get("contract") != "pspf-formal-seed-registry-v1"
            or tuple(registry.get("seeds", [])) != FORMAL_SEEDS):
        raise HardContractError("PSPF formal 20-seed registry membership/order differs")
    receipts["roster"] = _receipt(registry_path)
    receipts["hpo"] = _receipt(hpo_path)
    receipts["source_core"] = _receipt(code / "grn_audit" / "_frozen_core.py")
    receipts["source_features"] = _receipt(code / "grn_audit" / "features.py")
    receipts["source_config"] = _receipt(code / "grn_audit" / "config.py")
    receipts["base_config"] = _receipt(paths["base_config"])
    for key, path in source["source_paths"].items():
        receipts["prepared/" + key] = _receipt(path)
    rows: list[dict[str, Any]] = []
    run_audits: dict[str, Any] = {}
    config_shas: set[str] = set()
    for seed in FORMAL_SEEDS:
        root = results / f"seed_{seed}"
        run_path = root / "run_manifest.json"
        view_path = root / "view_a" / "view_a_manifest.json"
        assets_path = root / "frozen_inputs" / "frozen_asset_hashes.json"
        run = _read_json(run_path)
        view = _read_json(view_path)
        assets = _read_json(assets_path)
        if (run.get("status") != "COMPLETE" or run.get("release_version") != "1.6.29"
                or run.get("run_role") != "primary" or float(run.get("pi_run", -1)) != 0.05):
            raise HardContractError(f"PSPF seed {seed} is not a completed formal-v4 primary run")
        if (view.get("protocol") != PSPF_PROTOCOL
                or view.get("direct_prior_routing") != PRIOR_ROUTING
                or view.get("architecture_contract", {}).get("decoder_activation") != "LeakyReLU"
                or view.get("frozen_hyperparameters_sha256") != HPO_SHA256):
            raise HardContractError(f"PSPF seed {seed} does not match the frozen formal-v4 architecture")
        for key in ("candidate_sha256", "gene_index_sha256", "tf_census_sha256", "split_sha256"):
            if view.get(key) != source["hashes"][key] or assets.get(key) != source["hashes"][key]:
                raise HardContractError(f"PSPF seed {seed} {key} differs from the rebuilt contract")
        for key, value in (("nodes", 960), ("tfs", 86), ("candidates", 82474)):
            if assets.get(key) != value:
                raise HardContractError(f"PSPF seed {seed} {key} count differs")
        if view.get("run_metadata") != {"run_role": "primary", "pi_run": 0.05, "pi_primary": 0.05}:
            raise HardContractError(f"PSPF seed {seed} View A metadata differs")
        config_sha = view.get("config_sha256")
        if not isinstance(config_sha, str) or len(config_sha) != 64 or config_sha in config_shas:
            raise HardContractError(f"PSPF seed {seed} has missing/duplicate config identity")
        config_shas.add(config_sha)
        artifact = view.get("sealed_test_predictions_artifact")
        if not isinstance(artifact, dict) or artifact.get("path") != "deterministic_models/sealed_test_predictions.tsv":
            raise HardContractError(f"PSPF seed {seed} lacks the formal sealed prediction receipt")
        prediction_path = root / "view_a" / artifact["path"]
        if sha256_file(require_file(prediction_path, "PSPF sealed predictions")) != artifact.get("sha256"):
            raise HardContractError(f"PSPF seed {seed} sealed prediction fingerprint differs")
        predictions = pd.read_csv(prediction_path, sep="\t")
        required = {"source_id", "target_id", "label", "score_joint"}
        if not required.issubset(predictions) or len(predictions) != 8246 or int(predictions["label"].sum()) != 13:
            raise HardContractError(f"PSPF seed {seed} sealed prediction schema/dimensions differ")
        if not np.array_equal(predictions[["source_id", "target_id"]].to_numpy(), source["test_edges"]):
            raise HardContractError(f"PSPF seed {seed} sealed edge identities or order differ")
        if not np.array_equal(predictions["label"].to_numpy(), source["test_labels"]):
            raise HardContractError(f"PSPF seed {seed} sealed labels differ")
        values = pd.to_numeric(predictions["score_joint"], errors="coerce").to_numpy(float)
        if not np.isfinite(values).all():
            raise HardContractError(f"PSPF seed {seed} Joint scores are nonfinite")
        measured = evaluate_edges(source["test_labels"], values, model_name="joint", split_name="test", precision_k=100)
        metrics_path = root / "view_a" / "deterministic_models" / "sealed_test_metrics.tsv"
        metrics = pd.read_csv(require_file(metrics_path, "PSPF sealed metrics"), sep="\t")
        record = metrics.loc[metrics["model_name"].astype(str).eq("joint") & metrics["split"].astype(str).eq("test")]
        if len(record) != 1:
            raise HardContractError(f"PSPF seed {seed} has no unique Joint test metric")
        for name in ("AUPRC", "AUROC"):
            if not np.isclose(float(record.iloc[0][name]), float(measured[name]), rtol=1e-10, atol=1e-12):
                raise HardContractError(f"PSPF seed {seed} saved {name} differs from its sealed predictions")
        if artifact.get("n_rows") != 8246 or artifact.get("n_positive") != 13:
            raise HardContractError(f"PSPF seed {seed} prediction artifact dimensions differ")
        for label, path in (("run", run_path), ("view_a", view_path), ("assets", assets_path),
                            ("predictions", prediction_path), ("metrics", metrics_path)):
            receipts[f"seed_{seed}/" + label] = _receipt(path)
        rows.append({"seed": seed, "model": "joint",
                     "AUPRC": float(measured["AUPRC"]), "AUROC": float(measured["AUROC"]),
                     "test_evaluation_sha256": source["hashes"]["test_evaluation_sha256"],
                     "config_sha256": config_sha, "source_version": "1.6.29"})
        run_audits[str(seed)] = {
            "run_status": "COMPLETE", "view_a_sha256": sha256_file(view_path),
            "prediction_sha256": sha256_file(prediction_path),
            "metrics_sha256": sha256_file(metrics_path), "config_sha256": config_sha}
    scores = pd.DataFrame(rows)
    summary = {
        "model": "joint", "seeds": list(FORMAL_SEEDS), "n_runs": len(FORMAL_SEEDS),
        "primary_seed_excluded": 4217 not in FORMAL_SEEDS,
        "AUPRC_mean": float(scores["AUPRC"].mean()),
        "AUPRC_sd_sample": float(scores["AUPRC"].std(ddof=1)),
        "AUROC_mean": float(scores["AUROC"].mean()),
        "AUROC_sd_sample": float(scores["AUROC"].std(ddof=1)),
        "test_evaluation_sha256": source["hashes"]["test_evaluation_sha256"],
        "candidate_sha256": source["hashes"]["candidate_sha256"],
        "frozen_hyperparameters_sha256": HPO_SHA256,
    }
    return scores, summary, run_audits


def materialize_formal_v4(config: dict[str, Any], output: Path) -> Path:
    """Create a fully hashed runtime contract or fail before any training."""
    paths = formal_paths(config)
    target = output / "runtime" / "formal_v4_snapshot"
    if (target / "manifest.json").is_file():
        existing = _read_json(target / "manifest.json")
        if existing.get("snapshot_format") != SNAPSHOT_FORMAT:
            raise HardContractError("cached runtime snapshot has an incompatible format")
        verify_source_receipts(existing.get("source_receipts"))
        return target
    if target.exists():
        raise HardContractError(f"incomplete pre-existing formal-v4 snapshot: {target}")
    source = _rebuild(paths)
    receipts: dict[str, Any] = {}
    scores, summary, runs = _comparator(source, paths, receipts)
    staged = Path(tempfile.mkdtemp(prefix=".formal-v4-", dir=str(output / "runtime")))
    try:
        arrays = {
            "genes": np.asarray(source["gene_index"].genes, dtype="U"),
            "tf_ids": np.asarray(source["gene_index"].tf_ids, dtype=np.int64),
            "split_train": np.asarray(source["split"].train, dtype=np.int64),
            "split_development": np.asarray(source["split"].development, dtype=np.int64),
            "split_calibration": np.asarray(source["split"].calibration, dtype=np.int64),
            "split_test": np.asarray(source["split"].test, dtype=np.int64),
            "split_quarantined": np.asarray(source["split"].quarantined, dtype=np.int64),
            "candidate_edges": np.asarray(source["candidates"], dtype=np.int64),
            "pool_train_unlabeled": np.asarray(source["universe"].pools["train"].unlabeled_edges, dtype=np.int64),
            "pool_development_unlabeled": np.asarray(source["universe"].pools["development"].unlabeled_edges, dtype=np.int64),
            "pool_test_unlabeled": np.asarray(source["universe"].pools["test"].unlabeled_edges, dtype=np.int64),
            "development_evaluation_edges": np.asarray(source["dev_edges"], dtype=np.int64),
            "development_evaluation_labels": np.asarray(source["dev_labels"], dtype=np.int8),
            "test_evaluation_edges": np.asarray(source["test_edges"], dtype=np.int64),
            "test_evaluation_labels": np.asarray(source["test_labels"], dtype=np.int8),
            "supervision_positive_pairs": np.asarray(sorted(source["supervision"].positive_pairs), dtype=np.int64),
        }
        np.savez_compressed(staged / "contract_arrays.npz", **arrays)
        tables = {
            "node_table.tsv": source["nodes"],
            "tf_universe.tsv": source["tables"]["tf_universe"],
            "supervision_records.tsv": source["supervision"].records,
            "development_prior_records.tsv": source["dev_prior"].records,
            "final_prior_records.tsv": source["final_prior"].records,
            "pspf_joint_20seed_metrics.tsv": scores,
        }
        table_hashes = {key: _write_table(frame, staged / key) for key, frame in tables.items()}
        semantic = {
            "array_sha256": _array_digest(arrays),
            "table_sha256": table_hashes,
            "hashes": source["hashes"],
            "counts": {"nodes": 960, "tfs": 86, "candidates": 82474,
                       "development_evaluation_edges": len(source["dev_edges"]),
                       "development_positives": int(source["dev_labels"].sum()),
                       "test_evaluation_edges": 8246, "test_positives": 13},
            "stage_audits": {
                "split": source["split"].audit,
                "development_evaluation": {"n_examples": len(source["dev_edges"]),
                                            "n_positive": int(source["dev_labels"].sum()),
                                            "n_unlabeled": int(len(source["dev_edges"]) - source["dev_labels"].sum())},
                "test_evaluation": {"n_examples": 8246, "n_positive": 13, "n_unlabeled": 8233},
                "development_mask": source["dev_audit"], "final_mask": source["final_audit"],
            },
        }
        frozen_assets = {key: source["hashes"][key] for key in
                         ("candidate_sha256", "gene_index_sha256", "tf_census_sha256", "split_sha256")}
        identity = {"summary": summary, "runs": runs, "source_receipts": receipts}
        manifest = {
            "snapshot_format": SNAPSHOT_FORMAT, "pspf_source_version": "1.6.29",
            "semantic": semantic, "frozen_asset_hashes": frozen_assets,
            "formal_v4": {"source_root": str(paths["root"]), "source_code_root": str(paths["code"]),
                          "wu_results_root": str(paths["results"]), **identity},
            "source_receipts": receipts,
            "canonical_snapshot_sha256": _canonical_hash({"semantic": semantic, "formal_v4": identity}),
            "files": {name: sha256_file(staged / name)
                      for name in ("contract_arrays.npz", *tables)},
        }
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True,
                       default=lambda value: value.item() if isinstance(value, np.generic) else str(value)) + "\n",
            encoding="utf-8")
        os.rename(staged, target)
    finally:
        if staged.exists():
            shutil.rmtree(staged)
    return target
