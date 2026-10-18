"""Read-only audit of the existing PSPF repeated Joint prediction artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .contracts import HardContractError, edge_hash, require_file, sha256_file
from .evaluation.common_evaluator import evaluate_edges


REPEATED_SEEDS = (17, 42, 101)
SOURCE_VERSION = "1.6.29"
METRIC_COLUMNS = {
    "seed", "model", "AUPRC", "AUROC", "heldout_positive_count",
    "test_unlabeled_count", "test_hash", "candidate_hash",
    "frozen_hyperparameters_sha256", "effective_final_epoch_count",
    "completion_status", "repeated_benchmark_seed",
}


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(require_file(path, "PSPF repeated-run manifest").read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HardContractError(f"invalid PSPF repeated-run manifest: {path}") from exc
    if not isinstance(value, dict):
        raise HardContractError(f"PSPF repeated-run manifest must be an object: {path}")
    return value


def audit_repeated_joint(
    metrics_path: Path,
    edges: np.ndarray,
    labels: np.ndarray,
    hashes: Mapping[str, str],
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, str]]:
    """Validate all three runs against the same ordered evaluation contract.

    The runs directory is defined by PSPF's own repeated-seed component:
    ``repeated_seed_metrics.tsv`` and ``runs/seed_<seed>`` share a parent.
    This function never imports PSPF and never trains or writes any artifact.
    """
    metrics_path = require_file(metrics_path, "PSPF repeated_seed_metrics.tsv")
    frame = pd.read_csv(metrics_path, sep="\t")
    missing = METRIC_COLUMNS.difference(frame.columns)
    if missing:
        raise HardContractError(f"PSPF repeated metrics missing columns: {sorted(missing)}")
    numeric_seeds = pd.to_numeric(frame["seed"], errors="coerce")
    if numeric_seeds.isna().any() or not numeric_seeds.isin(REPEATED_SEEDS).all():
        raise HardContractError("PSPF repeated metrics may contain only seeds 17, 42, 101; primary seed 4217 is excluded")
    if frame.assign(seed=numeric_seeds).duplicated(["model", "seed"]).any():
        raise HardContractError("duplicate PSPF model/seed result")
    joint = frame.loc[frame["model"].eq("joint")].copy()
    joint["seed"] = pd.to_numeric(joint["seed"], errors="raise").astype(int)
    if len(joint) != 3 or set(joint["seed"]) != set(REPEATED_SEEDS):
        raise HardContractError("PSPF Joint requires exactly one row for each seed 17, 42, 101")
    joint = joint.sort_values("seed", kind="mergesort").reset_index(drop=True)
    if len(edges) != 8246 or int(np.asarray(labels).sum()) != 13:
        raise HardContractError("PSPF repeated comparator requires 8,246 test edges and 13 held-out positives")
    evaluation_hash = edge_hash(edges, labels)
    if evaluation_hash != hashes["test_evaluation_sha256"]:
        raise HardContractError("supplied PSPF evaluation arrays differ from snapshot hash")
    if not joint["completion_status"].eq("COMPLETE").all():
        raise HardContractError("incomplete PSPF Joint repeated run")
    if not joint["repeated_benchmark_seed"].astype(str).str.casefold().eq("true").all():
        raise HardContractError("PSPF Joint rows are not marked as repeated benchmark seeds")
    for field, expected in (
        ("heldout_positive_count", 13), ("test_unlabeled_count", 8233),
    ):
        if not pd.to_numeric(joint[field], errors="coerce").eq(expected).all():
            raise HardContractError(f"PSPF repeated count differs: {field}")
    for field, expected in (
        ("test_hash", evaluation_hash), ("candidate_hash", hashes["candidate_sha256"]),
    ):
        if not joint[field].astype(str).eq(expected).all():
            raise HardContractError(f"PSPF repeated hash differs: {field}")
    hyper_hashes = joint["frozen_hyperparameters_sha256"].astype(str)
    if hyper_hashes.nunique() != 1 or not hyper_hashes.str.fullmatch(r"[0-9a-f]{64}").all():
        raise HardContractError("PSPF repeated runs do not share valid frozen hyperparameters")
    epochs = pd.to_numeric(joint["effective_final_epoch_count"], errors="coerce")
    if epochs.isna().any() or not epochs.gt(0).all() or not epochs.eq(np.floor(epochs)).all():
        raise HardContractError("PSPF repeated runs do not carry valid per-seed frozen Joint epoch rules")
    for field in ("AUPRC", "AUROC"):
        values = pd.to_numeric(joint[field], errors="coerce").to_numpy(float)
        if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
            raise HardContractError(f"invalid PSPF repeated metric: {field}")
        joint[field] = values

    files = {"repeated_seed_metrics.tsv": sha256_file(metrics_path)}
    audit_rows: list[dict[str, Any]] = []
    for row in joint.to_dict("records"):
        seed = int(row["seed"])
        relative = Path("runs") / f"seed_{seed}"
        run_dir = metrics_path.parent / relative
        run_manifest_path = run_dir / "run_manifest.json"
        run = _json(run_manifest_path)
        expected_run = {
            "status": "COMPLETE", "release_version": SOURCE_VERSION,
            "cohort": "wu_2021", "seed": seed, "pi_run": 0.05,
            "frozen_hyperparameters_sha256": row["frozen_hyperparameters_sha256"],
            **{key: hashes[key] for key in ("candidate_sha256", "split_sha256", "gene_index_sha256", "tf_census_sha256")},
        }
        for field, expected in expected_run.items():
            if run.get(field) != expected:
                raise HardContractError(f"PSPF seed {seed} manifest differs for {field}: {run.get(field)!r} != {expected!r}")
        config_path = run_dir / "run_config.used.json"
        used_config = _json(config_path)
        if sha256_file(config_path) != run.get("config_sha256") or used_config.get("training", {}).get("seed") != seed:
            raise HardContractError(f"PSPF seed {seed} run configuration provenance differs")
        view_path = run_dir / "view_a" / "view_a_manifest.json"
        view = _json(view_path)
        if view.get("epoch_rules", {}).get("joint") != int(row["effective_final_epoch_count"]) or view.get("frozen_hyperparameters_sha256") != row["frozen_hyperparameters_sha256"]:
            raise HardContractError(f"PSPF seed {seed} frozen epoch/hyperparameter rule differs")
        prediction_path = run_dir / "view_a" / "deterministic_models" / "sealed_test_predictions.tsv"
        prediction = pd.read_csv(require_file(prediction_path, "PSPF repeated predictions"), sep="\t")
        required = {"source_id", "target_id", "label", "score_joint"}
        if not required.issubset(prediction.columns):
            raise HardContractError(f"PSPF repeated prediction schema differs for seed {seed}")
        # Compare before integer conversion: fractional IDs or labels must not be truncated.
        if not np.array_equal(prediction[["source_id", "target_id"]].to_numpy(), edges) or not np.array_equal(prediction["label"].to_numpy(), labels):
            raise HardContractError(f"PSPF seed {seed} test edge order or labels differ")
        scores = pd.to_numeric(prediction["score_joint"], errors="coerce").to_numpy(float)
        if not np.isfinite(scores).all():
            raise HardContractError(f"PSPF seed {seed} has non-finite Joint scores")
        recomputed = evaluate_edges(labels, scores, model_name="joint", split_name="test", precision_k=100)
        for field in ("AUPRC", "AUROC"):
            if not np.isclose(float(row[field]), float(recomputed[field]), rtol=1e-12, atol=1e-14):
                raise HardContractError(f"PSPF seed {seed} {field} differs from saved predictions")
        for path in (run_manifest_path, config_path, view_path, prediction_path):
            files[path.relative_to(metrics_path.parent).as_posix()] = sha256_file(path)
        audit_rows.append({
            "seed": seed, "model": "joint", "AUPRC": float(recomputed["AUPRC"]),
            "AUROC": float(recomputed["AUROC"]), "test_evaluation_sha256": evaluation_hash,
            "effective_final_epoch_count": int(row["effective_final_epoch_count"]),
            "status": "PASS", "source_version": SOURCE_VERSION,
        })
    summary = {
        "model": "joint", "seeds": list(REPEATED_SEEDS), "n_runs": 3,
        "primary_seed": 4217, "primary_seed_excluded": True,
        "AUPRC_mean": float(joint["AUPRC"].mean()),
        "AUPRC_sd_sample": float(joint["AUPRC"].std(ddof=1)),
        "AUROC_mean": float(joint["AUROC"].mean()),
        "AUROC_sd_sample": float(joint["AUROC"].std(ddof=1)),
        "test_evaluation_sha256": evaluation_hash,
        "candidate_sha256": hashes["candidate_sha256"],
        "frozen_hyperparameters_sha256": str(hyper_hashes.iloc[0]),
        "effective_final_epoch_counts": {str(int(seed)): int(epoch) for seed, epoch in zip(joint["seed"], epochs)},
    }
    return pd.DataFrame(audit_rows), summary, files
