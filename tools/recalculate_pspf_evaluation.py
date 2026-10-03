#!/usr/bin/env python
"""Recalculate primary PSPF v1.6.28 metrics into a local revision directory.

The frozen prediction, label, source metric, run-config, and release files are
read-only.  Only the requested output directory is written.  The compact
contract snapshot supplies the ordered evaluation edges and labels, while the
source metric's effective weight is recorded and checked before unit-weight
metrics are recalculated with the benchmark's fractional tie policy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from grn_baselines.contracts import edge_hash, sha256_file  # noqa: E402
from grn_baselines.evaluation.exact_metrics import metric_row  # noqa: E402
from grn_baselines.frozen_contract import load_frozen_contract  # noqa: E402


SOURCE_VERSION = "1.6.28"
PREDICTIONS_RELATIVE = Path("cohort_runs/wu_2021/results/view_a/deterministic_models/sealed_test_predictions.tsv")
METRICS_RELATIVE = Path("cohort_runs/wu_2021/results/view_a/deterministic_models/sealed_test_metrics.tsv")
RUN_CONFIG_RELATIVE = Path("cohort_runs/wu_2021/run_config.generated.json")
RELEASE_MANIFEST_RELATIVE = Path("v1_6_28_release_manifest.json")
SCORE_COLUMNS = {
    "prior": "score_prior",
    "context": "score_context",
    "cp_eds": "score_cp_eds",
    "joint": "score_joint",
    "joint_rewired": "score_joint_rewired",
}


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def _source_row(frame: pd.DataFrame, model: str) -> pd.Series:
    rows = frame.loc[
        frame["model_name"].astype(str).str.casefold().eq(model.casefold())
        & frame["split"].astype(str).str.casefold().eq("test")
    ]
    if len(rows) != 1:
        raise RuntimeError(f"expected exactly one source test metric row for {model}")
    return rows.iloc[0]


def recalculate(frozen_root: Path, snapshot: Path, output_root: Path) -> dict[str, Any]:
    frozen_root = frozen_root.resolve()
    snapshot = snapshot.resolve()
    output_root = output_root.resolve()
    if output_root.exists():
        raise RuntimeError(f"refusing to overwrite evaluation revision directory: {output_root}")
    contract = load_frozen_contract(snapshot, expected_version=SOURCE_VERSION)
    predictions_path = frozen_root / PREDICTIONS_RELATIVE
    source_metrics_path = frozen_root / METRICS_RELATIVE
    run_config_path = frozen_root / RUN_CONFIG_RELATIVE
    release_manifest_path = frozen_root / RELEASE_MANIFEST_RELATIVE
    for path in (predictions_path, source_metrics_path, run_config_path, release_manifest_path):
        if not path.is_file():
            raise RuntimeError(f"required frozen input is missing: {path}")

    predictions = pd.read_csv(predictions_path, sep="\t", keep_default_na=False)
    required = {"source_id", "target_id", "tf", "target", "label", *SCORE_COLUMNS.values()}
    if not required.issubset(predictions.columns):
        raise RuntimeError(f"frozen prediction columns are incomplete: {sorted(required.difference(predictions.columns))}")
    observed_edges = predictions[["source_id", "target_id"]].to_numpy(dtype=np.int64)
    observed_labels = predictions["label"].to_numpy(dtype=np.int8)
    if not np.array_equal(observed_edges, contract.test_eval_edges) or not np.array_equal(observed_labels, contract.test_eval_labels):
        raise RuntimeError("frozen prediction edge order or labels differ from the v1.6.28 contract")
    expected_tf = [contract.gene_index.genes[int(value)] for value in contract.test_eval_edges[:, 0]]
    expected_target = [contract.gene_index.genes[int(value)] for value in contract.test_eval_edges[:, 1]]
    if predictions["tf"].astype(str).tolist() != [str(value) for value in expected_tf]:
        raise RuntimeError("frozen prediction TF names differ from the v1.6.28 contract")
    if predictions["target"].astype(str).tolist() != [str(value) for value in expected_target]:
        raise RuntimeError("frozen prediction target names differ from the v1.6.28 contract")
    evaluation_sha256 = edge_hash(observed_edges, observed_labels)
    if evaluation_sha256.casefold() != contract.hashes["test_evaluation_sha256"].casefold():
        raise RuntimeError("frozen prediction evaluation hash differs from the v1.6.28 contract")

    source_metrics = pd.read_csv(source_metrics_path, sep="\t", keep_default_na=False)
    run_config = _json(run_config_path)
    release_manifest = _json(release_manifest_path)
    training = run_config.get("training", {})
    selection = run_config.get("hyperparameter_selection", {})
    actual_seed = int(training.get("seed"))
    declared_seeds = [int(value) for value in selection.get("seeds", [])]
    if declared_seeds != [17, 42, 101]:
        raise RuntimeError(f"unexpected v1.6.28 declared benchmark seeds: {declared_seeds}")
    if release_manifest.get("release_version") != SOURCE_VERSION or release_manifest.get("status") != "COMPLETE":
        raise RuntimeError("v1.6.28 release manifest is not complete")

    rows: list[dict[str, Any]] = []
    for model, score_column in SCORE_COLUMNS.items():
        source = _source_row(source_metrics, model)
        source_weight = float(source.get("effective_weight", len(observed_edges)))
        if not np.isclose(source_weight, float(len(observed_edges)), rtol=0, atol=0):
            raise RuntimeError(f"source effective weight differs from the sealed test length for {model}")
        scores = pd.to_numeric(predictions[score_column], errors="raise").to_numpy(dtype=np.float64)
        revised = metric_row(observed_labels, scores, model, "test", 100)
        rows.append({
            **revised,
            "source_AUPRC": float(source["AUPRC"]),
            "source_AUROC": float(source["AUROC"]),
            "source_precision_at_k": float(source["precision_at_k"]),
            "source_recall_at_k": float(source["recall_at_k"]),
            "source_metrics_sha256": sha256_file(source_metrics_path),
            "source_predictions_sha256": sha256_file(predictions_path),
        })
    revised_frame = pd.DataFrame(rows)
    output_root.mkdir(parents=True, exist_ok=False)
    metrics_name = "revised_sealed_test_metrics.tsv"
    revised_frame.to_csv(output_root / metrics_name, sep="\t", index=False, lineterminator="\n")
    manifest = {
        "format": "pspf_v1_6_28_evaluation_revision_v1",
        "source_version": SOURCE_VERSION,
        "status": "COMPLETE",
        "source": {
            "frozen_root": str(frozen_root),
            "predictions_path": str(predictions_path),
            "predictions_sha256": sha256_file(predictions_path),
            "original_metrics_path": str(source_metrics_path),
            "original_metrics_sha256": sha256_file(source_metrics_path),
            "run_config_path": str(run_config_path),
            "run_config_sha256": sha256_file(run_config_path),
            "release_manifest_path": str(release_manifest_path),
            "release_manifest_sha256": sha256_file(release_manifest_path),
            "snapshot_path": str(snapshot),
            "snapshot_canonical_sha256": contract.manifest["canonical_snapshot_sha256"],
            "evaluation_sha256": evaluation_sha256,
            "n_examples": int(len(observed_edges)),
            "n_positive": int(observed_labels.sum()),
            "effective_weight": float(len(observed_edges)),
            "actual_seed": actual_seed,
            "run_count": 1,
            "declared_benchmark_seeds": declared_seeds,
            "run_role": str(run_config.get("run_role", release_manifest.get("run_role", "primary"))),
        },
        "weights": {
            "policy": "unit_weights_from_frozen_sealed_test_metric_effective_weight",
            "weight_file": None,
            "effective_weight": float(len(observed_edges)),
        },
        "tie_policy": "fractional_inclusion_of_boundary_tie",
        "metrics_file": metrics_name,
        "metric_rows": int(len(revised_frame)),
        "models": list(SCORE_COLUMNS),
        "notes": [
            "AUPRC and AUROC were recalculated from frozen v1.6.28 predictions and labels.",
            "precision@100 and recall@100 fractionally include all scores tied at the cutoff.",
            "The original frozen metrics file was not modified.",
            "The PSPF comparison row is one frozen primary run, not a three-seed mean; the main table uses the separately audited repeated runs.",
        ],
    }
    (output_root / "revision_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-root", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = recalculate(args.frozen_root, args.snapshot, args.output)
    print(f"PSPF_EVALUATION_REVISION_PASS {manifest['source']['evaluation_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
