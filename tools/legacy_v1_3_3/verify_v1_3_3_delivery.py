#!/usr/bin/env python
"""Independent post-run acceptance audit for baseline benchmark 1.3.3."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from grn_baselines.config import load_config, output_dir  # noqa: E402
from grn_baselines.contracts import edge_hash, sha256_file  # noqa: E402
from grn_baselines.evaluation.common_evaluator import evaluate_edges  # noqa: E402
from grn_baselines.methods.genelink_adapter import _score  # noqa: E402
from grn_baselines.pspf_bridge import (  # noqa: E402
    build_wu_pspf_contract,
    resolve_pspf_joint_repeated_result,
    verify_v1629_evaluation_revision,
)
from grn_baselines.reporting import (  # noqa: E402
    BASELINE_METHOD_ORDER,
    PERFORMANCE_COLUMNS,
    SEALED_SCORE_COLUMNS,
    aggregate_baseline_performance,
    read_seed_metrics,
)
from grn_baselines.runner import _code_hash  # noqa: E402


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def _assert_close(left: float, right: float, label: str) -> None:
    if not np.isclose(float(left), float(right), rtol=1e-12, atol=1e-14):
        raise RuntimeError(f"{label} differs: {left} != {right}")


def _verify_eval_mode() -> dict[str, Any]:
    class Tracker(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.eval_calls = 0

        def eval(self):  # type: ignore[override]
            self.eval_calls += 1
            return super().eval()

        def forward(self, feature, adjacency, edges):  # noqa: D401
            return torch.zeros((len(edges), 2), dtype=torch.float32)

    model = Tracker()
    feature = torch.zeros((4, 2), dtype=torch.float32)
    adjacency = torch.sparse_coo_tensor(
        torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        torch.ones(2),
        size=(4, 4),
    ).coalesce()
    edges = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)
    values = _score(model, feature, adjacency, edges, batch_size=1)
    if model.eval_calls < 1 or model.training or len(values) != len(edges):
        raise RuntimeError("GENELink _score did not force evaluation mode")
    return {"status": "PASS", "eval_calls": model.eval_calls, "training_after_score": bool(model.training)}


def verify(config_path: Path, results_path: Path, report_path: Path) -> dict[str, Any]:
    config, resolved_config = load_config(config_path)
    contract = build_wu_pspf_contract(config, resolved_config)
    pspf = resolve_pspf_joint_repeated_result(contract)
    revision = verify_v1629_evaluation_revision(contract)
    root = results_path.resolve()
    manifest = _json(root / "audit/run_manifest.json")
    fairness = _json(root / "audit/baseline_fairness_audit.json")
    if manifest.get("execution_status") != "COMPLETE" or manifest.get("delivery_version") != "1.3.3":
        raise RuntimeError("run manifest is not a complete 1.3.3 delivery")
    if fairness.get("status") != "PASS" or fairness.get("formal_output_allowlist", {}).get("status") != "PASS":
        raise RuntimeError("formal fairness or output allowlist is not PASS")

    seed_metrics = read_seed_metrics(root / "audit/baseline_seed_metrics.tsv")
    scores = pd.read_csv(root / "audit/sealed_test_scores.tsv.gz", sep="\t", compression="gzip")
    if tuple(scores.columns) != SEALED_SCORE_COLUMNS:
        raise RuntimeError("sealed score schema differs")
    expected_pairs = {(method, seed) for method in BASELINE_METHOD_ORDER for seed in (17, 42, 101)}
    observed_pairs = {(str(row.method), int(row.seed)) for row in seed_metrics.itertuples(index=False)}
    if observed_pairs != expected_pairs or len(seed_metrics) != 9:
        raise RuntimeError(f"method-seed metrics differ: {observed_pairs}")
    if len(scores) != 9 * len(contract.test_eval_edges):
        raise RuntimeError("sealed score row count differs from 9 x contract test edges")

    recomputed_rows: list[dict[str, Any]] = []
    epoch_checks: dict[str, bool] = {}
    for method, seed in sorted(expected_pairs):
        block = scores.loc[(scores["method"].astype(str) == method) & (pd.to_numeric(scores["seed"], errors="raise") == seed)].copy()
        if len(block) != len(contract.test_eval_edges):
            raise RuntimeError(f"{method}/seed_{seed} score count differs")
        observed_edges = block[["source_id", "target_id"]].to_numpy(dtype=np.int64)
        if not np.array_equal(observed_edges, contract.test_eval_edges):
            raise RuntimeError(f"{method}/seed_{seed} edge order differs")
        if not np.array_equal(block["label"].to_numpy(dtype=np.int64), contract.test_eval_labels):
            raise RuntimeError(f"{method}/seed_{seed} labels differ")
        names = contract.names_for_edges(contract.test_eval_edges)
        if block["TF"].astype(str).tolist() != names["TF"].astype(str).tolist() or block["target"].astype(str).tolist() != names["target"].astype(str).tolist():
            raise RuntimeError(f"{method}/seed_{seed} names differ")
        score_values = pd.to_numeric(block["score"], errors="raise").to_numpy(float)
        metrics = evaluate_edges(contract.test_eval_labels, score_values, model_name=method, split_name="test", precision_k=100)
        saved = seed_metrics.loc[(seed_metrics["method"] == method) & (pd.to_numeric(seed_metrics["seed"], errors="raise") == seed)].iloc[0]
        _assert_close(metrics["AUPRC"], saved["test_AUPRC"], f"{method}/seed_{seed} AUPRC")
        _assert_close(metrics["AUROC"], saved["test_AUROC"], f"{method}/seed_{seed} AUROC")
        if str(saved["test_evaluation_sha256"]).casefold() != contract.hashes["test_evaluation_sha256"].casefold():
            raise RuntimeError(f"{method}/seed_{seed} evaluation hash differs")
        recomputed_rows.append({"method": method, "seed": seed, "AUPRC": metrics["AUPRC"], "AUROC": metrics["AUROC"]})
        record = manifest["method_seed_runs"][f"{method}/seed_{seed}"]
        adapter = record.get("adapter", {})
        selection = adapter.get("development_selection", {})
        refit = adapter.get("final_refit", {})
        if method in {"GENELink", "PMF-GRN"}:
            epoch_checks[f"{method}/seed_{seed}"] = int(selection["selected_epoch"]) == int(refit["final_fit_epochs"]) == int(refit["selected_epoch"])
            if not epoch_checks[f"{method}/seed_{seed}"]:
                raise RuntimeError(f"{method}/seed_{seed} final epoch differs from selected epoch")

    recomputed = pd.DataFrame(recomputed_rows)
    expected_aggregates = aggregate_baseline_performance(seed_metrics, (17, 42, 101))
    table = pd.read_csv(root / "comparison/baseline_performance.tsv", sep="\t")
    if tuple(table.columns) != PERFORMANCE_COLUMNS:
        raise RuntimeError("comparison table schema differs")
    for expected in expected_aggregates:
        row = table.loc[table["method"].eq(expected["method"])].iloc[0]
        for field in ("AUPRC", "AUPRC_SD", "AUROC", "AUROC_SD"):
            _assert_close(row[field], expected[field], f"{expected['method']} aggregate {field}")
        if int(row["n_runs"]) != 3:
            raise RuntimeError(f"{expected['method']} aggregate n_runs differs")
    pspf_row = table.loc[table["method"].eq("PSPF P+C")].iloc[0]
    for field in ("AUPRC", "AUPRC_SD", "AUROC", "AUROC_SD"):
        key = {"AUPRC": "AUPRC", "AUPRC_SD": "AUPRC_SD", "AUROC": "AUROC", "AUROC_SD": "AUROC_SD"}[field]
        _assert_close(pspf_row[field], pspf[key], f"PSPF {field}")
    if int(pspf_row["n_runs"]) != 3 or pspf["seeds"] != [17, 42, 101]:
        raise RuntimeError("PSPF row does not identify the audited three-seed source")

    difference = pd.read_csv(root / "audit/baseline_metric_differences.tsv", sep="\t", keep_default_na=False)
    if len(difference) != 9:
        raise RuntimeError("historical difference table does not contain all nine runs")
    current_code_hash = _code_hash(PROJECT_ROOT)
    if manifest.get("code_hash") != current_code_hash:
        raise RuntimeError("run manifest code hash differs from the final source tree")
    checks = {
        "execution_complete": True,
        "method_seed_pairs": sorted(f"{method}/seed_{seed}" for method, seed in expected_pairs),
        "sealed_score_rows": int(len(scores)),
        "test_evaluation_sha256": contract.hashes["test_evaluation_sha256"],
        "candidate_sha256": contract.hashes["candidate_sha256"],
        "split_sha256": contract.hashes["split_sha256"],
        "input_expression_sha256": manifest["inputs"]["cogaps"]["sha256"],
        "genelink_eval_mode": _verify_eval_mode(),
        "final_refit_epoch_checks": epoch_checks,
        "pspf": {
            "source_version": pspf["source_version"], "seeds": pspf["seeds"],
            "n_runs": pspf["n_runs"], "metrics_path": pspf["path"],
            "evaluation_hash": pspf["test_evaluation_sha256"],
        },
        "evaluation_revision": revision,
        "historical_difference_rows": int(len(difference)),
        "historical_reference_hashes": manifest["historical_comparison"].get("reference_sha256", {}),
        "formal_output_allowlist": fairness["formal_output_allowlist"],
    }
    report = {
        "report_version": "1.3.3-independent-validation-v1",
        "status": "PASS",
        "project_root": str(PROJECT_ROOT),
        "config_path": str(resolved_config),
        "results_root": str(root),
        "delivery_version": manifest["delivery_version"],
        "checks": checks,
        "source_immutability_scope": {
            "external_inputs_and_pspf": "read-only paths; verified by recorded hashes",
            "historical_reference": "read-only; reference hashes recorded above",
            "old_project": "not modified by this run",
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = verify(args.config.resolve(), args.results.resolve(), args.output.resolve())
    except Exception as exc:
        print(f"INDEPENDENT_VALIDATION_FAIL: {exc}")
        return 2
    print(f"INDEPENDENT_VALIDATION_PASS {report['results_root']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
