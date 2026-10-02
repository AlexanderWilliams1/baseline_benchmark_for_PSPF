"""Strict, local-only equivalence gate against the archived v1.2 formal run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .contracts import HardContractError, require_dir
from .reporting import SEALED_SCORE_COLUMNS, SEED_METRIC_COLUMNS


def audit_v12_regression(config: dict[str, Any], output_root: str | Path) -> dict[str, Any]:
    configured = config.get("v12_regression_results_dir")
    if not configured:
        raise HardContractError("v12_regression_results_dir is required for the formal v1.3 equivalence gate")
    reference = require_dir(configured, "archived v1.2 formal results")
    current = Path(output_root)
    reference_metrics = pd.read_csv(reference / "audit" / "baseline_seed_metrics.tsv", sep="\t", keep_default_na=False)
    current_metrics = pd.read_csv(current / "audit" / "baseline_seed_metrics.tsv", sep="\t", keep_default_na=False)
    if tuple(reference_metrics.columns) != SEED_METRIC_COLUMNS or tuple(current_metrics.columns) != SEED_METRIC_COLUMNS:
        raise HardContractError("v1.2 regression comparison received an unexpected seed-metrics schema")
    reference_scores = pd.read_csv(reference / "audit" / "sealed_test_scores.tsv.gz", sep="\t", compression="gzip")
    current_scores = pd.read_csv(current / "audit" / "sealed_test_scores.tsv.gz", sep="\t", compression="gzip")
    if tuple(reference_scores.columns) != SEALED_SCORE_COLUMNS or tuple(current_scores.columns) != SEALED_SCORE_COLUMNS:
        raise HardContractError("v1.2 regression comparison received an unexpected sealed-score schema")
    key_columns = ["method", "seed"]
    reference_metrics = reference_metrics.sort_values(key_columns, kind="mergesort").reset_index(drop=True)
    current_metrics = current_metrics.sort_values(key_columns, kind="mergesort").reset_index(drop=True)
    failures: list[str] = []
    if not reference_metrics[key_columns].equals(current_metrics[key_columns]):
        failures.append("method/seed set differs from archived v1.2")
    metric_checks: dict[str, bool] = {}
    for index, reference_row in reference_metrics.iterrows():
        method, seed = str(reference_row["method"]), int(reference_row["seed"])
        key = f"{method}/seed_{seed}"
        current_row = current_metrics.iloc[index]
        selected_epoch_match = str(reference_row["selected_epoch"]) == str(current_row["selected_epoch"])
        auprc_match = np.isclose(float(reference_row["test_AUPRC"]), float(current_row["test_AUPRC"]), rtol=1e-12, atol=1e-14)
        auroc_match = np.isclose(float(reference_row["test_AUROC"]), float(current_row["test_AUROC"]), rtol=1e-12, atol=1e-14)
        evaluation_match = str(reference_row["test_evaluation_sha256"]).casefold() == str(current_row["test_evaluation_sha256"]).casefold()
        metric_checks[key] = bool(selected_epoch_match and auprc_match and auroc_match and evaluation_match)
        if not metric_checks[key]:
            failures.append(f"metric regression for {key}")
        old = reference_scores.loc[(reference_scores["method"].astype(str) == method) & (reference_scores["seed"].astype(int) == seed)]
        new = current_scores.loc[(current_scores["method"].astype(str) == method) & (current_scores["seed"].astype(int) == seed)]
        if len(old) != len(new) or not np.array_equal(old[["edge_id", "source_id", "target_id", "label"]].to_numpy(), new[["edge_id", "source_id", "target_id", "label"]].to_numpy()):
            failures.append(f"sealed edge order or labels differ for {key}")
    report = {
        "status": "PASS" if not failures else "FAIL",
        "reference_results": str(reference),
        "tolerance": {"rtol": 1e-12, "atol": 1e-14},
        "metric_checks": metric_checks,
        "failures": failures,
    }
    if failures:
        raise HardContractError(f"v1.2 regression equivalence gate failed: {failures}")
    return report
