"""Historical metric differences with strict evaluation-population checks."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from .config import path_from_config
from .contracts import HardContractError, edge_hash, require_dir, sha256_file
from .reporting import SEALED_SCORE_COLUMNS, SEED_METRIC_COLUMNS


def audit_historical_difference(config: dict[str, Any], output_root: str | Path, config_path: str | Path) -> dict[str, Any]:
    """Record new-minus-old metrics; score/epoch changes do not block delivery."""
    if not config.get("historical_reference_results_dir"):
        return {"status": "NOT_CONFIGURED", "reason": "no historical reference requested"}
    reference = require_dir(path_from_config(config, "historical_reference_results_dir", config_path), "archived baseline results")
    current = Path(output_root)
    files = {"metrics": Path("audit/baseline_seed_metrics.tsv"), "scores": Path("audit/sealed_test_scores.tsv.gz")}
    old_metrics = pd.read_csv(reference / files["metrics"], sep="\t", keep_default_na=False)
    new_metrics = pd.read_csv(current / files["metrics"], sep="\t", keep_default_na=False)
    old_scores = pd.read_csv(reference / files["scores"], sep="\t")
    new_scores = pd.read_csv(current / files["scores"], sep="\t")
    for frame in (old_metrics, new_metrics):
        if tuple(frame.columns) != SEED_METRIC_COLUMNS or frame.duplicated(["method", "seed"]).any():
            raise HardContractError("historical comparison has unexpected or duplicate method/seed metrics")
    for frame in (old_scores, new_scores):
        if tuple(frame.columns) != SEALED_SCORE_COLUMNS:
            raise HardContractError("historical comparison has unexpected score schema")
    old_keys = set(zip(old_metrics["method"], old_metrics["seed"]))
    new_keys = set(zip(new_metrics["method"], new_metrics["seed"]))
    if old_keys != new_keys:
        raise HardContractError("historical comparison method/seed set differs")
    rows = []
    for new in new_metrics.to_dict("records"):
        method, seed = str(new["method"]), int(new["seed"])
        old = old_metrics.loc[old_metrics["method"].eq(method) & old_metrics["seed"].eq(seed)].iloc[0]
        old_block = old_scores.loc[old_scores["method"].eq(method) & old_scores["seed"].eq(seed)]
        new_block = new_scores.loc[new_scores["method"].eq(method) & new_scores["seed"].eq(seed)]
        identity = ["edge_id", "source_id", "target_id", "TF", "target", "label"]
        if len(old_block) == 0 or not np.array_equal(old_block[identity].to_numpy(), new_block[identity].to_numpy()):
            raise HardContractError(f"historical evaluation edge order/labels differ for {method}/seed_{seed}")
        for metric, block in ((old, old_block), (new, new_block)):
            actual_hash = edge_hash(block[["source_id", "target_id"]].to_numpy(), block["label"])
            if actual_hash != str(metric["test_evaluation_sha256"]):
                raise HardContractError(f"historical evaluation hash differs for {method}/seed_{seed}")
        row = {"method": method, "seed": seed, "evaluation_identity_matches": True,
               "selected_epoch_old": str(old["selected_epoch"]), "selected_epoch_new": str(new["selected_epoch"])}
        for field in ("test_AUPRC", "test_AUROC"):
            old_value, new_value = float(old[field]), float(new[field])
            if not np.isfinite([old_value, new_value]).all():
                raise HardContractError(f"historical metric is non-finite for {method}/seed_{seed}")
            row.update({f"{field}_old": old_value, f"{field}_new": new_value,
                        f"{field}_delta_new_minus_old": new_value - old_value})
        rows.append(row)
    return {"status": "PASS", "reference_results": str(reference), "metric_equality_required": False,
            "reference_sha256": {name: sha256_file(reference / path) for name, path in files.items()},
            "per_seed_differences": rows}
