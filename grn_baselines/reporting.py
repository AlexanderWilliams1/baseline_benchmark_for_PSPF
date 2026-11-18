"""Formal score consolidation and AUPRC/AUROC reporting for the benchmark."""

from __future__ import annotations

import gzip
import platform
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .contracts import HardContractError, atomic_json, atomic_table
from .evaluation.common_evaluator import evaluate_edges
from .pspf_bridge import WuPSPFContract, resolve_pspf_joint_repeated_result


METHOD_LABELS = {
    "grnboost2": "GRNBoost2",
    "genelink": "GENELink",
    "pmf_grn": "PMF-GRN",
}

BASELINE_METHOD_ORDER = ("GENELink", "GRNBoost2", "PMF-GRN")
PERFORMANCE_COLUMNS = (
    "method",
    "information_regime",
    "AUPRC",
    "AUPRC_SD",
    "AUROC",
    "AUROC_SD",
    "n_runs",
    "aggregation",
)
SEED_METRIC_COLUMNS = (
    "method",
    "seed",
    "test_AUPRC",
    "test_AUROC",
    "selected_epoch",
    "best_development_AUPRC",
    "test_evaluation_sha256",
)
SEALED_SCORE_COLUMNS = (
    "method",
    "seed",
    "edge_id",
    "source_id",
    "target_id",
    "TF",
    "target",
    "label",
    "score",
)

INFORMATION_REGIMES = {
    "PSPF P+C": "raw P+C scorer on the complete sealed-test universe",
    "GENELink": (
        "expression + stage-specific TRRUST training-positive adjacency and supervision "
        "+ visible CollecTRI exclusions in negative sampling"
    ),
    "GRNBoost2": "expression-driven",
    "PMF-GRN": "raw expression + visible regulatory prior knowledge",
}


def method_label(method: str) -> str:
    try:
        return METHOD_LABELS[str(method)]
    except KeyError as exc:
        raise HardContractError(f"unknown baseline method: {method}") from exc


def evaluation_frame(contract: WuPSPFContract, split_name: str) -> pd.DataFrame:
    if split_name == "development":
        edges, labels = contract.development_eval_edges, contract.development_eval_labels
    elif split_name == "test":
        edges, labels = contract.test_eval_edges, contract.test_eval_labels
    else:
        raise HardContractError(f"unknown evaluation split: {split_name}")
    frame = contract.names_for_edges(edges)
    frame.insert(0, "edge_id", np.arange(len(frame), dtype=np.int64))
    frame["label"] = np.asarray(labels, dtype=np.int64)
    frame["split"] = split_name
    return frame


def _finite_metric_pair(metrics: dict[str, Any], context: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for name in ("AUPRC", "AUROC"):
        try:
            value = float(metrics[name])
        except (KeyError, TypeError, ValueError) as exc:
            raise HardContractError(f"{context} does not contain a finite {name}") from exc
        if not np.isfinite(value):
            raise HardContractError(f"{context} does not contain a finite {name}")
        values[name] = value
    return values


def _sealed_score_frame(
    method: str,
    seed: int,
    contract: WuPSPFContract,
    scores: Iterable[float],
) -> pd.DataFrame:
    label = method_label(method)
    values = np.asarray(list(scores), dtype=float)
    if len(values) != len(contract.test_eval_edges):
        raise HardContractError(
            f"{label} seed {seed} returned {len(values)} sealed-test scores; "
            f"expected {len(contract.test_eval_edges)}"
        )
    if not np.isfinite(values).all():
        raise HardContractError(f"{label} seed {seed} returned non-finite sealed-test scores")
    frame = contract.names_for_edges(contract.test_eval_edges)
    frame.insert(0, "edge_id", np.arange(len(frame), dtype=np.int64))
    frame["label"] = np.asarray(contract.test_eval_labels, dtype=np.int64)
    frame["score"] = values
    frame.insert(0, "seed", int(seed))
    frame.insert(0, "method", label)
    frame = frame[list(SEALED_SCORE_COLUMNS)]
    if frame["method"].astype(str).tolist() != [label] * len(frame):
        raise HardContractError("sealed score method identity is not constant")
    if not np.array_equal(frame["seed"].to_numpy(dtype=np.int64), np.full(len(frame), int(seed))):
        raise HardContractError("sealed score seed identity is not constant")
    return frame


def append_sealed_test_scores(
    method: str,
    seed: int,
    contract: WuPSPFContract,
    scores: Iterable[float],
    output_root: str | Path,
) -> dict[str, Any]:
    """Append one complete method-seed score block to the consolidated audit file."""
    frame = _sealed_score_frame(method, seed, contract, scores)
    destination = Path(output_root) / "audit" / "sealed_test_scores.tsv.gz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        existing = pd.read_csv(destination, sep="\t", compression="gzip")
        if tuple(existing.columns) != SEALED_SCORE_COLUMNS:
            raise HardContractError(f"sealed score audit has an unexpected schema: {destination}")
        duplicate = existing.loc[
            existing["method"].astype(str).eq(method_label(method))
            & pd.to_numeric(existing["seed"], errors="coerce").eq(int(seed))
        ]
        if not duplicate.empty:
            raise HardContractError(f"sealed score audit already contains {method_label(method)} seed {seed}")
    header = not destination.is_file()
    with gzip.open(destination, "at", encoding="utf-8", newline="") as handle:
        frame.to_csv(handle, sep="\t", index=False, header=header, lineterminator="\n")
    return {
        "path": str(destination),
        "method": method_label(method),
        "seed": int(seed),
        "n_examples": int(len(frame)),
    }


def write_method_seed_result(
    method: str,
    seed: int,
    contract: WuPSPFContract,
    test_scores: Iterable[float],
    adapter_manifest: dict[str, Any],
    output_root: str | Path,
) -> dict[str, Any]:
    """Evaluate and consolidate one complete baseline method-seed run."""
    label = method_label(method)
    values = np.asarray(list(test_scores), dtype=float)
    metrics = evaluate_edges(
        contract.test_eval_labels,
        values,
        model_name=label,
        split_name="test",
        precision_k=int(contract.formal_config["inference"]["precision_k"]),
    )
    pair = _finite_metric_pair(metrics, f"{label} seed {seed} sealed-test metrics")
    score_audit = append_sealed_test_scores(method, seed, contract, values, output_root)
    return {
        "method": label,
        "seed": int(seed),
        "test": {
            **pair,
            "n_examples": int(len(contract.test_eval_edges)),
            "n_positive": int(contract.test_eval_labels.sum()),
            "evaluation_sha256": contract.hashes["test_evaluation_sha256"],
        },
        "adapter": adapter_manifest,
        "score_audit": score_audit,
    }


def _seed_metric_row(result: dict[str, Any]) -> dict[str, Any]:
    adapter = result.get("adapter", {})
    selection = adapter.get("development_selection", {})
    method = str(result["method"])
    selected_epoch: Any = "NA"
    best_development: Any = "NA"
    if method in {"GENELink", "PMF-GRN"}:
        if "selected_epoch" not in selection or "best_development_AUPRC" not in selection:
            raise HardContractError(f"{method} seed {result['seed']} lacks development selection metadata")
        selected_epoch = int(selection["selected_epoch"])
        best_development = (selection["best_development_AUPRC"] if method == "PMF-GRN"
                            else float(selection["best_development_AUPRC"]))
        if selected_epoch <= 0 or (method == "GENELink" and not np.isfinite(best_development)):
            raise HardContractError(f"{method} seed {result['seed']} has invalid development selection metadata")
    test = result["test"]
    row = {
        "method": method,
        "seed": int(result["seed"]),
        "test_AUPRC": float(test["AUPRC"]),
        "test_AUROC": float(test["AUROC"]),
        "selected_epoch": selected_epoch,
        "best_development_AUPRC": best_development,
        "test_evaluation_sha256": str(test["evaluation_sha256"]),
    }
    _finite_metric_pair({"AUPRC": row["test_AUPRC"], "AUROC": row["test_AUROC"]}, f"{method} seed {result['seed']}")
    return row


def read_seed_metrics(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.is_file():
        raise HardContractError(f"seed metric audit is absent: {source}")
    frame = pd.read_csv(source, sep="\t", keep_default_na=False)
    if tuple(frame.columns) != SEED_METRIC_COLUMNS:
        raise HardContractError(f"seed metric audit has an unexpected schema: {source}")
    return frame


def write_seed_metrics(results: Iterable[dict[str, Any]], output_root: str | Path) -> Path:
    """Write the consolidated method-seed audit, retaining only current run fields."""
    rows = [_seed_metric_row(result) for result in results]
    if not rows:
        raise HardContractError("no method-seed results are available")
    destination = Path(output_root) / "audit" / "baseline_seed_metrics.tsv"
    if destination.is_file():
        previous = read_seed_metrics(destination)
        current = pd.DataFrame(rows, columns=list(SEED_METRIC_COLUMNS))
        combined = pd.concat([previous, current], ignore_index=True)
    else:
        combined = pd.DataFrame(rows, columns=list(SEED_METRIC_COLUMNS))
    combined["seed"] = pd.to_numeric(combined["seed"], errors="raise").astype(int)
    if combined.duplicated(["method", "seed"]).any():
        raise HardContractError("seed metric audit contains duplicate method-seed rows")
    combined = combined.sort_values(["method", "seed"], kind="mergesort").reset_index(drop=True)
    atomic_table(combined[list(SEED_METRIC_COLUMNS)], destination)
    return destination


def _require_seed_set(seed_metrics: pd.DataFrame, method: str, expected_seeds: tuple[int, ...]) -> pd.DataFrame:
    rows = seed_metrics.loc[seed_metrics["method"].astype(str).eq(method)].copy()
    observed = tuple(sorted(pd.to_numeric(rows["seed"], errors="raise").astype(int).tolist()))
    if observed != tuple(sorted(expected_seeds)):
        raise HardContractError(f"{method} requires exactly seeds {expected_seeds}; observed {observed}")
    return rows.sort_values("seed", kind="mergesort")


def aggregate_baseline_performance(
    seed_metrics: pd.DataFrame,
    expected_seeds: Iterable[int],
) -> list[dict[str, Any]]:
    """Aggregate the frozen matched seed roster with arithmetic mean and sample SD."""
    seeds = tuple(int(value) for value in expected_seeds)
    rows: list[dict[str, Any]] = []
    for method in BASELINE_METHOD_ORDER:
        subset = _require_seed_set(seed_metrics, method, seeds)
        auprc = pd.to_numeric(subset["test_AUPRC"], errors="raise").to_numpy(dtype=float)
        auroc = pd.to_numeric(subset["test_AUROC"], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(auprc).all() or not np.isfinite(auroc).all():
            raise HardContractError(f"{method} contains non-finite seed metrics")
        rows.append(
            {
                "method": method,
                "information_regime": INFORMATION_REGIMES[method],
                "AUPRC": float(np.mean(auprc)),
                "AUPRC_SD": float(np.std(auprc, ddof=1)),
                "AUROC": float(np.mean(auroc)),
                "AUROC_SD": float(np.std(auroc, ddof=1)),
                "n_runs": len(seeds),
                "aggregation": f"mean_sd_across_{len(seeds)}_seeds",
            }
        )
    return rows


def write_baseline_performance(
    seed_metrics: pd.DataFrame,
    contract: WuPSPFContract,
    output_root: str | Path,
) -> Path:
    """Write the single manuscript-facing four-row performance table."""
    pspf = resolve_pspf_joint_repeated_result(contract)
    if pspf is None:
        raise HardContractError("the frozen PSPF v1.6.29 P+C comparator is unavailable")
    pspf_pair = _finite_metric_pair(pspf, "PSPF P+C sealed-test metrics")
    rows = [
        {
            "method": "PSPF P+C",
            "information_regime": INFORMATION_REGIMES["PSPF P+C"],
            "AUPRC": pspf_pair["AUPRC"],
            "AUPRC_SD": pspf["AUPRC_SD"],
            "AUROC": pspf_pair["AUROC"],
            "AUROC_SD": pspf["AUROC_SD"],
            "n_runs": pspf["n_runs"],
            "aggregation": pspf["aggregation"],
        },
        *aggregate_baseline_performance(seed_metrics, contract.baseline_config["seeds"]),
    ]
    frame = pd.DataFrame(rows, columns=list(PERFORMANCE_COLUMNS))
    if frame["method"].tolist() != ["PSPF P+C", "GENELink", "GRNBoost2", "PMF-GRN"]:
        raise HardContractError("baseline performance row order is not frozen")
    destination = Path(output_root) / "comparison" / "baseline_performance.tsv"
    atomic_table(frame, destination)
    return destination


def write_environment_manifest(config: dict[str, Any], output_root: str | Path) -> None:
    """Record the runtime environment in the audit area for preflight diagnostics."""
    atomic_json(
        {
            "python": sys.version,
            "platform": platform.platform(),
            "config": config,
        },
        Path(output_root) / "audit" / "environment_snapshot.json",
    )

