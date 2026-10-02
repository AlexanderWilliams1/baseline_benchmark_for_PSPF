"""Common edge alignment and metric dispatch for all baseline methods."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

from .exact_metrics import metric_row

from ..contracts import HardContractError, validate_probability_scores


def evaluate_edges(
    labels: Iterable[int],
    scores: Iterable[float],
    *,
    model_name: str,
    split_name: str,
    precision_k: int,
) -> dict[str, Any]:
    label_array = np.asarray(list(labels), dtype=np.int64)
    score_array = validate_probability_scores(scores, len(label_array))
    if not set(np.unique(label_array)).issubset({0, 1}):
        raise HardContractError("evaluation labels must be binary")
    return metric_row(label_array, score_array, model_name, split_name, int(precision_k))


def align_named_scores(
    evaluation_edges: pd.DataFrame,
    links: pd.DataFrame,
    *,
    score_column: str,
    source_column: str = "TF",
    target_column: str = "target",
    allow_missing: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    required = {source_column, target_column, score_column}
    if not required.issubset(links.columns):
        raise HardContractError(f"link table lacks required columns: {sorted(required.difference(links.columns))}")
    if links.duplicated([source_column, target_column]).any():
        raise HardContractError("method link table contains duplicate directed edges")
    values = links[[source_column, target_column, score_column]].copy()
    values[source_column] = values[source_column].astype(str)
    values[target_column] = values[target_column].astype(str)
    values[score_column] = pd.to_numeric(values[score_column], errors="raise")
    if not np.isfinite(values[score_column].to_numpy(float)).all():
        raise HardContractError("method link table contains non-finite scores")
    lookup = {
        (str(source), str(target)): float(score)
        for source, target, score in values.itertuples(index=False, name=None)
    }
    keys = list(zip(evaluation_edges["TF"].astype(str), evaluation_edges["target"].astype(str)))
    missing = [key for key in keys if key not in lookup]
    if missing and not allow_missing:
        raise HardContractError(f"method did not score {len(missing)} formal evaluation edges")
    scores = np.asarray([lookup.get(key, 0.0) for key in keys], dtype=np.float64)
    return scores, {
        "n_evaluation_edges": len(keys),
        "n_scored_edges": len(keys) - len(missing),
        "n_missing_edges": len(missing),
        "missing_fraction": float(len(missing) / len(keys)) if keys else 0.0,
        "missing_edge_examples": [list(key) for key in missing[:10]],
        "missing_score_policy": "zero_fill_then_audit" if missing else "none",
    }
