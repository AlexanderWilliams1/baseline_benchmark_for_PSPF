"""Local frozen-definition evaluator for complete-universe benchmark scores."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def metric_row(
    labels: np.ndarray,
    scores: np.ndarray,
    model_name: str,
    split_name: str,
    precision_k: int,
    sample_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Match the frozen PSPF v1.6.23 metric definition and stable tie ordering."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    weights = np.ones(len(labels), dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    if labels.shape != scores.shape or labels.shape != weights.shape:
        raise ValueError("Metric labels, scores, and weights must have identical shapes")
    if not np.isfinite(scores).all() or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Metric scores must be finite; metric weights must be finite and positive")
    if len(np.unique(labels)) != 2:
        raise ValueError("Evaluation labels require both held-out positives and sampled unlabeled")
    order = np.argsort(-scores, kind="mergesort")
    k = min(int(precision_k), len(labels))
    top = order[:k]
    top_weight = weights[top]
    positive_mass = max(float(weights[labels == 1].sum()), np.finfo(float).eps)
    return {
        "model_name": model_name,
        "split": split_name,
        "evaluation_semantics": (
            "held-out positive vs complete unique frozen unlabeled universe"
            if sample_weights is None
            else "held-out positive vs sampled unlabeled under frozen global evaluation weights"
        ),
        "n_examples": int(len(labels)),
        "n_positive": int(labels.sum()),
        "effective_weight": float(weights.sum()),
        "AUPRC": float(average_precision_score(labels, scores, sample_weight=weights)),
        "AUROC": float(roc_auc_score(labels, scores, sample_weight=weights)),
        "precision_at_k": float(np.sum(top_weight * labels[top]) / np.sum(top_weight)),
        "recall_at_k": float(np.sum(top_weight * labels[top]) / positive_mass),
        "k": int(k),
    }
