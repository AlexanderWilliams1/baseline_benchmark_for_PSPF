"""Upstream Inferelator CombinedMetric single-replicate AUPR semantics.

PMF-GRN's vendored evaluation_metrics/evaluation_V.py calls Inferelator
CombinedMetric, whose RankSummingMetric ranks flattened weights (average ties),
normalizes confidence, and whose RankSummaryPR integrates with trapezoids.
This zero-dependency compatibility implementation accepts only the fixed
prior-validation target rows, and is NOT the PSPF sealed-test metric.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .contracts import HardContractError


def native_prior_aupr(labels: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(labels).reshape(-1)
    values = np.asarray(scores, dtype=float).reshape(-1)
    if y.shape != values.shape or len(y) == 0 or not np.isfinite(values).all():
        raise HardContractError("PMF prior gold standard and scores must be finite and aligned")
    if not np.isin(y, [0, 1]).all() or not y.any() or np.all(y == 1):
        raise HardContractError("PMF prior validation must contain positives and negatives")

    # Upstream model_performance.py::compute_combined_confidences, one replicate.
    ranks = pd.Series(values).rank(method="average").to_numpy(dtype=float)
    confidence = (ranks - ranks.min()) / (len(ranks) - ranks.min())
    if not np.isfinite(confidence).all():
        raise HardContractError("PMF prior confidence ranking is degenerate")

    # Upstream RankSummingMetric orders confidence descending; equal ranks
    # share the same confidence. Preserve deterministic input order for ties.
    order = np.argsort(-confidence, kind="stable")
    label = y[order]
    conf = confidence[order]
    precision = np.cumsum(label, dtype=float) / np.arange(1, len(y) + 1)
    recall = np.cumsum(label, dtype=float) / float(np.sum(label))

    # RankSummaryPR averages precision across zero-confidence entries.
    zero = conf == 0
    if np.any(zero):
        precision[zero] = precision[zero].mean()

    # Upstream RankSummaryPR::modify_pr plus calculate_aupr (trapezoidal).
    precision = np.r_[precision[0], precision]
    recall = np.r_[0.0, recall]
    return float(np.sum(np.diff(recall) * (precision[:-1] + precision[1:]) / 2))
