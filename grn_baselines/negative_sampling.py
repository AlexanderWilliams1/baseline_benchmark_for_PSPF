"""TF-conditioned negative sampling for native GENELink-style supervision.

GENELink's upstream regular train/validation split samples negative targets
separately for each TF, matching its number of positive targets. The upstream
Hard_Negative_Specific variant instead has a much larger negative population;
we preserve the existing matched 1:1 benchmark contract and use the former
source-conditioned construction. All candidates remain frozen and sanitized.
"""

from __future__ import annotations

import numpy as np

from .contracts import HardContractError, sha256_bytes, canonical_json


def sample_genelink_training_edges(
    positive_edges: np.ndarray,
    train_candidate_edges: np.ndarray,
    known_supervision_pairs: frozenset[tuple[int, int]],
    visible_prior_pairs: frozenset[tuple[int, int]],
    *,
    seed: int,
    negative_ratio: int = 1,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    positive = np.asarray(positive_edges, dtype=np.int64)
    candidates = np.asarray(train_candidate_edges, dtype=np.int64)
    if positive.ndim != 2 or positive.shape[1] != 2 or len(positive) == 0:
        raise HardContractError("GENELink training needs non-empty positive edges")
    if candidates.ndim != 2 or candidates.shape[1] != 2:
        raise HardContractError("GENELink candidate negative edges must have two columns")
    if negative_ratio <= 0:
        raise HardContractError("GENELink negative_ratio must be positive")
    if len(set(map(tuple, positive.tolist()))) != len(positive):
        raise HardContractError("GENELink positive training edges must be unique")

    # As in upstream, negative targets belong to the *same TF* as positives.
    # Benchmark-specific exclusions prevent known regulatory interactions from
    # being mislabeled as negatives, and never expand the frozen train pool.
    forbidden = set(known_supervision_pairs) | set(visible_prior_pairs)
    forbidden.update(map(tuple, positive.tolist()))
    admissible_by_tf: dict[int, list[tuple[int, int]]] = {}
    seen_candidates: set[tuple[int, int]] = set()
    for source, target in candidates.tolist():
        edge = (int(source), int(target))
        if edge in seen_candidates:
            raise HardContractError("GENELink frozen negative candidate pool contains duplicates")
        seen_candidates.add(edge)
        if source == target or edge in forbidden:
            continue
        admissible_by_tf.setdefault(int(source), []).append(edge)

    positive_counts: dict[int, int] = {}
    for source in positive[:, 0].tolist():
        positive_counts[int(source)] = positive_counts.get(int(source), 0) + 1

    rng = np.random.default_rng(int(seed))
    negatives: list[tuple[int, int]] = []
    by_tf_audit: dict[str, dict[str, int]] = {}
    for tf in sorted(positive_counts):
        quota = positive_counts[tf] * int(negative_ratio)
        available = admissible_by_tf.get(tf, [])
        if len(available) < quota:
            raise HardContractError(
                "GENELink TF-matched negative pool is insufficient for "
                f"TF {tf}: need {quota}, available {len(available)}; "
                "refusing cross-TF fallback"
            )
        selected_indices = np.sort(rng.choice(len(available), size=quota, replace=False))
        negatives.extend(available[int(index)] for index in selected_indices)
        by_tf_audit[str(tf)] = {
            "n_positive": positive_counts[tf],
            "n_admissible_negative": len(available),
            "n_selected_negative": quota,
        }

    selected = np.asarray(negatives, dtype=np.int64).reshape(-1, 2)
    expected = len(positive) * int(negative_ratio)
    if len(selected) != expected or len(set(map(tuple, selected.tolist()))) != len(selected):
        raise HardContractError("GENELink TF-matched negative selection violates frozen ratio or uniqueness")
    edges = np.concatenate([positive, selected], axis=0)
    labels = np.concatenate([
        np.ones(len(positive), dtype=np.int64),
        np.zeros(len(selected), dtype=np.int64),
    ])
    audit: dict[str, object] = {
        "seed": int(seed),
        "negative_sampling": "per_tf_count_matched_without_replacement",
        "upstream_reference": "Code/Train_Test_Split.py::train_val_test_set",
        "negative_ratio": int(negative_ratio),
        "n_positive": int(len(positive)),
        "n_negative": int(len(selected)),
        "n_candidate_rows": int(len(candidates)),
        "n_admissible_negative_rows": int(sum(map(len, admissible_by_tf.values()))),
        "known_supervision_pair_count": int(len(known_supervision_pairs)),
        "visible_prior_pair_count": int(len(visible_prior_pairs)),
        "n_positive_tfs": len(positive_counts),
        "by_tf": by_tf_audit,
        "negative_edge_sha256": sha256_bytes(canonical_json(selected.tolist()).encode("utf-8")),
        "training_order": "positives_then_tf_sorted_seeded_unique_negatives",
        "cross_tf_fallback": False,
    }
    return edges, labels, audit
