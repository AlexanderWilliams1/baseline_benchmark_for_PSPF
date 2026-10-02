"""Deterministic native negative sampling for GENELink."""

from __future__ import annotations

from typing import Any

import numpy as np

from .contracts import HardContractError, edge_set, sha256_bytes, canonical_json


def sample_genelink_training_edges(
    positive_edges: np.ndarray,
    train_candidate_edges: np.ndarray,
    known_supervision_pairs: frozenset[tuple[int, int]],
    visible_prior_pairs: frozenset[tuple[int, int]],
    *,
    seed: int,
    negative_ratio: int = 1,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    positive = np.asarray(positive_edges, dtype=np.int64)
    candidates = np.asarray(train_candidate_edges, dtype=np.int64)
    if positive.ndim != 2 or positive.shape[1] != 2 or len(positive) == 0:
        raise HardContractError("GENELink training needs non-empty positive edges")
    if negative_ratio <= 0:
        raise HardContractError("GENELink negative_ratio must be positive")
    forbidden = set(known_supervision_pairs) | set(visible_prior_pairs)
    admissible = np.asarray(
        [edge for edge in candidates.tolist() if tuple(map(int, edge)) not in forbidden],
        dtype=np.int64,
    )
    need = int(len(positive) * negative_ratio)
    if len(admissible) < need:
        raise HardContractError(f"GENELink negative pool has {len(admissible)} rows but {need} are required")
    rng = np.random.default_rng(int(seed))
    selected = admissible[np.sort(rng.choice(len(admissible), size=need, replace=False))]
    edges = np.concatenate([positive, selected], axis=0)
    labels = np.concatenate([np.ones(len(positive), dtype=np.int64), np.zeros(len(selected), dtype=np.int64)])
    order = np.concatenate([np.arange(len(positive)), np.arange(len(selected)) + len(positive)])
    audit = {
        "seed": int(seed),
        "negative_ratio": int(negative_ratio),
        "n_positive": int(len(positive)),
        "n_negative": int(len(selected)),
        "n_candidate_rows": int(len(candidates)),
        "n_admissible_negative_rows": int(len(admissible)),
        "known_supervision_pair_count": int(len(known_supervision_pairs)),
        "visible_prior_pair_count": int(len(visible_prior_pairs)),
        "negative_edge_sha256": sha256_bytes(canonical_json(selected.tolist()).encode("utf-8")),
        "training_order": "positives_then_seeded_without_replacement_negatives",
    }
    return edges, labels, audit

