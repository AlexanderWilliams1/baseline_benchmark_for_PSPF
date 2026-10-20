"""Frozen, test-independent hyperparameter selection contract for original baselines.

The selection artifact is local, ignored by Git, and bound to the exact frozen
candidate/split/prior inputs. No sealed-test score is ever an HPO input.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import HardContractError, sha256_file

HPO_SEEDS = (17, 42, 101)
HPO_SELECTION_SCHEMA = "original-method-hpo-v2"
PMF_HPO_POLICY = {"max_epochs": 4000, "min_epochs": 1000,
                  "patience_epochs": 100, "first_interval": 10,
                  "later_interval": 25, "min_delta": 0.0}

def checked_pmf_hpo_policy(settings: dict[str, Any]) -> dict[str, Any]:
    actual = {"max_epochs": settings.get("hpo_epochs"),
              "min_epochs": settings.get("hpo_min_epochs"),
              "patience_epochs": settings.get("hpo_patience_epochs"),
              "first_interval": 10, "later_interval": settings.get("hpo_val_after"),
              "min_delta": 0.0}
    if actual != PMF_HPO_POLICY:
        raise HardContractError(f"PMF HPO policy mismatch: {actual}")
    return dict(PMF_HPO_POLICY)

def pmf_validation_due(epoch: int) -> bool:
    return epoch > 0 and (epoch % (10 if epoch <= 100 else 25) == 0 or epoch == 4000)

def pmf_plateau_stopped(epoch: int, best_epoch: int) -> bool:
    return epoch >= 1000 and best_epoch > 0 and epoch - best_epoch >= 100


GENELINK_GRID = tuple(
    {"learning_rate": lr, "output_dim": dim}
    for lr in (0.001, 0.003, 0.005)
    for dim in (8, 16, 32)
)
PMF_A_STDS = (0.1, 0.2, 0.3, 0.4, 0.5, 1.0, 2.0, 4.0)
PMF_U_STDS = (2.0, 5.0, 10.0)
PMF_ANNEAL = (1.0, 10.0)


AUTHOR_PMF_FIXED = {
    "learning_rate": 0.1,
    "clip_norm": 0.0001,
    "min_prior_hparam": 0.0005,
    "max_prior_hparam": 0.9995,
    "guide_max_std_log_U": 2,
    "annealing_epochs": 999999,
    "epochs": 4000,
}


def validate_pmf_author_settings(settings: dict[str, Any]) -> None:
    mismatches = {
        name: {"expected": expected, "observed": settings.get(name)}
        for name, expected in AUTHOR_PMF_FIXED.items()
        if settings.get(name) != expected
    }
    if mismatches:
        raise HardContractError(
            "PMF original-author HPO fixed settings mismatch: " + str(mismatches)
        )


def selection_path(config_path: str | Path) -> Path:
    source = Path(config_path).resolve()
    return source.with_name(source.stem + ".hpo_selection.local.json")


def contract_identity(contract: Any, config: dict[str, Any]) -> dict[str, str]:
    return {
        "snapshot_sha256": str(contract.snapshot.manifest["canonical_snapshot_sha256"]),
        "candidate_sha256": str(contract.hashes["candidate_sha256"]),
        "split_sha256": str(contract.hashes["split_sha256"]),
        "development_prior_sha256": sha256_file(contract.snapshot.snapshot_root / "development_prior_records.tsv"),
        "input_h5ad_sha256": sha256_file(config["cogaps_input_h5ad"]),
    }


def verify_selection(selection: dict[str, Any], identity: dict[str, str]) -> None:
    if selection.get("schema") != HPO_SELECTION_SCHEMA:
        raise HardContractError("missing or incompatible original-method HPO selection schema")
    if selection.get("contract_identity") != identity:
        raise HardContractError("HPO selection identity does not match the frozen benchmark inputs")
    if selection.get("pmf_hpo_policy") != PMF_HPO_POLICY:
        raise HardContractError("PMF HPO stopping policy identity mismatch")
    if selection.get("hpo_seeds") != list(HPO_SEEDS):
        raise HardContractError("HPO tuning seeds differ from preregistered [17,42,101]")
    chosen = selection.get("selected", {})
    if set(chosen) != {"genelink", "pmf_grn"}:
        raise HardContractError("selection must contain GENELink and PMF-GRN, with GRNBoost2 untuned")
    if chosen["genelink"] not in GENELINK_GRID:
        raise HardContractError("GENELink selected parameters are not in frozen search grid")
    pmf = chosen["pmf_grn"]
    if set(pmf) != {"prior_std_logit_A", "prior_std_log_U", "initial_annealing_factor"}:
        raise HardContractError("PMF selection parameter names do not match author-style search")
    if (pmf["prior_std_logit_A"] not in PMF_A_STDS
            or pmf["prior_std_log_U"] not in PMF_U_STDS
            or pmf["initial_annealing_factor"] not in PMF_ANNEAL):
        raise HardContractError("PMF selected parameters are outside author search ranges")


def read_selection(path: str | Path, identity: dict[str, str]) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise HardContractError(f"frozen original-method HPO selection missing: {source}; run --hpo first")
    data = json.loads(source.read_text(encoding="utf-8"))
    verify_selection(data, identity)
    return data


def resolve_selected_settings(config: dict[str, Any], contract: Any, method: str) -> dict[str, Any]:
    if method == "grnboost2":
        return dict(config.get(method, {}))
    path = config.get("_hpo_selection_path")
    if not path:
        raise HardContractError("HPO selection path is missing from loaded config")
    selection = read_selection(path, contract_identity(contract, config))
    if method == "pmf_grn":
        validate_pmf_author_settings(config.get("pmf_grn", {}))
    return {**dict(config.get(method, {})), **selection["selected"][method]}


def deterministic_pmf_grid() -> tuple[dict[str, float], ...]:
    """Author-provided candidate values; deterministic 10-trial random search."""
    rng = np.random.default_rng(20261019)
    a = rng.choice(PMF_A_STDS, 10)
    u = rng.choice(PMF_U_STDS, 10)
    anneal = rng.choice(PMF_ANNEAL, 10)
    return tuple(
        {"prior_std_logit_A": float(a[i]),
         "prior_std_log_U": float(u[i]),
         "initial_annealing_factor": float(anneal[i])}
        for i in range(10)
    )


def prior_row_holdout(prior: np.ndarray, *, seed: int, frac: float = 0.2):
    """Target-row holdout matching the upstream split_prior.py concept.

    A target is held out as an entire row, not as arbitrary individual edges.
    The split is built only from the already visibility-sanitized prior.
    """
    matrix = np.asarray(prior, dtype=np.float32)
    if matrix.ndim != 2 or not (0 < frac < 1) or not np.isfinite(matrix).all():
        raise HardContractError("PMF HPO prior or holdout fraction is invalid")
    indices = np.random.default_rng(int(seed)).permutation(matrix.shape[0])
    holdout_rows = indices[: int(matrix.shape[0] * frac)]
    train = matrix.copy()
    validation = np.zeros_like(matrix)
    validation[holdout_rows] = matrix[holdout_rows]
    train[holdout_rows] = 0
    if int(np.count_nonzero(validation)) == 0:
        raise HardContractError("PMF held-out gene rows contain no positive prior; fail closed")
    if np.any(train[holdout_rows]) or np.any(train + validation > 1):
        raise HardContractError("PMF prior split leaked held-out entries")
    return train, holdout_rows, validation
