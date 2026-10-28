"""Frozen, test-independent hyperparameter selection contract for original baselines.

The selection artifact is local, ignored by Git, and bound to the exact frozen
candidate/split/prior inputs. No sealed-test score is ever an HPO input.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import HardContractError, sha256_file

HPO_SEEDS = (17, 42, 101)
HPO_SELECTION_SCHEMA = "formal-original-method-hpo-v4-es100-mll500"
PMF_SEARCH_SEED = 20261021
PMF_SEARCH_TRIALS = 20
PMF_FULL_EPOCHS = 4000
FORMAL_HPO_SEARCH_POLICY = {
    "genelink": {"strategy": "complete_grid", "candidate_count": 15},
    "pmf_grn": {"strategy": "uniform_without_replacement", "candidate_count": 20,
                "search_seed": PMF_SEARCH_SEED, "full_epochs": PMF_FULL_EPOCHS,
                "early_stopping": True, "stop_policy": "epoch-patience-100"},
}

PMF_HPO_POLICY = {"max_epochs": 4000, "min_epochs": 1000,
                  "patience_epochs": 100, "first_interval": 10,
                  "later_interval": 25, "min_delta": 0.0}
# Serialized in the already-frozen HPO selection artifact under
# "pmf_final_policy". This is a HISTORICAL protocol record, not the runtime
# final-fit epoch cap. Keep its value unchanged for artifact compatibility.
PMF_HISTORICAL_FINAL_POLICY = {"max_epochs": 4000, "min_epochs": 1000,
                               "patience_epochs": 500, "interval": 100,
                               "min_delta": 0.0, "mll_samples": 100}

# Backward-compatible name used by existing HPO verification and historical tests.
# It denotes the serialized 4,000-epoch policy, not the final runtime budget.
PMF_FINAL_POLICY = PMF_HISTORICAL_FINAL_POLICY

def checked_pmf_final_policy(settings: dict[str, Any]) -> dict[str, Any]:
    """Validate the runtime final-fit budget, independently of frozen HPO.

    Legacy 'epochs' and the sealed HPO selection artifact remain at 4000.
    Final training must explicitly specify 'final_max_epochs'; missing it is
    an error, never a silent fallback to the historical 4000-epoch budget.
    """
    if settings.get("epochs") != PMF_HISTORICAL_FINAL_POLICY["max_epochs"]:
        raise HardContractError("PMF HPO legacy epochs must remain 4000")
    if "final_max_epochs" not in settings:
        raise HardContractError(
            "pmf_grn.final_max_epochs must be explicit; set 10000 for the formal pipeline"
        )
    budget = settings["final_max_epochs"]
    interval = PMF_HISTORICAL_FINAL_POLICY["interval"]
    if (type(budget) is not int or budget < PMF_HISTORICAL_FINAL_POLICY["min_epochs"]
            or budget % interval != 0):
        raise HardContractError(
            "pmf_grn.final_max_epochs must be an integer >= 1000, divisible by 100"
        )
    actual = {"max_epochs": budget,
              "min_epochs": settings.get("final_min_epochs"),
              "patience_epochs": settings.get("final_patience_epochs"),
              "interval": settings.get("mll_val_after"),
              "min_delta": settings.get("final_min_delta"),
              "mll_samples": settings.get("mll_samples")}
    expected = {**PMF_HISTORICAL_FINAL_POLICY, "max_epochs": budget}
    if actual != expected:
        raise HardContractError(f"PMF final early stopping policy mismatch: {actual}")
    return expected

def pmf_final_plateau_stopped(
    epoch: int, best_epoch: int, policy: dict[str, Any] | None = None
) -> bool:
    effective = PMF_HISTORICAL_FINAL_POLICY if policy is None else policy
    return (epoch >= effective["min_epochs"] and best_epoch > 0
            and epoch - best_epoch >= effective["patience_epochs"])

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
    return (epoch >= PMF_HPO_POLICY["min_epochs"] and best_epoch > 0
            and epoch - best_epoch >= PMF_HPO_POLICY["patience_epochs"])


GENELINK_GRID = tuple(
    {"learning_rate": lr, "output_dim": dim}
    for lr in (0.001, 0.003, 0.005, 0.007, 0.009)
    for dim in (8, 16, 32)
)
PMF_A_STDS = (0.1, 0.2, 0.3, 0.4, 0.5, 1.0, 2.0, 4.0)
PMF_U_STDS = (2.0, 5.0, 10.0, 20.0)
PMF_ANNEAL = (1.0, 10.0, 20.0)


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
    # The final training budget is not an HPO input. Strip only this explicit
    # runtime key to preserve the exact SHA256 of existing frozen HPO artifacts.
    hpo_pmf_settings = dict(config.get("pmf_grn", {}))
    hpo_pmf_settings.pop("final_max_epochs", None)
    return {
        "snapshot_sha256": str(contract.snapshot.manifest["canonical_snapshot_sha256"]),
        "candidate_sha256": str(contract.hashes["candidate_sha256"]),
        "split_sha256": str(contract.hashes["split_sha256"]),
        "development_prior_sha256": sha256_file(contract.snapshot.snapshot_root / "development_prior_records.tsv"),
        "input_h5ad_sha256": sha256_file(config["cogaps_input_h5ad"]),
        "hpo_method_settings_sha256": hashlib.sha256(json.dumps(
            {"genelink": config.get("genelink", {}), "pmf_grn": hpo_pmf_settings},
            sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf8")).hexdigest(),
    }


def _checked_finite_score(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise HardContractError(f"{name} is not numeric") from exc
    if not np.isfinite(number) or not 0 <= number <= 1:
        raise HardContractError(f"{name} must be finite in [0,1]")
    return number


def verify_pmf_trial_outcome(outcome: dict[str, Any]) -> None:
    """Reject incomplete, fabricated, or wrong-policy PMF HPO fit records."""
    policy = PMF_HPO_POLICY
    if outcome.get("full_budget") is not False or outcome.get("hpo_policy") != policy:
        raise HardContractError("PMF fit does not use the frozen early-stop protocol")
    epoch = outcome.get("epochs_ran")
    best_epoch = outcome.get("selected_epoch")
    if (type(epoch) is not int or not policy["min_epochs"] <= epoch <= policy["max_epochs"]
            or not pmf_validation_due(epoch)):
        raise HardContractError("PMF fit ended outside the legal validation/epoch range")
    trace = outcome.get("validation_trace")
    expected_epochs = [e for e in range(1, epoch + 1) if pmf_validation_due(e)]
    if not isinstance(trace, list) or len(trace) != len(expected_epochs):
        raise HardContractError("incomplete PMF validation trace")
    best = -float("inf")
    observed_best_epoch = 0
    observed_best_auroc = None
    for expected_epoch, point in zip(expected_epochs, trace):
        if not isinstance(point, dict) or point.get("epoch") != expected_epoch:
            raise HardContractError("PMF validation epochs are missing or reordered")
        value = _checked_finite_score(point.get("prior_AUPRC"), "PMF prior AUPRC")
        roc = _checked_finite_score(point.get("prior_AUROC"), "PMF prior AUROC")
        try:
            loss = float(point["training_loss"])
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            raise HardContractError("PMF trace has invalid training loss") from exc
        if not np.isfinite(loss):
            raise HardContractError("PMF trace has nonfinite training loss")
        if value > best + policy["min_delta"]:
            best, observed_best_epoch, observed_best_auroc = value, expected_epoch, roc
        if not np.isclose(point.get("best_so_far", float("nan")), best, rtol=0, atol=1e-12):
            raise HardContractError("PMF best-so-far trace inconsistent")
        # It must not keep training past the first legal plateau.
        if expected_epoch < epoch and pmf_plateau_stopped(expected_epoch, observed_best_epoch):
            raise HardContractError("PMF training continued past an early-stop point")
    if (best_epoch != observed_best_epoch or
            not np.isclose(outcome.get("selection_AUPRC", float("nan")), best, rtol=0, atol=1e-12) or
            not np.isclose(outcome.get("selection_AUROC", float("nan")), observed_best_auroc,
                           rtol=0, atol=1e-12)):
        raise HardContractError("PMF selected checkpoint does not match trace")
    if epoch < policy["max_epochs"]:
        if outcome.get("stop_reason") != "prior_AUPRC_plateau" or not pmf_plateau_stopped(epoch, best_epoch):
            raise HardContractError("PMF early-stop reason/epoch inconsistent")
    elif outcome.get("stop_reason") != "max_epochs":
        raise HardContractError("PMF max-budget stop reason inconsistent")


def verify_selection(selection: dict[str, Any], identity: dict[str, str]) -> None:
    """Require reproducible, complete 45+60-fit HPO before final evaluation."""
    if selection.get("schema") != HPO_SELECTION_SCHEMA:
        raise HardContractError("incompatible formal original-method HPO schema")
    if selection.get("contract_identity") != identity:
        raise HardContractError("HPO input provenance identity mismatch")
    if selection.get("pmf_hpo_policy") != PMF_HPO_POLICY:
        raise HardContractError("PMF validation cadence identity mismatch")
    if selection.get("pmf_final_policy") != PMF_HISTORICAL_FINAL_POLICY:
        raise HardContractError("PMF final selection/stopping policy mismatch")
    if selection.get("search_policy") != FORMAL_HPO_SEARCH_POLICY:
        raise HardContractError("HPO search budget or early-stop policy mismatch")
    if selection.get("hpo_seeds") != list(HPO_SEEDS):
        raise HardContractError("HPO seed roster mismatch")
    if selection.get("sealed_test_used") is not False or selection.get("grnboost2_external_hpo") is not False:
        raise HardContractError("HPO supervision-source flags mismatch")
    if selection.get("complete") is not True or selection.get("total_fits") != 105:
        raise HardContractError("HPO must complete exactly 105 fits")
    if selection.get("selection_criteria") != {
        "genelink": "TRRUST development AUPRC",
        "pmf_grn": "held-out target-row CollecTRI prior AUPRC",
    }:
        raise HardContractError("HPO selection objectives differ")
    chosen, trials = selection.get("selected"), selection.get("trials")
    if not isinstance(chosen, dict) or set(chosen) != {"genelink", "pmf_grn"}:
        raise HardContractError("GENELink and PMF-GRN selections both required")
    if not isinstance(trials, dict) or set(trials) != {"genelink", "pmf_grn"}:
        raise HardContractError("both complete HPO trial tables required")
    expected = {"genelink": list(GENELINK_GRID), "pmf_grn": list(deterministic_pmf_grid())}
    for method, candidates in expected.items():
        rows = trials[method]
        if not isinstance(rows, list) or len(rows) != len(candidates):
            raise HardContractError(f"{method}: missing/extra HPO candidates")
        means = []
        for index, (row, candidate) in enumerate(zip(rows, candidates)):
            if not isinstance(row, dict) or row.get("candidate_index") != index or row.get("parameters") != candidate:
                raise HardContractError(f"{method}: candidate index/order/config mismatch")
            outcomes = row.get("per_seed")
            if not isinstance(outcomes, list) or len(outcomes) != len(HPO_SEEDS) or not all(isinstance(x, dict) for x in outcomes):
                raise HardContractError(f"{method}: incomplete per-seed fits")
            if [x.get("seed") for x in outcomes] != list(HPO_SEEDS):
                raise HardContractError(f"{method}: fit seed mismatch")
            scores = []
            for outcome in outcomes:
                scores.append(_checked_finite_score(outcome.get("selection_AUPRC"), method))
                epoch = outcome.get("selected_epoch")
                if type(epoch) is not int or not 1 <= epoch <= (PMF_FULL_EPOCHS if method == "pmf_grn" else 20):
                    raise HardContractError(f"{method}: invalid selected epoch")
                if method == "pmf_grn":
                    verify_pmf_trial_outcome(outcome)
            mean = float(np.mean(scores))
            if not np.isclose(row.get("mean_selection_AUPRC", float("nan")), mean, rtol=0, atol=1e-12):
                raise HardContractError(f"{method}: altered mean AUPRC")
            means.append(mean)
        best = max(range(len(means)), key=lambda idx: means[idx])
        if chosen[method] != candidates[best]:
            raise HardContractError(f"{method}: selection not determined by trial means")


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
        checked_pmf_hpo_policy(config.get("pmf_grn", {}))
        checked_pmf_final_policy(config.get("pmf_grn", {}))
    return {**dict(config.get(method, {})), **selection["selected"][method]}


def deterministic_pmf_grid(seed: int = PMF_SEARCH_SEED) -> tuple[dict[str, float], ...]:
    """20 unique uniform random configurations from the 96-entry expanded grid."""
    grid = [{"prior_std_logit_A": float(a), "prior_std_log_U": float(u),
             "initial_annealing_factor": float(t)}
            for a in PMF_A_STDS for u in PMF_U_STDS for t in PMF_ANNEAL]
    indices = np.random.default_rng(seed).choice(len(grid), size=PMF_SEARCH_TRIALS, replace=False)
    return tuple(grid[int(i)] for i in indices)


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
