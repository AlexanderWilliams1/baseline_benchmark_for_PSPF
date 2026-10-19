"""Isolated *diagnostic* HPO pilot; never writes a formal selection artifact.

The sealed-test edge set is not accessed by the objective functions. Results
are descriptive only and MUST NOT authorize formal 20-seed inference.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .contracts import HardContractError, atomic_json
from .hpo_contract import (
    GENELINK_GRID, HPO_SEEDS, PMF_A_STDS, PMF_U_STDS, PMF_ANNEAL,
    contract_identity, validate_pmf_author_settings,
)
from .hpo_runner import _genelink_trial, _pmf_prior_matrix, _pmf_trial
from .pspf_bridge import build_wu_pspf_contract
from .wu_expression import load_cogaps_expression


PILOT_SCHEMA = "diagnostic-hpo-pilot-v1"
SMAC3_VERSION = "2.4.1"
SMAC3_TRIALS = 8
SMAC3_INITIAL_DESIGN = 3
SMAC3_RECHECK_TOP = 2


def _checked_score(outcome: dict) -> float:
    value = float(outcome["selection_AUPRC"])
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise HardContractError("pilot selection AUPRC must be finite in [0, 1]")
    return value


def _new_report(method: str, identity: dict) -> dict:
    return {
        "schema": PILOT_SCHEMA,
        "method": method,
        "contract_identity": identity,
        "hpo_seeds": list(HPO_SEEDS),
        "pilot_only": True,
        "formal_selection_authorized": False,
        "sealed_test_used": False,
        "trials": [],
    }


def summarize_genelink(trials: list[dict]) -> dict:
    """Descriptive boundary report. Do not interpret boundary hits as proof of HPO adequacy."""
    if len(trials) != len(GENELINK_GRID):
        raise HardContractError("GENELink pilot must contain the complete frozen 3x3 grid")
    observed = {(t["parameters"]["learning_rate"], t["parameters"]["output_dim"]): t
                for t in trials}
    expected = {(p["learning_rate"], p["output_dim"]) for p in GENELINK_GRID}
    if set(observed) != expected:
        raise HardContractError("GENELink pilot trial grid is incomplete or duplicated")
    scores = {}
    for key, trial in observed.items():
        per_seed = trial["per_seed"]
        if [v["seed"] for v in per_seed] != list(HPO_SEEDS):
            raise HardContractError("GENELink pilot has incomplete or reordered HPO seeds")
        scores[key] = [_checked_score(x) for x in per_seed]
    ranked = sorted(scores, key=lambda k: (-np.mean(scores[k]), k[0], k[1]))
    per_seed_best = []
    for i, seed in enumerate(HPO_SEEDS):
        best = sorted(scores, key=lambda k: (-scores[k][i], k[0], k[1]))[0]
        per_seed_best.append({
            "seed": seed, "parameters": {"learning_rate": best[0], "output_dim": best[1]},
            "selection_AUPRC": float(scores[best][i]),
        })
    lr_lo, lr_hi = min(p[0] for p in scores), max(p[0] for p in scores)
    dim_lo, dim_hi = min(p[1] for p in scores), max(p[1] for p in scores)
    counts = {
        "learning_rate_lower": sum(x["parameters"]["learning_rate"] == lr_lo for x in per_seed_best),
        "learning_rate_upper": sum(x["parameters"]["learning_rate"] == lr_hi for x in per_seed_best),
        "output_dim_lower": sum(x["parameters"]["output_dim"] == dim_lo for x in per_seed_best),
        "output_dim_upper": sum(x["parameters"]["output_dim"] == dim_hi for x in per_seed_best),
    }
    return {
        "grid_mean_leader": {"learning_rate": ranked[0][0], "output_dim": ranked[0][1],
                             "mean_selection_AUPRC": float(np.mean(scores[ranked[0]])),
                             "sd_selection_AUPRC": float(np.std(scores[ranked[0]], ddof=1))},
        "per_seed_best": per_seed_best,
        "boundary_best_seed_counts": counts,
        "possible_upper_boundary_pressure": {
            "learning_rate": counts["learning_rate_upper"] >= 2,
            "output_dim": counts["output_dim_upper"] >= 2,
        },
        "interpretation": "Descriptive only; boundary pressure is not proof that extending a range improves validation.",
    }


def summarize_pmf(trials: list[dict]) -> dict:
    if len(trials) != SMAC3_TRIALS:
        raise HardContractError("PMF pilot requires exactly 8 distinct search configurations")
    seen = set()
    for trial in trials:
        p = trial["parameters"]
        key = (p["prior_std_logit_A"], p["prior_std_log_U"], p["initial_annealing_factor"])
        if key in seen:
            raise HardContractError("PMF pilot SMAC3 returned duplicate configurations")
        seen.add(key)
        if p["prior_std_logit_A"] not in PMF_A_STDS or p["prior_std_log_U"] not in PMF_U_STDS or p["initial_annealing_factor"] not in PMF_ANNEAL:
            raise HardContractError("PMF pilot trial outside author search space")
        if trial["per_seed"][0]["seed"] != HPO_SEEDS[0]:
            raise HardContractError("PMF pilot search seed differs from frozen seed 17")
    ranking = sorted(trials, key=lambda t: (-_checked_score(t["per_seed"][0]), t["candidate_index"]))
    top = ranking[:SMAC3_RECHECK_TOP]
    if any([x["seed"] for x in t["per_seed"]] != list(HPO_SEEDS) for t in top):
        raise HardContractError("PMF top-two configurations require seed 17/42/101")
    return {
        "top_two_full_seed": [
            {"parameters": t["parameters"],
             "per_seed_AUPRC": [float(_checked_score(x)) for x in t["per_seed"]],
             "mean_selection_AUPRC": float(np.mean([_checked_score(x) for x in t["per_seed"]]))}
            for t in sorted(top, key=lambda t: -np.mean([_checked_score(x) for x in t["per_seed"]]))
        ],
        "total_fit_count": sum(len(t["per_seed"]) for t in trials),
        "interpretation": "Pilot top-two are shortlisted using seed 17 only; not a formal 3-seed HPO winner.",
    }


def _ensure_absent(path: Path) -> None:
    if path.exists():
        raise HardContractError(
            f"pilot output already exists; do not overwrite scientific diagnostic results: {path}"
        )


def _run_genelink(config, contract, expression, root: Path, identity: dict) -> None:
    destination = root / "genelink_grid_pilot.json"
    _ensure_absent(destination)
    report = _new_report("genelink", identity)
    report["objective"] = "TRRUST development AUPRC, original GENELink GAT/MLP/BCE"
    report["grid"] = list(GENELINK_GRID)
    # Write incremental pilot diagnostics so interrupted expensive runs remain auditable.
    for idx, params in enumerate(GENELINK_GRID):
        outcomes = []
        for seed in HPO_SEEDS:
            outcome = _genelink_trial(config, contract, expression, params, seed)
            _checked_score(outcome)
            outcomes.append({"seed": seed, **outcome})
            print(f"PILOT_GENELINK index={idx} seed={seed} dev_AUPRC={outcome['selection_AUPRC']}", flush=True)
        report["trials"].append({"candidate_index": idx, "parameters": dict(params), "per_seed": outcomes})
        atomic_json(report, destination)
    report["summary"] = summarize_genelink(report["trials"])
    report["complete"] = True
    atomic_json(report, destination)
    print(f"PILOT_GENELINK_COMPLETE {destination}", flush=True)


def _pmf_data(config, contract, expression, root: Path):
    import anndata as ad
    from .raw_counts import reconstruct_raw_counts, validate_raw_counts_output
    work = root / "pmf_runtime"
    work.mkdir(parents=True, exist_ok=True)
    raw_file = work / "wu_pmf_counts.h5ad"
    if not raw_file.is_file():
        reconstruct_raw_counts(config, expression, raw_file, work / "pmf_raw_qc.json")
    else:
        validate_raw_counts_output(raw_file, expression)
    raw = ad.read_h5ad(raw_file)
    if list(raw.obs_names.astype(str)) != list(expression.cells) or list(raw.var_names.astype(str)) != list(expression.genes):
        raise HardContractError("PMF pilot raw counts axes do not match frozen CoGAPS axes")
    counts = raw.X.toarray() if hasattr(raw.X, "toarray") else np.asarray(raw.X)
    return torch.as_tensor(np.asarray(counts, dtype=np.float32)), _pmf_prior_matrix(expression, contract)


def _run_pmf(config, contract, expression, root: Path, identity: dict) -> None:
    destination = root / "pmf_smac3_pilot.json"
    _ensure_absent(destination)
    validate_pmf_author_settings(config.get("pmf_grn", {}))
    try:
        import smac
        from ConfigSpace import Categorical, ConfigurationSpace
        from smac import HyperparameterOptimizationFacade, Scenario
    except ImportError as exc:
        raise HardContractError("SMAC3 pilot requires optional package: pip install -r requirements-pilot-smac.txt") from exc
    from importlib.metadata import version
    if version("smac") != SMAC3_VERSION:
        raise HardContractError(f"SMAC3 pilot requires smac=={SMAC3_VERSION}")
    data, prior = _pmf_data(config, contract, expression, root)
    report = _new_report("pmf_grn", identity)
    report.update({
        "objective": "author-style held-out-target-row stage-visible CollecTRI prior AUPRC",
        "optimizer": "SMAC3 HyperparameterOptimizationFacade",
        "surrogate": "RandomForest",
        "fidelity": "single/full hpo_epochs, no pruning, no Hyperband",
        "smac_version": version("smac"),
        "initial_design": SMAC3_INITIAL_DESIGN,
        "search_seed": HPO_SEEDS[0],
        "n_search_configs": SMAC3_TRIALS,
        "selection_metric": "maximize validation AUPRC; optimizer minimizes 1 - AUPRC",
    })
    cs = ConfigurationSpace(seed=20261019)
    cs.add([
        Categorical("prior_std_logit_A", list(PMF_A_STDS)),
        Categorical("prior_std_log_U", list(PMF_U_STDS)),
        Categorical("initial_annealing_factor", list(PMF_ANNEAL)),
    ])
    scenario = Scenario(
        configspace=cs,
        deterministic=True,
        n_trials=SMAC3_TRIALS,
        n_workers=1,
        seed=20261019,
        name="pmf_grn_pilot_v1",
        output_directory=root / "smac3_runtime",
    )

    def objective(smac_config, seed: int = 0) -> float:
        params = {key: float(smac_config[key]) for key in
                  ("prior_std_logit_A", "prior_std_log_U", "initial_annealing_factor")}
        if any(t["parameters"] == params for t in report["trials"]):
            raise HardContractError("PMF pilot repeated a configuration; budget must remain 8 distinct configs")
        # The search stage *always* uses the same biological data split and seed.
        outcome = _pmf_trial(config, data, prior, params, HPO_SEEDS[0], Path(__file__).resolve().parents[1])
        score = _checked_score(outcome)
        report["trials"].append({
            "candidate_index": len(report["trials"]), "parameters": params,
            "per_seed": [{"seed": HPO_SEEDS[0], **outcome}],
        })
        atomic_json(report, destination)
        print(f"PILOT_PMF index={len(report['trials']) - 1} seed={HPO_SEEDS[0]} prior_AUPRC={score}", flush=True)
        return 1.0 - score

    facade = HyperparameterOptimizationFacade(
        scenario,
        objective,
        initial_design=HyperparameterOptimizationFacade.get_initial_design(
            scenario, n_configs=SMAC3_INITIAL_DESIGN, max_ratio=0.5
        ),
        config_selector=HyperparameterOptimizationFacade.get_config_selector(scenario, retrain_after=1),
        overwrite=True,
    )
    surrogate_name = type(facade._model).__name__  # type check guards against accidental GP selection
    if "RandomForest" not in surrogate_name:
        raise HardContractError(f"SMAC3 pilot expected RF surrogate, got {surrogate_name}")
    facade.optimize()
    if len(report["trials"]) != SMAC3_TRIALS:
        raise HardContractError("SMAC3 pilot finished without exactly eight unique configuration evaluations")
    top_two = sorted(report["trials"], key=lambda t: (-_checked_score(t["per_seed"][0]), t["candidate_index"]))[:2]
    for trial in top_two:
        for seed in HPO_SEEDS[1:]:
            outcome = _pmf_trial(config, data, prior, trial["parameters"], seed, Path(__file__).resolve().parents[1])
            _checked_score(outcome)
            trial["per_seed"].append({"seed": seed, **outcome})
            atomic_json(report, destination)
            print(f"PILOT_PMF_RECHECK index={trial['candidate_index']} seed={seed} prior_AUPRC={outcome['selection_AUPRC']}", flush=True)
    report["summary"] = summarize_pmf(report["trials"])
    report["complete"] = True
    atomic_json(report, destination)
    print(f"PILOT_PMF_COMPLETE {destination}", flush=True)


def run_hpo_pilot(config_path: str | Path, method: str) -> int:
    """Run one explicitly selected pilot without writing original formal --hpo output."""
    from .config import load_config, output_dir
    if method not in {"genelink", "pmf_grn"}:
        raise HardContractError("pilot method must be genelink or pmf_grn")
    config, actual_path = load_config(config_path)
    root = output_dir(config, actual_path) / "pilot_hpo"
    root.mkdir(parents=True, exist_ok=True)
    destination = root / ("genelink_grid_pilot.json" if method == "genelink" else "pmf_smac3_pilot.json")
    _ensure_absent(destination)
    contract = build_wu_pspf_contract(config, actual_path)
    expression = load_cogaps_expression(config["cogaps_input_h5ad"])
    identity = contract_identity(contract, config)
    if method == "genelink":
        _run_genelink(config, contract, expression, root, identity)
    else:
        _run_pmf(config, contract, expression, root, identity)
    return 0
