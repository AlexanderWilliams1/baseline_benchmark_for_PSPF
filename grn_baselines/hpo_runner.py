"""Standalone, preregistered HPO. No sealed-test labels or scores are read."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .contracts import HardContractError, atomic_json
from .hpo_contract import (
    HPO_SEEDS, GENELINK_GRID, contract_identity, deterministic_pmf_grid,
    prior_row_holdout, selection_path, verify_selection, validate_pmf_author_settings,
)
from .pspf_bridge import build_wu_pspf_contract
from .wu_expression import load_cogaps_expression


def _genelink_trial(config, contract, expression, params, seed):
    from .methods.genelink_adapter import (
        _features, _prior_adjacency, _expression_edges, _training_set, _fit_select_epoch,
    )
    local = {**config, "genelink": {**config.get("genelink", {}), **params}}
    positive, labels, _ = _training_set(
        contract, contract.split.train, contract.development_prior, seed, local
    )
    best_epoch, auprc, _ = _fit_select_epoch(
        _features(expression),
        _prior_adjacency(expression, contract, contract.development_prior),
        _expression_edges(expression, contract, positive),
        labels,
        _expression_edges(expression, contract, contract.development_eval_edges),
        contract.development_eval_labels,
        seed=seed,
        config=local,
        project_root=Path(__file__).resolve().parents[1],
    )
    return {"selection_AUPRC": float(auprc), "selected_epoch": int(best_epoch)}


def _pmf_prior_matrix(expression, contract):
    from .methods.pmf_grn_adapter import _edge_scores
    genes = {gene: i for i, gene in enumerate(expression.genes)}
    tf_ids = [contract.gene_index.genes[int(i)] for i in contract.gene_index.tf_ids]
    tf_index = {gene: i for i, gene in enumerate(tf_ids)}
    matrix = np.zeros((len(genes), len(tf_ids)), dtype=np.float32)
    for source, target in contract.development_prior.pairs.tolist():
        s = contract.gene_index.genes[int(source)]
        t = contract.gene_index.genes[int(target)]
        if s not in tf_index or t not in genes:
            raise HardContractError("PMF HPO prior is not aligned with frozen TF/gene universe")
        matrix[genes[t], tf_index[s]] = 1
    return matrix


def _pmf_trial(config, data, prior, params, seed, root):
    from .methods.pmf_grn_adapter import _make_svi, _posterior_a_mean
    # The upstream split_prior.py holds out full target rows, not individual edges.
    train, heldout, validation = prior_row_holdout(prior, seed=seed)
    if not len(heldout):
        raise HardContractError("PMF prior-row holdout is empty")
    local = {**config, "pmf_grn": {**config.get("pmf_grn", {}), **params}}
    settings = local["pmf_grn"]
    svi, indices, u_prior, run_settings = _make_svi(
        data, torch.as_tensor(train), seed=seed, config=local, project_root=root
    )
    best = -float("inf")
    best_epoch = 0
    epochs = int(settings.get("hpo_epochs", settings.get("epochs", 1000)))
    every = int(settings.get("hpo_val_after", 10))
    if epochs <= 0 or every <= 0:
        raise HardContractError("PMF HPO epoch/validation schedule invalid")
    y = validation[heldout].ravel().astype(np.int8)
    if not np.any(y == 1) or not np.any(y == 0):
        raise HardContractError("PMF prior holdout has no positive/negative contrast")
    from .pmf_prior_metric import native_prior_aupr
    for epoch in range(1, epochs + 1):
        a = run_settings["initial_annealing_factor"] + (
            1.0 - run_settings["initial_annealing_factor"]
        ) * min(epoch - 1, run_settings["annealing_epochs"]) / run_settings["annealing_epochs"]
        svi.step(indices, u_prior, data, a, None)
        if (epoch <= 100 and epoch % every == 0) or epoch % 100 == 0 or epoch == epochs:
            score = _posterior_a_mean(run_settings["posterior_samples"])[heldout].ravel()
            value = native_prior_aupr(y, score)
            if not np.isfinite(value):
                raise HardContractError("PMF prior-validation AUPRC is not finite")
            if value > best:
                best, best_epoch = value, epoch
    return {"selection_AUPRC": best, "selected_epoch": best_epoch,
            "heldout_targets": int(len(heldout)), "heldout_prior_positives": int(y.sum())}


def run_hpo(config_path):
    from .config import load_config
    from .raw_counts import reconstruct_raw_counts, validate_raw_counts_output
    import anndata as ad
    config, actual_path = load_config(config_path)
    validate_pmf_author_settings(config.get("pmf_grn", {}))
    destination = selection_path(actual_path)
    if destination.exists():
        raise HardContractError(f"HPO selection already exists; refusing overwrite: {destination}")
    contract = build_wu_pspf_contract(config, actual_path)
    expression = load_cogaps_expression(config["cogaps_input_h5ad"])
    identity = contract_identity(contract, config)
    root = Path(__file__).resolve().parents[1]
    work = destination.parent / "hpo_runtime"
    work.mkdir(exist_ok=True)
    raw_file = work / "wu_pmf_counts.h5ad"
    if not raw_file.exists():
        reconstruct_raw_counts(config, expression, raw_file, work / "pmf_raw_qc.json")
    else:
        validate_raw_counts_output(raw_file, expression)
    raw = ad.read_h5ad(raw_file)
    if list(raw.obs_names.astype(str)) != list(expression.cells) or list(raw.var_names.astype(str)) != list(expression.genes):
        raise HardContractError("PMF raw counts do not align to the frozen CoGAPS axes")
    counts = raw.X.toarray() if hasattr(raw.X, "toarray") else np.asarray(raw.X)
    data = torch.as_tensor(np.asarray(counts, dtype=np.float32))
    prior = _pmf_prior_matrix(expression, contract)
    methods = {
        "genelink": list(GENELINK_GRID),
        "pmf_grn": list(deterministic_pmf_grid()),
    }
    records = {}
    selected = {}
    for method, candidates in methods.items():
        trials = []
        for idx, candidate in enumerate(candidates):
            outcomes = []
            for seed in HPO_SEEDS:
                if method == "genelink":
                    result = _genelink_trial(config, contract, expression, candidate, seed)
                else:
                    result = _pmf_trial(config, data, prior, candidate, seed, root)
                outcomes.append({"seed": seed, **result})
                print(f"HPO_TRIAL method={method} index={idx} seed={seed} AUPRC={result['selection_AUPRC']}", flush=True)
            trials.append({"candidate_index": idx, "parameters": candidate, "per_seed": outcomes,
                           "mean_selection_AUPRC": float(np.mean([x["selection_AUPRC"] for x in outcomes]))})
        records[method] = trials
        # Deterministic tie breaker: earliest candidate in the frozen grid.
        selected[method] = max(trials, key=lambda t: t["mean_selection_AUPRC"])["parameters"]
    artifact = {"schema": "original-method-hpo-v1", "contract_identity": identity,
                "hpo_seeds": list(HPO_SEEDS), "selected": selected, "trials": records,
                "selection_criteria": {"genelink": "TRRUST development AUPRC",
                                       "pmf_grn": "held-out target-row CollecTRI prior AUPRC"},
                "sealed_test_used": False, "grnboost2_external_hpo": False}
    verify_selection(artifact, identity)
    atomic_json(artifact, destination)
    print("HPO_SELECTION_COMPLETE " + str(destination))
    return 0
