"""Standalone, preregistered HPO. No sealed-test labels or scores are read."""
from __future__ import annotations

import json
from pathlib import Path
import os

import numpy as np
import torch

from .contracts import HardContractError, atomic_json
from .hpo_contract import (
    HPO_SEEDS, GENELINK_GRID, HPO_SELECTION_SCHEMA, PMF_HPO_POLICY, FORMAL_HPO_SEARCH_POLICY,
    checked_pmf_hpo_policy, checked_pmf_final_policy, pmf_validation_due, pmf_plateau_stopped,
    PMF_FINAL_POLICY, verify_pmf_trial_outcome,
    contract_identity, deterministic_pmf_grid,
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
        _prior_adjacency(expression, contract, positive[labels == 1]),
        _expression_edges(expression, contract, positive),
        labels,
        _expression_edges(expression, contract, contract.development_eval_edges),
        contract.development_eval_labels,
        seed=seed,
        config=local,
        project_root=Path(__file__).resolve().parents[1],
    )
    return {"selection_AUPRC": float(auprc), "selected_epoch": int(best_epoch)}


# Each GENELink worker owns its PyTorch/NumPy RNG and loaded read-only inputs.
# Do not use a ThreadPoolExecutor: upstream GENELink resets process-global RNG.
_GENELINK_WORKER_STATE = None


def _init_genelink_worker(config_path, expected_identity):
    from .config import load_config
    global _GENELINK_WORKER_STATE
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    torch.set_num_threads(1)
    config, resolved = load_config(config_path)
    contract = build_wu_pspf_contract(config, resolved)
    expression = load_cogaps_expression(config["cogaps_input_h5ad"])
    if contract_identity(contract, config) != expected_identity:
        raise HardContractError("GENELink HPO worker input/settings changed")
    _GENELINK_WORKER_STATE = (config, contract, expression)


def _genelink_fit_worker(job):
    if _GENELINK_WORKER_STATE is None:
        raise HardContractError("uninitialized GENELink HPO worker")
    index, params, seed = job
    config, contract, expression = _GENELINK_WORKER_STATE
    result = _genelink_trial(config, contract, expression, params, seed)
    if (not np.isfinite(result["selection_AUPRC"]) or
            not 0 <= result["selection_AUPRC"] <= 1 or
            not 1 <= result["selected_epoch"] <= int(config["genelink"]["epochs"])):
        raise HardContractError("invalid GENELink HPO trial score/epoch")
    return index, seed, result


def _read_formal_shard(path, *, identity, method, index, params, seed):
    if not path.is_file():
        return None
    try:
        shard = json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError) as exc:
        raise HardContractError(f"invalid formal HPO shard: {path}") from exc
    if (shard.get("contract_identity") != identity or
            shard.get("search_policy") != FORMAL_HPO_SEARCH_POLICY or
            shard.get("method") != method or
            shard.get("candidate_index") != index or
            shard.get("parameters") != params or
            shard.get("seed") != seed):
        raise HardContractError(f"formal HPO resume identity mismatch: {path}")
    outcome = shard.get("result")
    if not isinstance(outcome, dict):
        raise HardContractError(f"missing trial result in formal HPO shard: {path}")
    try:
        score = float(outcome["selection_AUPRC"])
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        raise HardContractError(f"invalid HPO score in shard: {path}") from exc
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise HardContractError(f"nonfinite/out-of-range HPO score in shard: {path}")
    if method == "pmf_grn":
        verify_pmf_trial_outcome(outcome)
    else:
        epoch = outcome.get("selected_epoch")
        if type(epoch) is not int or not 1 <= epoch <= 20:
            raise HardContractError(f"invalid GENELink epoch in shard: {path}")
    return outcome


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


def _pmf_trial(config, data, prior, params, seed, root, *, full_budget=False):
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
    policy = checked_pmf_hpo_policy(settings)
    if type(full_budget) is not bool:
        raise HardContractError("full_budget must be explicitly Boolean")
    best = -float("inf")
    best_epoch = 0
    trace = []
    stop_reason = "max_epochs"
    screening_would_stop_epoch = None
    y = validation[heldout].ravel().astype(np.int8)
    if not np.any(y == 1) or not np.any(y == 0):
        raise HardContractError("PMF prior holdout has no positive/negative contrast")
    from .pmf_prior_metric import native_prior_aupr
    from sklearn.metrics import roc_auc_score
    auroc_at_best_auprc = None
    epochs_ran = 0
    for epoch in range(1, policy["max_epochs"] + 1):
        a = run_settings["initial_annealing_factor"] + (
            1.0 - run_settings["initial_annealing_factor"]
        ) * min(epoch - 1, run_settings["annealing_epochs"]) / run_settings["annealing_epochs"]
        loss = float(svi.step(indices, u_prior, data, a, None))
        if not np.isfinite(loss):
            raise HardContractError("PMF training loss became nonfinite")
        epochs_ran = epoch
        if pmf_validation_due(epoch):
            # Validation posterior sampling must not perturb Pyro SVI training RNG.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(10000000 + int(seed) + epoch)
                score = _posterior_a_mean(run_settings["posterior_samples"])[heldout].ravel()
            value = float(native_prior_aupr(y, score))
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise HardContractError("PMF prior AUPRC invalid")
            roc_value = float(roc_auc_score(y, score))
            if not np.isfinite(roc_value) or not 0 <= roc_value <= 1:
                raise HardContractError("PMF prior AUROC invalid")
            if value > best:
                best, best_epoch = value, epoch
                auroc_at_best_auprc = roc_value
            trace.append({"epoch": epoch, "prior_AUPRC": value,
                          "prior_AUROC": roc_value,
                          "training_loss": loss, "best_so_far": best})
            if pmf_plateau_stopped(epoch, best_epoch):
                if screening_would_stop_epoch is None:
                    screening_would_stop_epoch = epoch
                if not full_budget and epoch < policy["max_epochs"]:
                    stop_reason = "prior_AUPRC_plateau"
                    break
    if best_epoch == 0:
        raise HardContractError("PMF failed to select an HPO checkpoint")
    return {"selection_AUPRC": best, "selection_AUROC": auroc_at_best_auprc,
            "selected_epoch": best_epoch,
            "heldout_targets": int(len(heldout)), "heldout_prior_positives": int(y.sum()),
            "epochs_ran": epochs_ran, "stop_reason": stop_reason,
            "full_budget": full_budget, "screening_would_stop_epoch": screening_would_stop_epoch,
            "validation_trace": trace, "hpo_policy": policy}


def run_hpo(config_path, *, requested_workers=20, genelink_workers=23):
    from .config import load_config
    from .raw_counts import reconstruct_raw_counts, validate_raw_counts_output
    import anndata as ad
    config, actual_path = load_config(config_path)
    validate_pmf_author_settings(config.get("pmf_grn", {}))
    checked_pmf_hpo_policy(config.get("pmf_grn", {}))
    checked_pmf_final_policy(config.get("pmf_grn", {}))
    destination = selection_path(actual_path)
    if destination.exists():
        raise HardContractError(f"HPO selection already exists; refusing overwrite: {destination}")
    contract = build_wu_pspf_contract(config, actual_path)
    expression = load_cogaps_expression(config["cogaps_input_h5ad"])
    identity = contract_identity(contract, config)
    root = Path(__file__).resolve().parents[1]
    work = destination.parent / "hpo_runtime" / "formal_es_v4"
    work.mkdir(parents=True, exist_ok=True)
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
    # Durable per-fit records: interruption must never silently change the grid.
    # A resumed run accepts only shards bound to the exact frozen inputs/candidate.
    records = {}
    selected = {}
    shard_root = work / "formal_hpo_trials"
    shard_root.mkdir(exist_ok=True)
    expected_names = {f"{method}_{i:02d}_seed_{seed}.json"
                      for method, candidates in methods.items()
                      for i in range(len(candidates)) for seed in HPO_SEEDS}
    unexpected = {p.name for p in shard_root.glob("*.json")} - expected_names
    if unexpected:
        raise HardContractError(f"unexpected formal HPO trial shards: {sorted(unexpected)}")
    # Run unfinished PMF fits concurrently using the same tested Random20 worker.
    # Completed work is only reused after identity validation below.
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    from .pmf_random10 import _fit_formal as early_stop_worker, choose_workers
    shared_inputs = work / "formal_pmf_shared_inputs"
    shared_inputs.mkdir(exist_ok=True)
    counts_file, prior_file = shared_inputs / "counts.npy", shared_inputs / "prior.npy"
    if counts_file.exists():
        cached = np.load(counts_file, mmap_mode="r")
        if cached.shape != data.shape or not np.array_equal(cached, data.numpy()):
            raise HardContractError("existing formal PMF count cache differs from frozen input")
    else:
        np.save(counts_file, data.numpy(), allow_pickle=False)
    if prior_file.exists():
        cached = np.load(prior_file, mmap_mode="r")
        if cached.shape != prior.shape or not np.array_equal(cached, prior):
            raise HardContractError("existing formal PMF prior cache differs from frozen input")
    else:
        np.save(prior_file, prior, allow_pickle=False)
    # Two sequential pools prevent PMF and GENELink from competing for memory.
    # Parent is the only shard writer; completion order never controls ranking.
    pending_genelink = [(i, candidate, seed)
                       for i, candidate in enumerate(methods["genelink"])
                       for seed in HPO_SEEDS
                       if _read_formal_shard(
                           shard_root / f"genelink_{i:02d}_seed_{seed}.json",
                           identity=identity, method="genelink", index=i,
                           params=candidate, seed=seed) is None]
    pending_pmf = [(i, candidate, seed, config, shared_inputs, root)
                   for i, candidate in enumerate(methods["pmf_grn"])
                   for seed in HPO_SEEDS
                   if _read_formal_shard(
                       shard_root / f"pmf_grn_{i:02d}_seed_{seed}.json",
                       identity=identity, method="pmf_grn", index=i,
                       params=candidate, seed=seed) is None]
    if pending_genelink:
        effective_genelink_workers = choose_workers(min(genelink_workers, len(pending_genelink)))
        print(f"FORMAL_GENELINK_HPO_START fits={len(pending_genelink)} "
              f"workers={effective_genelink_workers}", flush=True)
        with ProcessPoolExecutor(
                max_workers=effective_genelink_workers, mp_context=get_context("spawn"),
                initializer=_init_genelink_worker, initargs=(str(actual_path), identity)) as pool:
            futures = {pool.submit(_genelink_fit_worker, job): job for job in pending_genelink}
            for future in as_completed(futures):
                index, candidate, seed = futures[future]
                got_index, got_seed, result = future.result()
                if (got_index, got_seed) != (index, seed):
                    raise HardContractError("parallel GENELink HPO result identity mismatch")
                atomic_json({"contract_identity": identity, "search_policy": FORMAL_HPO_SEARCH_POLICY,
                             "method": "genelink", "candidate_index": index,
                             "parameters": candidate, "seed": seed, "result": result},
                            shard_root / f"genelink_{index:02d}_seed_{seed}.json")
                print(f"FORMAL_GENELINK_HPO_FIT config={index} seed={seed}", flush=True)
    if pending_pmf:
        effective_pmf_workers = choose_workers(min(requested_workers, len(pending_pmf)))
        print(f"FORMAL_PMF_HPO_START fits={len(pending_pmf)} "
              f"workers={effective_pmf_workers}", flush=True)
        with ProcessPoolExecutor(max_workers=effective_pmf_workers,
                                 mp_context=get_context("spawn")) as pool:
            futures = {pool.submit(early_stop_worker, job): (job[0], job[1], job[2])
                       for job in pending_pmf}
            for future in as_completed(futures):
                index, candidate, seed = futures[future]
                got_index, got_seed, result = future.result()
                if got_index != index or got_seed != seed:
                    raise HardContractError("parallel PMF HPO result identity mismatch")
                atomic_json({"contract_identity": identity, "search_policy": FORMAL_HPO_SEARCH_POLICY,
                             "method": "pmf_grn", "candidate_index": index, "parameters": candidate,
                             "seed": seed, "result": result},
                            shard_root / f"pmf_grn_{index:02d}_seed_{seed}.json")
                print(f"FORMAL_PMF_HPO_FIT config={index} seed={seed}", flush=True)
    for method, candidates in methods.items():
        trials = []
        for idx, candidate in enumerate(candidates):
            outcomes = []
            for seed in HPO_SEEDS:
                trial_path = shard_root / f"{method}_{idx:02d}_seed_{seed}.json"
                result = _read_formal_shard(
                    trial_path, identity=identity, method=method, index=idx,
                    params=candidate, seed=seed)
                if result is None:
                    raise HardContractError(f"missing formal HPO trial: {trial_path}")
                outcomes.append({"seed": seed, **result})
                print(f"HPO_TRIAL method={method} index={idx} seed={seed} AUPRC={result['selection_AUPRC']}", flush=True)
            trials.append({"candidate_index": idx, "parameters": candidate, "per_seed": outcomes,
                           "mean_selection_AUPRC": float(np.mean([x["selection_AUPRC"] for x in outcomes]))})
        records[method] = trials
        selected[method] = max(trials, key=lambda t: t["mean_selection_AUPRC"])["parameters"]
    artifact = {"schema": HPO_SELECTION_SCHEMA, "contract_identity": identity,
                "search_policy": FORMAL_HPO_SEARCH_POLICY,
                "complete": True, "total_fits": sum(len(t["per_seed"]) for rows in records.values() for t in rows),
                "pmf_hpo_policy": dict(PMF_HPO_POLICY),
                "pmf_final_policy": dict(PMF_FINAL_POLICY),
                "hpo_seeds": list(HPO_SEEDS), "selected": selected, "trials": records,
                "selection_criteria": {"genelink": "TRRUST development AUPRC",
                                       "pmf_grn": "held-out target-row CollecTRI prior AUPRC"},
                "sealed_test_used": False, "grnboost2_external_hpo": False}
    verify_selection(artifact, identity)
    atomic_json(artifact, destination)
    print("HPO_SELECTION_COMPLETE " + str(destination))
    return 0
