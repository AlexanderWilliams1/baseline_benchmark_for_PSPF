"""PMF workers for formal early-stopping HPO and a separate Random20 diagnostic.

The explicit --pmf-random20 diagnostic evaluates twenty unique expanded-grid
configurations across the three HPO seeds with full 4,000-epoch fits and never
produces a formal selection artifact. Formal --hpo imports _fit_formal here;
that worker uses the independently specified formal early-stopping policy.
"""
from __future__ import annotations

import json
import os
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from .contracts import HardContractError, atomic_json
from .hpo_contract import (
    HPO_SEEDS, PMF_A_STDS, PMF_U_STDS, PMF_ANNEAL,
    validate_pmf_author_settings, checked_pmf_hpo_policy, contract_identity,
)

DEFAULT_WORKERS = 10
SEARCH_SEED = 20261021
TRIALS = 20
EPOCHS = 4000
MEMORY_PER_WORKER_BYTES = 2 * 1024**3
RANDOM_U_STDS = (2.0, 5.0, 10.0, 20.0)
RANDOM_ANNEAL = (1.0, 10.0, 20.0)


def _cpu_limit() -> int:
    cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    for p in ("/sys/fs/cgroup/cpu.max",):
        try:
            quota, period = Path(p).read_text().split()[:2]
            if quota != "max":
                cpu = min(cpu, max(1, int(quota) // int(period)))
        except (OSError, ValueError, ZeroDivisionError):
            pass
    return max(1, cpu)


def _memory_limit() -> int:
    available = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError, IndexError):
        pass
    try:
        limit_text = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if limit_text != "max":
            cap = int(limit_text)
            current = int(Path("/sys/fs/cgroup/memory.current").read_text())
            room = max(0, cap - current)
            available = min(available, room) if available is not None else room
    except (OSError, ValueError):
        pass
    return available if available is not None else MEMORY_PER_WORKER_BYTES


def choose_workers(requested: int, *, cpu: int | None = None, available_bytes: int | None = None) -> int:
    if type(requested) is not int or requested < 1:
        raise HardContractError("requested parallel workers must be a positive integer")
    cpus = _cpu_limit() if cpu is None else cpu
    memory = _memory_limit() if available_bytes is None else available_bytes
    if type(cpus) is not int or cpus < 1 or type(memory) is not int or memory < 0:
        raise HardContractError("invalid CPU/memory capacity for parallel workers")
    # Two GiB per worker is a conservative scheduler heuristic, not an
    # empirical bound on peak resident memory.
    if memory < MEMORY_PER_WORKER_BYTES:
        raise HardContractError("insufficient available memory for even one isolated worker")
    return min(requested, cpus, memory // MEMORY_PER_WORKER_BYTES)


def sample_unique(seed: int = SEARCH_SEED) -> list[dict[str, float]]:
    import numpy as np
    grid = [{"prior_std_logit_A": float(a), "prior_std_log_U": float(u),
             "initial_annealing_factor": float(t)}
            for a in PMF_A_STDS for u in RANDOM_U_STDS for t in RANDOM_ANNEAL]
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(grid), size=TRIALS, replace=False)
    return [grid[int(i)] for i in indices]


def _fit(job):
    # Spawned workers, each owns its own Pyro ParamStore and single CPU thread.
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    import numpy as np
    import torch
    from .hpo_runner import _pmf_trial
    torch.set_num_threads(1)
    index, params, seed, config, input_root, project_root = job
    data = torch.as_tensor(np.load(input_root / "counts.npy", mmap_mode="r").copy())
    prior = np.load(input_root / "prior.npy", mmap_mode="r").copy()
    result = _pmf_trial(config, data, prior, params, seed, project_root, full_budget=True)
    if result["epochs_ran"] != EPOCHS or result.get("stop_reason") != "max_epochs":
        raise HardContractError("random PMF objective terminated before 4000 epochs")
    value = float(result["selection_AUPRC"])
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise HardContractError("random PMF prior AUPRC is not finite in [0,1]")
    roc = float(result["selection_AUROC"])
    if not np.isfinite(roc) or not 0 <= roc <= 1:
        raise HardContractError("random PMF prior AUROC is not finite in [0,1]")
    return index, seed, result


def _fit_formal(job):
    """Formal early-stopping worker; historical full-budget diagnostic is untouched."""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    import numpy as np
    import torch
    from .hpo_runner import _pmf_trial
    from .hpo_contract import verify_pmf_trial_outcome
    torch.set_num_threads(1)
    index, params, seed, config, input_root, project_root = job
    data = torch.as_tensor(np.load(input_root / "counts.npy", mmap_mode="r").copy())
    prior = np.load(input_root / "prior.npy", mmap_mode="r").copy()
    result = _pmf_trial(config, data, prior, params, seed, project_root, full_budget=False)
    verify_pmf_trial_outcome(result)
    return index, seed, result


def _result_path(root, idx, seed):
    return root / "trials" / f"config_{idx:02d}_seed_{seed}.json"


def summarize(rows):
    import numpy as np
    trials = []
    for idx, item in enumerate(rows):
        outcomes = item["per_seed"]
        if [o["seed"] for o in outcomes] != list(HPO_SEEDS):
            raise HardContractError("all configurations must have frozen seeds 17,42,101")
        scores = [float(o["selection_AUPRC"]) for o in outcomes]
        if any(not np.isfinite(x) or not 0 <= x <= 1 for x in scores):
            raise HardContractError("invalid prior AUPRC in random HPO")
        roc_scores = [float(o["selection_AUROC"]) for o in outcomes]
        if any(not np.isfinite(x) or not 0 <= x <= 1 for x in roc_scores):
            raise HardContractError("invalid prior AUROC in random HPO")
        trials.append({**item, "candidate_index": idx,
                       "mean_selection_AUPRC": float(np.mean(scores)),
                       "sd_selection_AUPRC": float(np.std(scores, ddof=1)),
                       "mean_selection_AUROC": float(np.mean(roc_scores)),
                       "sd_selection_AUROC": float(np.std(roc_scores, ddof=1))})
    winner = sorted(trials, key=lambda x: (-x["mean_selection_AUPRC"], x["candidate_index"]))[0]
    return trials, winner


def run_random10(config_path, *, requested_workers: int = DEFAULT_WORKERS):
    import numpy as np
    from .config import load_config, output_dir
    from .pspf_bridge import build_wu_pspf_contract
    from .wu_expression import load_cogaps_expression
    from .hpo_pilot import _pmf_data

    config, path = load_config(config_path)
    validate_pmf_author_settings(config.get("pmf_grn", {}))
    checked_pmf_hpo_policy(config.get("pmf_grn", {}))
    if config["pmf_grn"]["hpo_epochs"] != EPOCHS:
        raise HardContractError("random20 must use full 4000-epoch budget")
    root = output_dir(config, path) / "pmf_random20_expanded_full4000"
    if root.exists():
        raise HardContractError(f"Refusing to overwrite prior random10 experiment: {root}")
    candidates = sample_unique()
    if len({tuple(sorted(c.items())) for c in candidates}) != TRIALS:
        raise HardContractError("random20 sampled duplicate configurations")
    identity_contract = build_wu_pspf_contract(config, path)
    identity = contract_identity(identity_contract, config)
    expression = load_cogaps_expression(config["cogaps_input_h5ad"])
    root.mkdir(parents=True)
    data, prior = _pmf_data(config, identity_contract, expression, root)
    inputs = root / "shared_inputs"
    inputs.mkdir()
    np.save(inputs / "counts.npy", data.numpy(), allow_pickle=False)
    np.save(inputs / "prior.npy", np.asarray(prior), allow_pickle=False)
    workers = choose_workers(requested_workers)
    record = {"schema": "diagnostic-pmf-random20-expanded-full4000-v1",
              "formal_selection_authorized": False,
              "sealed_test_used_for_selection": False,
              "search_seed": SEARCH_SEED, "hpo_seeds": list(HPO_SEEDS),
              "search_space": {"prior_std_logit_A": list(PMF_A_STDS),
                               "prior_std_log_U": list(RANDOM_U_STDS),
                               "initial_annealing_factor": list(RANDOM_ANNEAL)},
              "requested_workers": requested_workers, "effective_workers": workers,
              "contract_identity": identity, "complete": False,
              "candidate_configs": candidates, "trials": []}
    atomic_json(record, root / "report.json")
    jobs = [(idx, candidate, seed, config, inputs, Path(__file__).resolve().parents[1])
            for idx, candidate in enumerate(candidates) for seed in HPO_SEEDS]
    (root / "trials").mkdir()
    print(f"RANDOM20_STARTED configurations={TRIALS} fits={len(jobs)} workers={workers}", flush=True)
    results = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        futures = {pool.submit(_fit, task): (task[0], task[2]) for task in jobs}
        for future in as_completed(futures):
            idx, seed = futures[future]
            ri, rs, output = future.result()
            if (ri, rs) != (idx, seed) or (idx, seed) in results:
                raise HardContractError("random20 result identity mismatch")
            results[idx, seed] = output
            atomic_json({"candidate_index": idx, "parameters": candidates[idx],
                         "seed": seed, "result": output}, _result_path(root, idx, seed))
            print(f"RANDOM20_FIT config={idx} seed={seed} "
                  f"AUPRC={output['selection_AUPRC']:.8g} AUROC={output['selection_AUROC']:.8g} done={len(results)}/{TRIALS * len(HPO_SEEDS)}", flush=True)
    if len(results) != TRIALS * len(HPO_SEEDS):
        raise HardContractError("random20 missing fits")
    items = [{"parameters": candidate, "per_seed": [
              {"seed": seed, **results[idx, seed]} for seed in HPO_SEEDS]}
             for idx, candidate in enumerate(candidates)]
    trials, winner = summarize(items)
    record.update({"trials": trials, "selected_descriptive": winner["parameters"],
                   "best_mean_prior_AUPRC": winner["mean_selection_AUPRC"],
                   "completed_fits": len(results), "complete": True})
    atomic_json(record, root / "report.json")
    print(f"RANDOM20_COMPLETE {root / 'report.json'}", flush=True)
    return 0
