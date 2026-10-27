"""Method-compatible PMF-GRN selection using the unmodified official Gaussian3M.

Uses the official Pyro SVI/Trace_ELBO from the existing adapter. Implements
only the external trainer's importance-weighted marginal-likelihood checkpoint
criterion, whose original implementation is nested in training/train.py and
has no reusable public API. This is an adapter, not a new generative model.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import pyro
import torch
from pyro.infer import Trace_ELBO

from ..contracts import HardContractError
from ..hpo_contract import checked_pmf_final_policy, pmf_final_plateau_stopped
from .pmf_grn_adapter import _make_svi, _posterior_a_mean


def marginal_log_likelihood(model: Any, indices: torch.Tensor,
                            u_prior: torch.Tensor, data: torch.Tensor,
                            samples: int = 100) -> float:
    """Importance-weighted log p(W), paralleling upstream training/train.py.

    Upstream computes log-mean-exp of log-observation + log-prior - log-guide;
    we use the same estimator on the single full-dataset batch.
    """
    if samples <= 0:
        raise HardContractError("marginal likelihood samples must be positive")
    elbos = []
    with torch.no_grad():
        for _ in range(samples):
            m, g = Trace_ELBO()._get_trace(
                model.model, model.guide, (indices, u_prior, data, 1.0, None), {}
            )
            log_obs = 0
            log_prior = 0
            log_posterior = 0
            for key, site in m.nodes.items():
                if site["type"] == "sample":
                    value = float(site["log_prob_sum"].detach().cpu())
                    if key == "obs":
                        log_obs += value
                    else:
                        log_prior += value
            for site in g.nodes.values():
                if site["type"] == "sample":
                    log_posterior += float(site["log_prob_sum"].detach().cpu())
            elbos.append(log_obs + log_prior - log_posterior)
    scores = torch.tensor(elbos, dtype=torch.float64)
    result = float(torch.logsumexp(scores, dim=0) - math.log(samples))
    if not np.isfinite(result):
        raise HardContractError("nonfinite PMF marginal likelihood estimate")
    return result


def fit_final_native(data: torch.Tensor, v_prior: torch.Tensor, *, seed: int,
                     config: dict[str, Any], project_root: Any):
    """Fit the full legal prior; retain the highest marginal likelihood checkpoint."""
    opts = config.get("pmf_grn", {})
    policy = checked_pmf_final_policy(opts)
    epochs = policy["max_epochs"]
    every = policy["interval"]
    samples = policy["mll_samples"]
    svi, indices, u_prior, settings = _make_svi(
        data, v_prior, seed=seed, config=config, project_root=project_root
    )
    # Official train.py is a script with nested (not importable) MLL estimator.
    official_model = svi.model
    # poutine.scale wraps the Gaussian3M model function; use a fresh original class
    # via _make_svi's original import for the model+guide traces directly below.
    from .pmf_grn_adapter import _import_official_gaussian
    Gaussian3M = _import_official_gaussian(project_root)
    native_model = Gaussian3M(
        num_u=int(data.shape[0]), dim_u=int(v_prior.shape[1]),
        V_prior_hparams=v_prior, dataset_size=int(data.shape[0]),
        prior_mean_log_U=opts.get("prior_mean_log_U"),
        prior_std_log_U=float(opts.get("prior_std_log_U", 1)),
        guide_max_mean_log_U=opts.get("guide_max_mean_log_U"),
        guide_max_std_log_U=float(opts.get("guide_max_std_log_U", 10)),
        prior_std_logit_A=float(opts.get("prior_std_logit_A", 1)),
        prior_std_B=float(opts.get("prior_std_B", 1)),
        use_gpu=False, use_mask=False,
        min_prior_hparam=float(opts.get("min_prior_hparam", .01)),
        max_prior_hparam=float(opts.get("max_prior_hparam", .99)),
    )
    best = -float("inf")
    best_epoch = 0
    best_state = None
    trace = []
    stop_reason = "max_epochs"
    epochs_ran = 0
    for epoch in range(1, epochs + 1):
        annealing = settings["initial_annealing_factor"] + (
            1.0 - settings["initial_annealing_factor"]
        ) * min(epoch - 1, settings["annealing_epochs"]) / settings["annealing_epochs"]
        loss = float(svi.step(indices, u_prior, data, annealing, None))
        if not np.isfinite(loss):
            raise HardContractError("PMF final training loss became nonfinite")
        epochs_ran = epoch
        if epoch % every == 0:
            # MLL Monte Carlo draws must not alter the ongoing Pyro-SVI RNG stream.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(10_000_000 + int(seed) + epoch)
                value = marginal_log_likelihood(native_model, indices, u_prior, data, samples)
            if not np.isfinite(value):
                raise HardContractError("nonfinite PMF IW-MLL")
            if value > best + policy["min_delta"]:
                best, best_epoch = value, epoch
                best_state = copy.deepcopy(pyro.get_param_store().get_state())
            trace.append({"epoch": epoch, "mll": value, "training_loss": loss,
                          "best_so_far": best})
            if epoch < epochs and pmf_final_plateau_stopped(epoch, best_epoch, policy):
                stop_reason = "mll_plateau"
                break
    if best_state is None:
        raise HardContractError("no PMF marginal-likelihood-selected checkpoint")
    pyro.get_param_store().set_state(best_state)
    matrix = _posterior_a_mean(settings["posterior_samples"])
    return matrix, {"selected_epoch": best_epoch, "final_fit_epochs": epochs_ran,
                    "final_fit_seed": seed, "selection_metric": "IW_marginal_log_likelihood",
                    "best_mll": best, "mll_trace": trace, "stop_reason": stop_reason,
                    "early_stop_triggered": stop_reason == "mll_plateau",
                    "stopping_policy": policy, "mll_rng_policy": "torch-fork-rng-seed-plus-epoch-v1",
                    "method": "official Gaussian3M/Pyro-SVI plus upstream MLL criterion"}
