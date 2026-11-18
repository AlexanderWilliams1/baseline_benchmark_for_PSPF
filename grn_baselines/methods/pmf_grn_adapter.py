"""Official PMF-GRN Gaussian3M adapter with fixed protocol stages."""

from __future__ import annotations

import copy
import importlib
import sys
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import pyro
import torch

from ..contracts import HardContractError, atomic_json, require_file, sha256_file
from ..evaluation.common_evaluator import evaluate_edges
from ..pspf_bridge import WuPSPFContract
from ..raw_counts import reconstruct_raw_counts, validate_raw_counts_output
from ..reporting import write_method_seed_result
from ..wu_expression import CogapsExpression


def _import_official_gaussian(project_root: Path):
    upstream = project_root / "third_party" / "pmf_grn"
    source = upstream / "modules" / "pmf.py"
    if not source.is_file():
        raise HardContractError(f"official PMF-GRN source is absent: {source}")
    upstream_text = str(upstream)
    if upstream_text not in sys.path:
        sys.path.insert(0, upstream_text)
    module = importlib.import_module("modules.pmf")
    return module.Gaussian3M


def _write_h5ad(dataset: ad.AnnData, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    dataset.write_h5ad(temporary, compression="gzip")
    temporary.replace(path)


def build_gene_tf_prior(
    expression: CogapsExpression,
    contract: WuPSPFContract,
    stage_prior: Any,
    path: str | Path,
) -> dict[str, Any]:
    expression_gene_to_index = {gene: index for index, gene in enumerate(expression.genes)}
    frozen_tfs = [contract.gene_index.genes[int(value)] for value in contract.gene_index.tf_ids]
    tf_to_index = {gene: index for index, gene in enumerate(frozen_tfs)}
    matrix = np.zeros((len(expression.genes), len(frozen_tfs)), dtype=np.float32)
    for source, target in stage_prior.pairs.tolist():
        source_name = contract.gene_index.genes[int(source)]
        target_name = contract.gene_index.genes[int(target)]
        if source_name not in tf_to_index or target_name not in expression_gene_to_index:
            raise HardContractError("stage prior endpoint is absent from the PMF expression/TF universe")
        matrix[expression_gene_to_index[target_name], tf_to_index[source_name]] = 1.0
    if not np.array_equal(matrix, matrix.astype(bool).astype(np.float32)):
        raise HardContractError("PMF prior is not binary")
    dataset = ad.AnnData(
        X=matrix,
        obs=pd.DataFrame(index=pd.Index(expression.genes, name="target")),
        var=pd.DataFrame(index=pd.Index(frozen_tfs, name="TF")),
    )
    dataset.uns["prior_semantics"] = "visible stage-sanitized CollecTRI prior; binary target x TF matrix"
    destination = Path(path)
    if destination.is_file():
        existing = ad.read_h5ad(destination)
        if list(existing.obs_names.astype(str)) != list(dataset.obs_names.astype(str)) or list(existing.var_names.astype(str)) != list(dataset.var_names.astype(str)):
            raise HardContractError(f"existing PMF prior axes differ from the requested stage prior: {destination}")
        existing_values = np.asarray(existing.X, dtype=np.float32)
        if not np.array_equal(existing_values, matrix):
            raise HardContractError(f"existing PMF prior values differ from the requested stage prior: {destination}")
    else:
        _write_h5ad(dataset, destination)
    return {
        "path": str(destination),
        "sha256": sha256_file(destination),
        "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
        "n_visible_prior_edges": int(matrix.sum()),
        "stage": "development" if stage_prior is contract.development_prior else "final",
        "binary": True,
    }


def _posterior_a_mean(n_samples: int) -> np.ndarray:
    store = pyro.get_param_store()
    if "A_means" not in store or "A_stds" not in store:
        raise HardContractError("official PMF-GRN Gaussian3M did not expose posterior A parameters")
    means = store["A_means"].detach().cpu()
    stds = store["A_stds"].detach().cpu()
    samples = torch.sigmoid(torch.distributions.Normal(means, stds).sample((int(n_samples),)))
    return torch.mean(samples, dim=0).numpy()


def _edge_scores(
    matrix: np.ndarray,
    expression: CogapsExpression,
    contract: WuPSPFContract,
    edges: np.ndarray,
) -> np.ndarray:
    genes = {gene: index for index, gene in enumerate(expression.genes)}
    tfs = {contract.gene_index.genes[int(value)]: index for index, value in enumerate(contract.gene_index.tf_ids)}
    result = []
    for source, target in np.asarray(edges, dtype=np.int64).tolist():
        source_name = contract.gene_index.genes[int(source)]
        target_name = contract.gene_index.genes[int(target)]
        result.append(float(matrix[genes[target_name], tfs[source_name]]))
    return np.asarray(result, dtype=np.float64)


def update_early_stopping_state(
    state: dict[str, Any],
    *,
    epoch: int,
    current_auprc: float,
    patience: int,
) -> tuple[dict[str, Any], bool]:
    """Update development selection state and return whether training should stop."""
    value = float(current_auprc)
    if not np.isfinite(value):
        raise HardContractError("development AUPRC must be finite")
    if int(patience) < 0:
        raise HardContractError("early stopping patience must be non-negative")
    updated = dict(state)
    if value > float(updated.get("best_auprc", -np.inf)):
        updated["best_auprc"] = value
        updated["best_epoch"] = int(epoch)
        updated["epochs_without_improvement"] = 0
        improved = True
    else:
        updated["epochs_without_improvement"] = int(updated.get("epochs_without_improvement", 0)) + 1
        improved = False
    updated["last_epoch"] = int(epoch)
    updated["last_auprc"] = value
    updated["last_improved"] = improved
    should_stop = int(patience) > 0 and int(updated["epochs_without_improvement"]) >= int(patience)
    return updated, should_stop


def _make_svi(
    data: torch.Tensor,
    v_prior: torch.Tensor,
    *,
    seed: int,
    config: dict[str, Any],
    project_root: Path,
) -> tuple[Any, torch.Tensor, torch.Tensor, dict[str, Any]]:
    settings = config.get("pmf_grn", {})
    pyro.clear_param_store()
    pyro.set_rng_seed(int(seed))
    torch.manual_seed(int(seed))
    Gaussian3M = _import_official_gaussian(project_root)
    u_prior = torch.zeros((data.shape[0], v_prior.shape[1]), dtype=torch.float32)
    model = Gaussian3M(
        num_u=int(data.shape[0]),
        dim_u=int(v_prior.shape[1]),
        V_prior_hparams=v_prior,
        dataset_size=int(data.shape[0]),
        prior_mean_log_U=settings.get("prior_mean_log_U", None),
        prior_std_log_U=float(settings.get("prior_std_log_U", 1.0)),
        guide_max_mean_log_U=settings.get("guide_max_mean_log_U", None),
        guide_max_std_log_U=float(settings.get("guide_max_std_log_U", 10.0)),
        prior_std_logit_A=float(settings.get("prior_std_logit_A", 1.0)),
        prior_std_B=float(settings.get("prior_std_B", 1.0)),
        use_gpu=False,
        use_mask=False,
        min_prior_hparam=float(settings.get("min_prior_hparam", 0.01)),
        max_prior_hparam=float(settings.get("max_prior_hparam", 0.99)),
    )
    clipping = {}
    if float(settings.get("clip_norm", -1)) > 0:
        clipping["clip_norm"] = float(settings["clip_norm"])
    optimizer = pyro.optim.ExponentialLR(
        {
            "optimizer": torch.optim.Adam,
            "optim_args": {
                "lr": float(settings.get("learning_rate", 0.001)),
                "betas": (float(settings.get("beta1", 0.9)), float(settings.get("beta2", 0.99))),
            },
            "gamma": float(settings.get("lr_decay_rate", 1.0)),
        },
        clip_args=clipping,
    )
    scale = 1.0 / (data.shape[0] * data.shape[1])
    svi = pyro.infer.SVI(
        pyro.poutine.scale(model.model, scale=scale),
        pyro.poutine.scale(model.guide, scale=scale),
        optimizer,
        loss=pyro.infer.Trace_ELBO(),
    )
    settings_for_run = {
        "posterior_samples": int(settings.get("posterior_samples", 20)),
        "initial_annealing_factor": float(settings.get("initial_annealing_factor", 1.0)),
        "annealing_epochs": max(1, int(settings.get("annealing_epochs", 1))),
    }
    if settings_for_run["posterior_samples"] <= 0:
        raise HardContractError("pmf_grn.posterior_samples must be positive")
    return svi, torch.arange(data.shape[0]), u_prior, settings_for_run


def _copy_param_store_state() -> dict[str, Any]:
    return copy.deepcopy(pyro.get_param_store().get_state())


def _fit_select_epoch(
    data: torch.Tensor,
    v_prior: torch.Tensor,
    eval_edges: np.ndarray,
    eval_labels: np.ndarray,
    expression: CogapsExpression,
    contract: WuPSPFContract,
    *,
    seed: int,
    config: dict[str, Any],
    project_root: Path,
) -> tuple[int, float, dict[str, Any]]:
    """Train on development data and select one epoch by development AUPRC."""
    settings = config.get("pmf_grn", {})
    epochs = int(settings.get("epochs", 1000))
    if epochs <= 0:
        raise HardContractError("pmf_grn.epochs must be positive")
    patience = int(settings.get("early_stop_patience", 0))
    svi, indices, u_prior, run_settings = _make_svi(
        data, v_prior, seed=seed, config=config, project_root=project_root
    )
    state: dict[str, Any] = {
        "best_auprc": -np.inf,
        "best_epoch": 0,
        "epochs_without_improvement": 0,
    }
    best_param_state: dict[str, Any] | None = None
    for epoch in range(1, epochs + 1):
        annealing = run_settings["initial_annealing_factor"] + (1.0 - run_settings["initial_annealing_factor"]) * min(
            epoch - 1, run_settings["annealing_epochs"]
        ) / run_settings["annealing_epochs"]
        svi.step(indices, u_prior, data, annealing, None)
        matrix = _posterior_a_mean(run_settings["posterior_samples"])
        scores = _edge_scores(matrix, expression, contract, eval_edges)
        metrics = evaluate_edges(
            eval_labels,
            scores,
            model_name="PMF-GRN",
            split_name="development",
            precision_k=int(contract.formal_config["inference"]["precision_k"]),
        )
        state, should_stop = update_early_stopping_state(
            state,
            epoch=epoch,
            current_auprc=float(metrics["AUPRC"]),
            patience=patience,
        )
        if bool(state["last_improved"]):
            best_param_state = _copy_param_store_state()
        if should_stop:
            break
    if best_param_state is None or int(state["best_epoch"]) <= 0:
        raise HardContractError("PMF-GRN did not produce a selected development epoch")
    pyro.get_param_store().set_state(best_param_state)
    _posterior_a_mean(run_settings["posterior_samples"])
    selection_audit = {
        "run_seed": int(seed),
        "selected_epoch": int(state["best_epoch"]),
        "best_development_AUPRC": float(state["best_auprc"]),
        "development_epochs_ran": int(state["last_epoch"]),
        "early_stop_patience": patience,
        "early_stop_triggered": bool(state["last_epoch"] < epochs),
        "selected_state_restored": True,
    }
    return int(state["best_epoch"]), float(state["best_auprc"]), selection_audit


def _fit_fixed_epochs(
    data: torch.Tensor,
    v_prior: torch.Tensor,
    *,
    seed: int,
    epochs: int,
    config: dict[str, Any],
    project_root: Path,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train a fresh final model for exactly the selected epoch count."""
    fixed_epochs = int(epochs)
    if fixed_epochs <= 0:
        raise HardContractError("final PMF-GRN epoch count must be positive")
    svi, indices, u_prior, run_settings = _make_svi(
        data, v_prior, seed=seed, config=config, project_root=project_root
    )
    for epoch in range(1, fixed_epochs + 1):
        annealing = run_settings["initial_annealing_factor"] + (1.0 - run_settings["initial_annealing_factor"]) * min(
            epoch - 1, run_settings["annealing_epochs"]
        ) / run_settings["annealing_epochs"]
        svi.step(indices, u_prior, data, annealing, None)
    matrix = _posterior_a_mean(run_settings["posterior_samples"])
    return matrix, {"final_fit_epochs": fixed_epochs, "final_fit_seed": int(seed)}


def run_pmf_grn_seed(
    config: dict[str, Any],
    contract: WuPSPFContract,
    expression: CogapsExpression,
    seed: int,
    output_root: str | Path,
) -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[2]
    runtime_root = Path(output_root) / "runtime" / "pmf_inputs"
    raw_path = runtime_root / "pmf_raw_counts.h5ad"
    qc_path = runtime_root / "pmf_raw_count_qc.json"
    if not raw_path.is_file():
        reconstruct_raw_counts(config, expression, raw_path, qc_path)
    else:
        validate_raw_counts_output(raw_path, expression)
    development_prior_path = runtime_root / "pmf_gene_tf_prior_development.h5ad"
    final_prior_path = runtime_root / "pmf_gene_tf_prior_final.h5ad"
    development_prior_audit = build_gene_tf_prior(expression, contract, contract.development_prior, development_prior_path)
    final_prior_audit = build_gene_tf_prior(expression, contract, contract.final_prior, final_prior_path)
    expression_data = ad.read_h5ad(raw_path)
    if list(expression_data.obs_names.astype(str)) != list(expression.cells) or list(expression_data.var_names.astype(str)) != list(expression.genes):
        raise HardContractError("PMF raw expression H5AD axes are not exactly the CoGAPS axes")
    if hasattr(expression_data.X, "toarray"):
        matrix = expression_data.X.toarray()
    else:
        matrix = np.asarray(expression_data.X)
    data = torch.as_tensor(np.asarray(matrix, dtype=np.float32))
    development_prior_data = ad.read_h5ad(development_prior_path)
    final_prior_data = ad.read_h5ad(final_prior_path)
    development_v_prior = torch.as_tensor(np.asarray(development_prior_data.X, dtype=np.float32))
    final_v_prior = torch.as_tensor(np.asarray(final_prior_data.X, dtype=np.float32))
    from ..hpo_contract import resolve_selected_settings
    from .pmf_native_selection import fit_final_native
    selected_settings = resolve_selected_settings(config, contract, "pmf_grn")
    method_config = {**config, "pmf_grn": selected_settings}
    final_matrix, final_fit_audit = fit_final_native(
        data, final_v_prior, seed=int(seed), config=method_config, project_root=project_root
    )
    selected_epoch = int(final_fit_audit["selected_epoch"])
    best_development_auprc = None
    selection_audit = {
        "selection_metric": "prior_row_holdout_AUPRC",
        "selected_hyperparameters": {
            key: selected_settings[key]
            for key in ("prior_std_logit_A", "prior_std_log_U", "initial_annealing_factor")
        },
        "selected_epoch": selected_epoch,
        "best_development_AUPRC": None,
    }
    test_scores = _edge_scores(final_matrix, expression, contract, contract.test_eval_edges)
    adapter_manifest = {
        "algorithm": "official PMF-GRN Gaussian3M",
        "source": "third_party/pmf_grn",
        "expression_input": "reconstructed raw UMI counts, cells x genes",
        "prior_input": {"development": development_prior_audit, "final": final_prior_audit},
        "score_semantics": "posterior A mean probability; not abs(V)",
        "run_seed": int(seed),
        "development_selection": {
            **selection_audit,
            "selected_epoch": int(selected_epoch),
            "best_development_AUPRC": "NA",
        },
        "final_refit": {
            "run_seed": int(seed),
            "selected_epoch": int(selected_epoch),
            "final_fit_epochs": int(final_fit_audit["final_fit_epochs"]),
            "final_fit_seed": int(final_fit_audit["final_fit_seed"]),
            "final_fit_uses_development_evaluation": False,
            "checkpoint_selection": final_fit_audit["selection_metric"],
            "best_mll": final_fit_audit["best_mll"],
            "stop_reason": final_fit_audit["stop_reason"],
            "early_stop_triggered": final_fit_audit["early_stop_triggered"],
            "stopping_policy": final_fit_audit["stopping_policy"],
            "mll_rng_policy": final_fit_audit["mll_rng_policy"],
            "mll_trace": final_fit_audit["mll_trace"],
        },
    }
    return write_method_seed_result(
        "pmf_grn",
        seed,
        contract,
        test_scores,
        adapter_manifest,
        output_root,
    )
