"""Official GENELink adapter with separate selection and final-fit stages."""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR

from ..contracts import HardContractError
from ..evaluation.common_evaluator import evaluate_edges
from ..negative_sampling import sample_genelink_training_edges
from ..pspf_bridge import WuPSPFContract
from ..reporting import write_method_seed_result
from ..wu_expression import CogapsExpression


def _import_official_model(project_root: Path):
    source = project_root / "third_party" / "genelink" / "Code" / "scGNN.py"
    if not source.is_file():
        raise HardContractError(f"official GENELink source is absent: {source}")
    module_name = "genelink_official_scgnn"
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise HardContractError(f"could not load official GENELink module: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.GENELink


def _seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def _features(expression: CogapsExpression) -> torch.Tensor:
    dense = expression.X_gene_cell.toarray().astype(np.float32, copy=False)
    centered = dense.T - dense.T.mean(axis=0, keepdims=True)
    scale = dense.T.std(axis=0, keepdims=True)
    scale[scale == 0] = 1.0
    return torch.as_tensor((centered / scale).T, dtype=torch.float32)


def _prior_adjacency(
    expression: CogapsExpression,
    contract: WuPSPFContract,
    prior: Any,
) -> torch.Tensor:
    gene_to_expression = {gene: index for index, gene in enumerate(expression.genes)}
    rows: list[int] = []
    cols: list[int] = []
    for source, target in (prior.pairs if hasattr(prior, "pairs") else prior).tolist():
        source_name = contract.gene_index.genes[int(source)]
        target_name = contract.gene_index.genes[int(target)]
        source_index = gene_to_expression[source_name]
        target_index = gene_to_expression[target_name]
        rows.extend([source_index, target_index])
        cols.extend([target_index, source_index])
    if not rows:
        raise HardContractError("GENELink stage has no training-positive edges for adjacency")
    values = np.ones(len(rows), dtype=np.float32)
    matrix = sp.coo_matrix((values, (rows, cols)), shape=(len(expression.genes), len(expression.genes)))
    matrix.sum_duplicates()
    indices = torch.as_tensor(np.vstack([matrix.row, matrix.col]), dtype=torch.long)
    data = torch.as_tensor(matrix.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, data, size=matrix.shape).coalesce()


def _expression_edges(expression: CogapsExpression, contract: WuPSPFContract, edges: np.ndarray) -> np.ndarray:
    lookup = {gene: index for index, gene in enumerate(expression.genes)}
    return np.asarray(
        [
            [lookup[contract.gene_index.genes[int(source)]], lookup[contract.gene_index.genes[int(target)]]]
            for source, target in np.asarray(edges, dtype=np.int64).tolist()
        ],
        dtype=np.int64,
    )


def _score(
    model: torch.nn.Module,
    feature: torch.Tensor,
    adjacency: torch.Tensor,
    edges: torch.Tensor,
    *,
    batch_size: int,
    score_seed: int = 0,
) -> np.ndarray:
    model.eval()
    values: list[np.ndarray] = []
    # Official forward uses F.dropout(training=True) even under eval().
    # Pin the inference RNG without altering the author model or outer RNG.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(int(score_seed))
        for start in range(0, len(edges), batch_size):
            logits = model(feature, adjacency, edges[start : start + batch_size])
            values.append(torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy())
    return np.concatenate(values) if values else np.empty(0, dtype=float)


def _build_model(
    feature: torch.Tensor,
    *,
    seed: int,
    config: dict[str, Any],
    project_root: Path,
) -> tuple[torch.nn.Module, Adam, StepLR, int, torch.Generator]:
    _seed_everything(seed)
    settings = config.get("genelink", {})
    hidden = list(settings.get("hidden_dim", [128, 64, 32]))
    heads = list(settings.get("num_head", [3, 3]))
    if len(hidden) != 3 or len(heads) != 2:
        raise HardContractError("GENELink hidden_dim must have 3 entries and num_head must have 2 entries")
    device = torch.device("cpu")
    GENELink = _import_official_model(project_root)
    model = GENELink(
        input_dim=int(feature.shape[1]),
        hidden1_dim=int(hidden[0]),
        hidden2_dim=int(hidden[1]),
        hidden3_dim=int(hidden[2]),
        output_dim=int(settings.get("output_dim", 16)),
        num_head1=int(heads[0]),
        num_head2=int(heads[1]),
        alpha=float(settings.get("alpha", 0.2)),
        device=device,
        type="MLP",
        reduction=str(settings.get("reduction", "concate")),
    ).to(device)
    optimizer = Adam(model.parameters(), lr=float(settings.get("learning_rate", 0.003)))
    scheduler = StepLR(optimizer, step_size=1, gamma=float(settings.get("scheduler_gamma", 0.99)))
    batch_size = int(settings.get("batch_size", 256))
    if batch_size <= 0:
        raise HardContractError("GENELink batch_size must be positive")
    return model, optimizer, scheduler, batch_size, torch.Generator().manual_seed(int(seed))


def _train_epoch(
    model: torch.nn.Module,
    optimizer: Adam,
    scheduler: StepLR,
    feature: torch.Tensor,
    adjacency: torch.Tensor,
    train_edges: np.ndarray,
    train_labels: np.ndarray,
    *,
    batch_size: int,
    generator: torch.Generator,
) -> float:
    edge_tensor = torch.as_tensor(train_edges, dtype=torch.long)
    labels = torch.as_tensor(np.column_stack([1 - train_labels, train_labels]), dtype=torch.float32)
    permutation = torch.randperm(len(edge_tensor), generator=generator)
    model.train()
    losses: list[float] = []
    for start in range(0, len(permutation), batch_size):
        selected = permutation[start : start + batch_size]
        optimizer.zero_grad()
        logits = model(feature, adjacency, edge_tensor[selected])
        probability = torch.softmax(logits, dim=1)
        loss = F.binary_cross_entropy(probability, labels[selected])
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def _fit_select_epoch(
    feature: torch.Tensor,
    adjacency: torch.Tensor,
    train_edges: np.ndarray,
    train_labels: np.ndarray,
    development_edges: np.ndarray,
    development_labels: np.ndarray,
    *,
    seed: int,
    config: dict[str, Any],
    project_root: Path,
) -> tuple[int, float, dict[str, Any]]:
    """Train the development model and select one epoch by development AUPRC."""
    settings = config.get("genelink", {})
    epochs = int(settings.get("epochs", 20))
    if epochs <= 0:
        raise HardContractError("GENELink epochs must be positive")
    model, optimizer, scheduler, batch_size, generator = _build_model(
        feature, seed=seed, config=config, project_root=project_root
    )
    development_tensor = torch.as_tensor(development_edges, dtype=torch.long)
    best_score = -np.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    for epoch in range(1, epochs + 1):
        _train_epoch(
            model,
            optimizer,
            scheduler,
            feature,
            adjacency,
            train_edges,
            train_labels,
            batch_size=batch_size,
            generator=generator,
        )
        model.eval()
        development_scores = _score(
            model, feature, adjacency, development_tensor, batch_size=batch_size, score_seed=seed
        )
        metrics = evaluate_edges(
            development_labels,
            development_scores,
            model_name="GENELink",
            split_name="development",
            precision_k=int(config.get("inference", {}).get("precision_k", 100)),
        )
        current_score = float(metrics["AUPRC"])
        if current_score > best_score:
            best_score = current_score
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    if best_state is None or best_epoch <= 0:
        raise HardContractError("GENELink did not produce a selected development epoch")
    model.load_state_dict(best_state, strict=True)
    selection_audit = {
        "run_seed": int(seed),
        "selected_epoch": int(best_epoch),
        "best_development_AUPRC": float(best_score),
        "development_epochs_ran": epochs,
        "selected_state_restored": True,
    }
    return best_epoch, best_score, selection_audit


def _fit_fixed_epochs(
    feature: torch.Tensor,
    adjacency: torch.Tensor,
    train_edges: np.ndarray,
    train_labels: np.ndarray,
    *,
    seed: int,
    epochs: int,
    config: dict[str, Any],
    project_root: Path,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Train a fresh final model for exactly the selected epoch count."""
    fixed_epochs = int(epochs)
    if fixed_epochs <= 0:
        raise HardContractError("final GENELink epoch count must be positive")
    model, optimizer, scheduler, batch_size, generator = _build_model(
        feature, seed=seed, config=config, project_root=project_root
    )
    for _ in range(fixed_epochs):
        _train_epoch(
            model,
            optimizer,
            scheduler,
            feature,
            adjacency,
            train_edges,
            train_labels,
            batch_size=batch_size,
            generator=generator,
        )
    return model, {"final_fit_epochs": fixed_epochs, "final_fit_seed": int(seed)}


def _training_set(contract: WuPSPFContract, positive_edges: np.ndarray, prior: Any, seed: int, config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    pool = contract.candidate_universe.pools["train"]
    return sample_genelink_training_edges(
        positive_edges,
        pool.unlabeled_edges,
        contract.supervision.positive_pairs,
        prior.positive_pairs,
        seed=seed,
        negative_ratio=int(config.get("genelink", {}).get("negative_ratio", 1)),
    )


def run_genelink_seed(
    config: dict[str, Any],
    contract: WuPSPFContract,
    expression: CogapsExpression,
    seed: int,
    output_root: str | Path,
) -> dict[str, Any]:
    from ..hpo_contract import resolve_selected_settings
    project_root = Path(__file__).resolve().parents[2]
    selected_settings = resolve_selected_settings(config, contract, "genelink")
    config = {**config, "genelink": selected_settings}
    feature = _features(expression)
    development_train_edges, development_train_labels, development_negative_audit = _training_set(
        contract, contract.split.train, contract.development_prior, seed, config
    )
    development_edges = _expression_edges(expression, contract, contract.development_eval_edges)
    selected_epoch, best_development_auprc, selection_audit = _fit_select_epoch(
        feature,
        _prior_adjacency(expression, contract, development_train_edges[development_train_labels == 1]),
        _expression_edges(expression, contract, development_train_edges),
        development_train_labels,
        development_edges,
        contract.development_eval_labels,
        seed=seed,
        config=config,
        project_root=project_root,
    )
    final_positive = np.concatenate([contract.split.train, contract.split.development], axis=0)
    final_train_edges, final_train_labels, final_negative_audit = _training_set(
        contract, final_positive, contract.final_prior, seed, config
    )
    final_adjacency = _prior_adjacency(expression, contract, final_train_edges[final_train_labels == 1])
    final_model, final_fit_audit = _fit_fixed_epochs(
        feature,
        final_adjacency,
        _expression_edges(expression, contract, final_train_edges),
        final_train_labels,
        seed=seed,
        epochs=selected_epoch,
        config=config,
        project_root=project_root,
    )
    if final_fit_audit["final_fit_epochs"] != selected_epoch or final_fit_audit["final_fit_seed"] != int(seed):
        raise HardContractError("GENELink final fit does not match the selected epoch and run seed")
    test_edges = _expression_edges(expression, contract, contract.test_eval_edges)
    test_scores = _score(
        final_model,
        feature,
        final_adjacency,
        torch.as_tensor(test_edges, dtype=torch.long),
        batch_size=int(config.get("genelink", {}).get("batch_size", 256)),
        score_seed=int(seed),
    )
    adapter_manifest = {
        "algorithm": "official GENELink",
        "source": "third_party/genelink",
        "source_core": "Code/scGNN.py::GENELink",
        "type": "MLP",
        "causal_flag": True,
        "hpo_selection": {"criterion": "development_AUPRC", "learning_rate": selected_settings["learning_rate"], "output_dim": selected_settings["output_dim"]},
        "feature_input": "all CoGAPS genes x cells, gene-wise StandardScaler matching upstream load_data",
        "adjacency_input": "training positive TRRUST edges, symmetric official Adj_Generate representation, no self-loops",
        "run_seed": int(seed),
        "development_selection": {
            **selection_audit,
            "selected_epoch": int(selected_epoch),
            "best_development_AUPRC": float(best_development_auprc),
        },
        "final_refit": {
            "run_seed": int(seed),
            "selected_epoch": int(selected_epoch),
            "final_fit_epochs": int(final_fit_audit["final_fit_epochs"]),
            "final_fit_seed": int(final_fit_audit["final_fit_seed"]),
            "final_fit_uses_development_evaluation": False,
        },
        "development_negative_sampling": development_negative_audit,
        "final_negative_sampling": final_negative_audit,
    }
    return write_method_seed_result(
        "genelink",
        seed,
        contract,
        test_scores,
        adapter_manifest,
        output_root,
    )

