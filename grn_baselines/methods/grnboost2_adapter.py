"""Arboreto GRNBoost2 adapter."""

from __future__ import annotations

import importlib
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..contracts import HardContractError, require_file
from ..evaluation.common_evaluator import align_named_scores
from ..reporting import write_method_seed_result
from ..wu_expression import CogapsExpression
from ..pspf_bridge import WuPSPFContract


def _import_official_arboreto(project_root: Path):
    source_root = project_root / "third_party" / "arboreto"
    if not (source_root / "arboreto" / "algo.py").is_file():
        raise HardContractError(f"official Arboreto source is absent: {source_root}")
    source_text = str(source_root)
    if source_text not in sys.path:
        sys.path.insert(0, source_text)
    module = importlib.import_module("arboreto.algo")
    return module


def patch_arboreto_dask_compatibility() -> None:
    """Provide the empty metadata partition expected by Arboreto 0.1.6."""
    core = importlib.import_module("arboreto.core")
    if getattr(core, "_baseline_empty_meta_compatibility", False):
        return
    original = core.from_delayed

    def compatible_from_delayed(values, meta=None, *args, **kwargs):
        if values:
            return original(values, meta=meta, *args, **kwargs)
        empty = core.delayed(lambda: meta.copy())()
        return original([empty], meta=meta, *args, **kwargs)

    core.from_delayed = compatible_from_delayed
    core._baseline_empty_meta_compatibility = True


def patch_arboreto_scipy_compatibility() -> None:
    """Restore the sparse-matrix array view removed from the selected SciPy release."""
    for matrix_type in (sp.spmatrix, sp.csc_matrix, sp.csr_matrix, sp.coo_matrix):
        if not hasattr(matrix_type, "A"):
            matrix_type.A = property(lambda matrix: matrix.toarray())


@contextmanager
def arboreto_include_zero_importance_output():
    """Expose all official feature importances, including explicit zero values.

    Arboreto 0.1.6's model path computes an importance for every feature, but
    its presentation helper drops values equal to zero.  The benchmark
    contract requires a score for every named evaluation edge and separately
    audits genuinely absent output.  This scoped adapter keeps the official
    regressor and feature-importance calculation unchanged while replacing
    only that output filter; the original helper is restored on exit.
    """
    core = importlib.import_module("arboreto.core")
    original = core.to_links_df

    def include_zero_importances(
        regressor_type,
        regressor_kwargs,
        trained_regressor,
        tf_matrix_gene_names,
        target_gene_name,
    ):
        if not core.is_sklearn_regressor(regressor_type):
            return original(
                regressor_type,
                regressor_kwargs,
                trained_regressor,
                tf_matrix_gene_names,
                target_gene_name,
            )
        feature_importances = core.to_feature_importances(
            regressor_type, regressor_kwargs, trained_regressor
        )
        links_df = pd.DataFrame(
            {"TF": tf_matrix_gene_names, "importance": np.asarray(feature_importances, dtype=float)}
        )
        links_df["target"] = target_gene_name
        return links_df[["TF", "target", "importance"]].sort_values(
            by="importance", ascending=False, kind="mergesort"
        )

    core.to_links_df = include_zero_importances
    try:
        yield
    finally:
        core.to_links_df = original


def read_exact_human_tf_csv(path: str | Path, column: str = "TF") -> list[str]:
    source = require_file(path, "configured human TF CSV")
    table = pd.read_csv(source, dtype=str, keep_default_na=False)
    if column not in table.columns:
        raise HardContractError(f"TF census column {column!r} is absent from {source}")
    values = table[column].astype(str).str.strip().tolist()
    if not values or any(not value for value in values) or len(values) != len(set(values)):
        raise HardContractError("configured human TF CSV must contain non-empty unique TF symbols")
    return values


def select_frozen_grnboost2_tfs(
    source_tfs: Iterable[str],
    frozen_tfs: Iterable[str],
    expression_genes: Iterable[str],
) -> tuple[list[str], dict[str, Any]]:
    source_set = {str(value).strip() for value in source_tfs}
    frozen_order = [str(value) for value in frozen_tfs]
    frozen_set = set(frozen_order)
    expression_set = {str(value) for value in expression_genes}
    selected_set = source_set & frozen_set & expression_set
    missing = sorted(frozen_set - selected_set)
    if missing:
        raise HardContractError(
            "configured human TF CSV is missing frozen PSPF TF symbols after the required intersection: "
            f"missing={missing[:10]}"
        )
    selected = [value for value in frozen_order if value in selected_set]
    audit = {
        "source_tf_count": len(source_set),
        "source_tf_in_cogaps_count": len(source_set & expression_set),
        "frozen_tf_count": len(frozen_set),
        "selected_tf_count": len(selected),
        "excluded_source_tf_count": len((source_set & expression_set) - frozen_set),
        "excluded_source_tf_examples": sorted((source_set & expression_set) - frozen_set)[:10],
        "selection_contract": "human TF source intersected with frozen PSPF TF set and CoGAPS genes",
    }
    if len(selected) != len(frozen_set) or set(selected) != frozen_set:
        raise HardContractError("GRNBoost2 regulator selection does not equal the frozen PSPF TF universe")
    return selected, audit


def run_grnboost2_seed(
    config: dict[str, Any],
    contract: WuPSPFContract,
    expression: CogapsExpression,
    seed: int,
    output_root: str | Path,
) -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[2]
    algo = _import_official_arboreto(project_root)
    patch_arboreto_dask_compatibility()
    patch_arboreto_scipy_compatibility()
    try:
        from distributed import Client, LocalCluster
    except ImportError as exc:
        raise HardContractError("GRNBoost2 requires the distributed package") from exc
    source_tfs = read_exact_human_tf_csv(config["human_tf_csv"], str(config.get("human_tf_column", "TF")))
    frozen_tfs = [contract.gene_index.genes[int(value)] for value in contract.gene_index.tf_ids]
    frozen_tfs, tf_selection_audit = select_frozen_grnboost2_tfs(source_tfs, frozen_tfs, expression.genes)
    workers = int(config.get("grnboost2", {}).get("workers", 1))
    if workers <= 0:
        raise HardContractError("grnboost2.workers must be positive")
    cluster = LocalCluster(n_workers=workers, threads_per_worker=1, processes=False, dashboard_address=None)
    client = Client(cluster)
    try:
        with arboreto_include_zero_importance_output():
            links = algo.grnboost2(
                expression_data=expression.X_cell_gene.tocsc(),
                gene_names=list(expression.genes),
                tf_names=frozen_tfs,
                client_or_address=client,
                early_stop_window_length=int(config.get("grnboost2", {}).get("early_stop_window_length", 25)),
                seed=int(seed),
                verbose=False,
            )
            if hasattr(links, "compute"):
                links = links.compute()
            if not isinstance(links, pd.DataFrame):
                links = pd.DataFrame(links)
    finally:
        client.close()
        cluster.close()
    if not {"TF", "target", "importance"}.issubset(links.columns):
        raise HardContractError(f"Arboreto GRNBoost2 output has unexpected columns: {links.columns.tolist()}")
    links = links[["TF", "target", "importance"]].copy()
    links["TF"] = links["TF"].astype(str)
    links["target"] = links["target"].astype(str)
    links["importance"] = pd.to_numeric(links["importance"], errors="raise")
    links = links.loc[links["TF"] != links["target"]].copy()
    test_edges = contract.names_for_edges(contract.test_eval_edges)
    test_scores, test_audit = align_named_scores(test_edges, links, score_column="importance")
    max_missing = float(config.get("reporting", {}).get("max_missing_score_fraction", 0.01))
    if test_audit["missing_fraction"] > max_missing:
        raise HardContractError(
            f"GRNBoost2 missing score fraction exceeds contract: test={test_audit['missing_fraction']}, limit={max_missing}"
        )
    return write_method_seed_result(
        "grnboost2",
        seed,
        contract,
        test_scores,
        {
            "algorithm": "official Arboreto GRNBoost2",
            "source": "third_party/arboreto",
            "expression_input": "CoGAPS processed/log1p cell x gene matrix",
            "tf_source": str(Path(config["human_tf_csv"]).resolve()),
            "tf_source_policy": "configured human-tfs.csv intersected with frozen PSPF TFs and CoGAPS genes; no fallback",
            "tf_count": len(frozen_tfs),
            "tf_selection_audit": tf_selection_audit,
            "zero_importance_output_policy": (
                "official Arboreto feature_importances retained for every cleaned TF-target pair; "
                "zero values are explicit rather than omitted"
            ),
            "run_seed": int(seed),
            "workers": workers,
            "early_stop_window_length": int(config.get("grnboost2", {}).get("early_stop_window_length", 25)),
            "test_score_audit": test_audit,
        },
        output_root,
    )
