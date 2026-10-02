"""Read-only access to the Wu CoGAPS input expression matrix."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from .contracts import HardContractError, atomic_table, require_file, sha256_file, table_hash


@dataclass(frozen=True)
class CogapsExpression:
    path: Path
    X_cell_gene: sparse.csr_matrix
    X_gene_cell: sparse.csc_matrix
    cells: tuple[str, ...]
    genes: tuple[str, ...]
    declared_shape: tuple[int, int]
    physical_shape: tuple[int, int]
    axis_layout: str
    source_sha256: str
    cell_manifest_sha256: str
    gene_manifest_sha256: str

    @property
    def shape(self) -> tuple[int, int]:
        return self.X_cell_gene.shape


def _axis_values(frame: pd.DataFrame, axis: str) -> list[str]:
    candidates: list[pd.Series] = []
    if "_index" in frame.columns:
        candidates.append(frame["_index"])
    candidates.append(pd.Series(frame.index.astype(str), index=frame.index))
    for candidate in candidates:
        values = candidate.astype(str).str.strip().tolist()
        if values and all(values) and len(values) == len(set(values)):
            return values
    raise HardContractError(f"CoGAPS {axis} identifiers must be non-empty and unique")


def _manifest(values: tuple[str, ...], name: str) -> pd.DataFrame:
    return pd.DataFrame({f"{name}_order": np.arange(len(values), dtype=np.int64), name: list(values)})


def load_cogaps_expression(path: str | Path) -> CogapsExpression:
    source = require_file(path, "CoGAPS input H5AD")
    dataset = ad.read_h5ad(source, backed="r")
    try:
        declared_shape = tuple(int(value) for value in dataset.shape)
        cells = tuple(_axis_values(dataset.obs, "cell"))
        genes = tuple(_axis_values(dataset.var, "gene"))
        raw_x = dataset.X[:, :]
        if sparse.issparse(raw_x):
            matrix = raw_x.tocsr()
        else:
            matrix = sparse.csr_matrix(np.asarray(raw_x))
        physical_shape = tuple(int(value) for value in matrix.shape)
    finally:
        dataset.file.close()

    if physical_shape == (len(cells), len(genes)):
        X_cell_gene = matrix.tocsr()
        X_gene_cell = matrix.T.tocsc()
        axis_layout = "cells_x_genes"
    elif physical_shape == (len(genes), len(cells)):
        X_gene_cell = matrix.tocsc()
        X_cell_gene = matrix.T.tocsr()
        axis_layout = "legacy_genes_x_cells"
    else:
        raise HardContractError(
            "CoGAPS H5AD physical X shape is not aligned to obs/var identifiers: "
            f"physical={physical_shape}, cells={len(cells)}, genes={len(genes)}"
        )
    if X_cell_gene.shape != (len(cells), len(genes)):
        raise HardContractError("normalized CoGAPS matrix shape is inconsistent with axis identifiers")
    if not np.isfinite(X_cell_gene.data).all():
        raise HardContractError("CoGAPS expression contains non-finite values")
    cell_manifest = _manifest(cells, "cell")
    gene_manifest = _manifest(genes, "gene")
    return CogapsExpression(
        path=source,
        X_cell_gene=X_cell_gene,
        X_gene_cell=X_gene_cell,
        cells=cells,
        genes=genes,
        declared_shape=declared_shape,
        physical_shape=physical_shape,
        axis_layout=axis_layout,
        source_sha256=sha256_file(source),
        cell_manifest_sha256=table_hash(cell_manifest),
        gene_manifest_sha256=table_hash(gene_manifest),
    )


def write_expression_manifests(expression: CogapsExpression, output_dir: str | Path) -> dict[str, Any]:
    root = Path(output_dir)
    cells_path = root / "cogaps_cell_manifest.tsv"
    genes_path = root / "cogaps_gene_manifest.tsv"
    atomic_table(_manifest(expression.cells, "cell"), cells_path)
    atomic_table(_manifest(expression.genes, "gene"), genes_path)
    return {
        "path": str(expression.path),
        "sha256": expression.source_sha256,
        "declared_shape": list(expression.declared_shape),
        "physical_shape": list(expression.physical_shape),
        "normalized_shape_cells_x_genes": list(expression.shape),
        "axis_layout": expression.axis_layout,
        "n_cells": len(expression.cells),
        "n_genes": len(expression.genes),
        "cell_manifest": str(cells_path),
        "cell_manifest_sha256": expression.cell_manifest_sha256,
        "gene_manifest": str(genes_path),
        "gene_manifest_sha256": expression.gene_manifest_sha256,
    }

