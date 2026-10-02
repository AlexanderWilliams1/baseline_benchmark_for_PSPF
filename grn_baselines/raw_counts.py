"""Deterministic raw UMI reconstruction for the PMF-GRN baseline."""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from .contracts import HardContractError, atomic_json, require_file
from .wu_expression import CogapsExpression


@dataclass(frozen=True)
class RawAlignment:
    matrix_path: Path
    genes_path: Path
    cells_path: Path
    metadata_path: Path
    raw_genes: tuple[str, ...]
    raw_cells: tuple[str, ...]
    target_genes: tuple[str, ...]
    target_cells: tuple[str, ...]
    target_gene_to_raw_row: dict[int, int]
    target_cell_to_raw_col: dict[int, int]
    matrix_shape: tuple[int, int]
    matrix_nnz: int
    raw_cell_prefix: str


def _read_raw_genes(path: Path) -> tuple[str, ...]:
    table = pd.read_csv(path, sep="\t", header=None, dtype=str, keep_default_na=False)
    if table.shape[1] != 1:
        raise HardContractError(f"Genes.txt must have exactly one column: {path}")
    values = tuple(table.iloc[:, 0].astype(str).str.strip())
    if not values or any(not value for value in values) or len(values) != len(set(values)):
        raise HardContractError("raw Genes.txt identifiers must be non-empty and unique")
    return values


def _read_raw_cells(path: Path) -> tuple[str, ...]:
    header = pd.read_csv(path, nrows=0)
    if "cell_name" not in header.columns:
        raise HardContractError(f"Cells.csv must contain the exact cell_name column: {path}")
    values = tuple(pd.read_csv(path, usecols=["cell_name"], dtype=str, keep_default_na=False)["cell_name"].astype(str).str.strip())
    if not values or any(not value for value in values) or len(values) != len(set(values)):
        raise HardContractError("raw Cells.csv cell_name identifiers must be non-empty and unique")
    return values


def _matrix_market_header(path: Path) -> tuple[int, int, int, str]:
    with path.open("r", encoding="utf-8") as handle:
        first = handle.readline().strip()
        if first.casefold() != "%%matrixmarket matrix coordinate integer general":
            raise HardContractError(f"raw MatrixMarket header must be integer coordinate general: {path}")
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("%"):
                continue
            parts = stripped.split()
            if len(parts) != 3:
                raise HardContractError(f"raw MatrixMarket dimension line is invalid: {path}")
            rows, cols, nnz = (int(value) for value in parts)
            if rows <= 0 or cols <= 0 or nnz < 0:
                raise HardContractError(f"raw MatrixMarket dimensions are invalid: {path}")
            return rows, cols, nnz, "coordinate"
    raise HardContractError(f"raw MatrixMarket has no dimension line: {path}")


def audit_raw_alignment(config: dict[str, Any], expression: CogapsExpression) -> tuple[RawAlignment, dict[str, Any]]:
    raw_root = Path(config["wu_raw_data_root"]).resolve()
    matrix_path = require_file(raw_root / str(config.get("raw_matrix_file", "Exp_data_UMIcounts.mtx")), "raw UMI MatrixMarket")
    genes_path = require_file(raw_root / str(config.get("raw_genes_file", "Genes.txt")), "raw Genes.txt")
    cells_path = require_file(raw_root / str(config.get("raw_cells_file", "Cells.csv")), "raw Cells.csv")
    metadata_path = require_file(Path(config["cell_metadata_csv"]), "Wu cell metadata")
    raw_genes = _read_raw_genes(genes_path)
    raw_cells = _read_raw_cells(cells_path)
    metadata = pd.read_csv(metadata_path, dtype=str, keep_default_na=False)
    required = {"barcode", "cell_type"}
    if not required.issubset(metadata.columns):
        raise HardContractError(f"Wu cell metadata lacks required columns: {sorted(required.difference(metadata.columns))}")
    metadata_cells = tuple(metadata["barcode"].astype(str).str.strip())
    if metadata_cells != expression.cells:
        raise HardContractError("cell_metadata.csv row order is not exactly the CoGAPS cell order")
    if not metadata["cell_type"].astype(str).str.strip().eq("Malignant").all():
        raise HardContractError("Wu cell metadata contains cells outside the Malignant cohort")
    prefix = str(config.get("raw_cell_prefix", "Data_Wu2021_Breast_"))
    if not prefix:
        raise HardContractError("raw_cell_prefix must be explicit and non-empty")
    raw_target_cells: list[str] = []
    for cell in expression.cells:
        if not cell.startswith(prefix):
            raise HardContractError(f"CoGAPS cell does not carry the configured raw prefix: {cell}")
        raw_target_cells.append(cell[len(prefix):])
    raw_gene_lookup = {gene: index for index, gene in enumerate(raw_genes)}
    raw_cell_lookup = {cell: index for index, cell in enumerate(raw_cells)}
    missing_genes = [gene for gene in expression.genes if gene not in raw_gene_lookup]
    missing_cells = [cell for cell in raw_target_cells if cell not in raw_cell_lookup]
    if missing_genes or missing_cells:
        raise HardContractError(
            f"raw alignment failed: missing_genes={missing_genes[:5]}, missing_cells={missing_cells[:5]}"
        )
    matrix_shape = _matrix_market_header(matrix_path)
    if matrix_shape[0] != len(raw_genes) or matrix_shape[1] != len(raw_cells):
        raise HardContractError(
            f"raw matrix dimensions do not match metadata: header={matrix_shape[:2]}, "
            f"genes/cells={(len(raw_genes), len(raw_cells))}"
        )
    alignment = RawAlignment(
        matrix_path=matrix_path,
        genes_path=genes_path,
        cells_path=cells_path,
        metadata_path=metadata_path,
        raw_genes=raw_genes,
        raw_cells=raw_cells,
        target_genes=expression.genes,
        target_cells=expression.cells,
        target_gene_to_raw_row={output: raw_gene_lookup[gene] for output, gene in enumerate(expression.genes)},
        target_cell_to_raw_col={output: raw_cell_lookup[cell] for output, cell in enumerate(raw_target_cells)},
        matrix_shape=(matrix_shape[0], matrix_shape[1]),
        matrix_nnz=matrix_shape[2],
        raw_cell_prefix=prefix,
    )
    raw_gene_set = set(raw_genes)
    raw_cell_set = set(raw_cells)
    audit = {
        "raw_matrix_path": str(matrix_path),
        "raw_genes_path": str(genes_path),
        "raw_cells_path": str(cells_path),
        "cell_metadata_path": str(metadata_path),
        "matrix_shape_genes_x_cells": [matrix_shape[0], matrix_shape[1]],
        "matrix_declared_nnz": matrix_shape[2],
        "n_cells": len(expression.cells),
        "n_genes": len(expression.genes),
        "target_shape_cells_x_genes": [len(expression.cells), len(expression.genes)],
        "negative_values": False,
        "non_integer_like_values": False,
        "duplicate_raw_cells": len(raw_cells) != len(raw_cell_set),
        "duplicate_raw_genes": len(raw_genes) != len(raw_gene_set),
        "missing_cogaps_cells": missing_cells,
        "missing_cogaps_genes": missing_genes,
        "extra_raw_cells_not_selected": int(len(raw_cell_set.difference(raw_target_cells))),
        "extra_raw_genes_not_selected": int(len(raw_gene_set.difference(expression.genes))),
        "raw_cell_prefix": prefix,
        "scan_status": "header_and_identifier_alignment_only",
    }
    return alignment, audit


def _write_h5ad(dataset: ad.AnnData, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    dataset.write_h5ad(temporary, compression="gzip")
    temporary.replace(destination)


def reconstruct_raw_counts(
    config: dict[str, Any],
    expression: CogapsExpression,
    output_path: str | Path,
    qc_path: str | Path,
) -> dict[str, Any]:
    alignment, audit = audit_raw_alignment(config, expression)
    selected_rows = {raw: output for output, raw in alignment.target_gene_to_raw_row.items()}
    selected_cols = {raw: output for output, raw in alignment.target_cell_to_raw_col.items()}
    rows = array("i")
    cols = array("i")
    values = array("i")
    records = 0
    selected_records = 0
    dimension_seen = False
    with alignment.matrix_path.open("r", encoding="utf-8") as handle:
        handle.readline()
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("%"):
                continue
            parts = stripped.split()
            if len(parts) != 3:
                raise HardContractError(f"raw MatrixMarket coordinate line is invalid at record {records + 1}")
            if not dimension_seen:
                dimensions = tuple(int(value) for value in parts)
                expected_dimensions = (*alignment.matrix_shape, alignment.matrix_nnz)
                if dimensions != expected_dimensions:
                    raise HardContractError(
                        f"raw MatrixMarket dimension line changed during scan: {dimensions} != {expected_dimensions}"
                    )
                dimension_seen = True
                continue
            raw_row = int(parts[0]) - 1
            raw_col = int(parts[1]) - 1
            token = parts[2]
            try:
                value = int(token)
            except ValueError as exc:
                raise HardContractError("raw UMI MatrixMarket contains a non-integer value") from exc
            records += 1
            if raw_row in selected_rows and raw_col in selected_cols:
                if value < 0 or value > np.iinfo(np.int32).max:
                    raise HardContractError("raw UMI counts must be non-negative int32-compatible integers")
                rows.append(selected_cols[raw_col])
                cols.append(selected_rows[raw_row])
                values.append(value)
                selected_records += 1
    if not dimension_seen:
        raise HardContractError("raw MatrixMarket dimension line was not found during scan")
    if records != alignment.matrix_nnz:
        raise HardContractError(f"raw MatrixMarket record count {records} differs from declared nnz {alignment.matrix_nnz}")
    coo = sparse.coo_matrix(
        (
            np.asarray(values, dtype=np.int32),
            (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)),
        ),
        shape=(len(expression.cells), len(expression.genes)),
        dtype=np.int32,
    )
    coo.sum_duplicates()
    counts = coo.tocsr()
    data = counts.data
    if len(data) and (data < 0).any():
        raise HardContractError("reconstructed raw UMI counts contain negative values")
    if len(data) and (data.astype(np.float64) != np.floor(data.astype(np.float64))).any():
        raise HardContractError("reconstructed raw UMI counts contain non-integer values")
    if (np.asarray(counts.sum(axis=1)).reshape(-1) <= 0).any():
        raise HardContractError("reconstructed raw UMI counts contain a zero-library selected cell")
    dataset = ad.AnnData(
        X=counts,
        obs=pd.DataFrame(index=pd.Index(expression.cells, name="cell")),
        var=pd.DataFrame(index=pd.Index(expression.genes, name="gene")),
    )
    dataset.uns["baseline_contract"] = {
        "input_matrix": str(alignment.matrix_path),
        "raw_cell_prefix": alignment.raw_cell_prefix,
        "selection": "exact CoGAPS cell and gene order",
    }
    _write_h5ad(dataset, Path(output_path))
    audit.update(
        {
            "selected_matrix_nnz_after_duplicate_sum": int(counts.nnz),
            "selected_matrix_coordinate_records": int(selected_records),
            "min_nonzero_value": int(data.min()) if len(data) else 0,
            "max_nonzero_value": int(data.max()) if len(data) else 0,
            "sparsity": float(1.0 - counts.nnz / (counts.shape[0] * counts.shape[1])),
            "negative_values": bool(len(data) and (data < 0).any()),
            "non_integer_like_values": False,
            "scan_status": "full_coordinate_scan",
            "output_h5ad": str(Path(output_path)),
        }
    )
    atomic_json(audit, qc_path)
    return audit


def validate_raw_counts_output(path: str | Path, expression: CogapsExpression) -> dict[str, Any]:
    source = require_file(path, "reconstructed PMF raw-count H5AD")
    dataset = ad.read_h5ad(source)
    if list(dataset.obs_names.astype(str)) != list(expression.cells):
        raise HardContractError("PMF raw-count H5AD cell order differs from CoGAPS")
    if list(dataset.var_names.astype(str)) != list(expression.genes):
        raise HardContractError("PMF raw-count H5AD gene order differs from CoGAPS")
    values = dataset.X
    if sparse.issparse(values):
        data = np.asarray(values.data)
        nnz = int(values.nnz)
        shape = tuple(int(value) for value in values.shape)
        row_sums = np.asarray(values.sum(axis=1)).reshape(-1)
    else:
        dense = np.asarray(values)
        data = dense.reshape(-1)
        nnz = int(np.count_nonzero(dense))
        shape = tuple(int(value) for value in dense.shape)
        row_sums = dense.sum(axis=1)
    if shape != (len(expression.cells), len(expression.genes)):
        raise HardContractError(f"PMF raw-count H5AD shape is not CoGAPS-aligned: {shape}")
    if not np.isfinite(data).all() or (data < 0).any() or (data != np.floor(data)).any():
        raise HardContractError("PMF raw-count H5AD contains invalid non-negative integer data")
    if (row_sums <= 0).any():
        raise HardContractError("PMF raw-count H5AD contains a zero-library cell")
    return {
        "output_h5ad": str(source),
        "shape_cells_x_genes": list(shape),
        "nnz": nnz,
        "min_nonzero_value": int(data.min()) if len(data) else 0,
        "max_nonzero_value": int(data.max()) if len(data) else 0,
        "negative_values": False,
        "non_integer_like_values": False,
        "scan_status": "validated_output_h5ad",
    }
