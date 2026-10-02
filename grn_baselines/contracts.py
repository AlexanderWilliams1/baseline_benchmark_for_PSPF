"""Small, strict utilities shared by the Wu baseline adapters."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd


class HardContractError(RuntimeError):
    """Raised when a scientific or reproducibility contract cannot be met."""


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path, block_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(block_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def atomic_json(value: Mapping[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, destination)


def atomic_text(value: str, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(value, encoding="utf-8", newline="\n")
    os.replace(temporary, destination)


def atomic_table(frame: pd.DataFrame, path: str | Path, *, sep: str = "\t") -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    frame.to_csv(temporary, sep=sep, index=False, lineterminator="\n")
    os.replace(temporary, destination)


def require_file(path: str | Path, label: str) -> Path:
    resolved = Path(path)
    if not resolved.is_file():
        raise HardContractError(f"{label} not found: {resolved}")
    return resolved


def require_dir(path: str | Path, label: str) -> Path:
    resolved = Path(path)
    if not resolved.is_dir():
        raise HardContractError(f"{label} not found: {resolved}")
    return resolved


def as_edges(value: Any) -> np.ndarray:
    edges = np.asarray(value, dtype=np.int64)
    if edges.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise HardContractError(f"edge array must have shape (n, 2), got {edges.shape}")
    return edges


def edge_set(edges: Any) -> frozenset[tuple[int, int]]:
    return frozenset((int(source), int(target)) for source, target in as_edges(edges).tolist())


def reverse_edge_set(edges: Any) -> frozenset[tuple[int, int]]:
    return frozenset((int(target), int(source)) for source, target in as_edges(edges).tolist())


def union_edge_sets(*values: Any) -> frozenset[tuple[int, int]]:
    output: set[tuple[int, int]] = set()
    for value in values:
        output.update(edge_set(value))
    return frozenset(output)


def canonical_edge_frame(
    edges: Any,
    labels: Iterable[int] | None = None,
    *,
    names: tuple[str, ...] = ("source_id", "target_id"),
) -> pd.DataFrame:
    matrix = as_edges(edges)
    frame = pd.DataFrame(matrix, columns=list(names))
    if labels is not None:
        labels_array = np.asarray(list(labels), dtype=np.int64)
        if len(labels_array) != len(frame):
            raise HardContractError("edge labels and edge rows are not aligned")
        frame["label"] = labels_array
    return frame


def edge_hash(edges: Any, labels: Iterable[int] | None = None) -> str:
    frame = canonical_edge_frame(edges, labels)
    return sha256_bytes(frame.to_csv(index=False, lineterminator="\n").encode("utf-8"))


def table_hash(frame: pd.DataFrame, columns: list[str] | tuple[str, ...] | None = None) -> str:
    selected = frame if columns is None else frame[list(columns)]
    return sha256_bytes(selected.to_csv(index=False, lineterminator="\n").encode("utf-8"))


def validate_probability_scores(scores: Any, expected_length: int) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(values) != expected_length:
        raise HardContractError(f"score length {len(values)} does not match evaluation length {expected_length}")
    if not np.isfinite(values).all():
        raise HardContractError("scores contain non-finite values")
    return values


def expand_path(value: str | Path, base_dir: str | Path | None = None) -> Path:
    text = os.path.expandvars(os.path.expanduser(str(value)))
    path = Path(text)
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    return path.resolve()

