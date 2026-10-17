"""Process-isolated formal baseline execution and deterministic consolidation.

Never allow concurrent workers to append to the same gzip/TSV or share torch RNG.
A failed worker leaves its shard for diagnosis; no formal result is published.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import multiprocessing as mp
from pathlib import Path
from typing import Any

import pandas as pd

from .contracts import HardContractError, require_file
from .reporting import SEALED_SCORE_COLUMNS, METHOD_LABELS, write_seed_metrics


def _run_one(method: str, seed: int, config: dict[str, Any],
             contract: Any, expression: Any, shards_root: str) -> dict[str, Any]:
    # Import after spawning, so each task has its own RNG and framework state.
    from .runner import _method_runner
    destination = Path(shards_root) / method / f"seed_{seed}"
    destination.mkdir(parents=True, exist_ok=False)
    result = _method_runner(method)(config, contract, expression, seed, destination)
    if result["method"] != METHOD_LABELS[method] or int(result["seed"]) != seed:
        raise HardContractError(f"worker identity mismatch: {method}/seed_{seed}")
    return result


def consolidate_shards(contract: Any, root: Path, methods: tuple[str, ...],
                       seeds: tuple[int, ...], results: list[dict[str, Any]]) -> None:
    """Verify each shard before writing a single, ordered score and metric audit."""
    from .runner import _score_group_matches
    expected = {(METHOD_LABELS[m], seed) for m in methods for seed in seeds}
    observed = [(str(r["method"]), int(r["seed"])) for r in results]
    if len(observed) != len(expected) or set(observed) != expected:
        raise HardContractError("parallel execution produced missing/duplicate method-seed results")
    scores = []
    for method in methods:
        for seed in seeds:
            shard = root / "runtime" / "shards" / method / f"seed_{seed}"
            path = require_file(shard / "audit" / "sealed_test_scores.tsv.gz", "isolated sealed-test shard")
            frame = pd.read_csv(path, sep="\t", compression="gzip", keep_default_na=False)
            if tuple(frame.columns) != SEALED_SCORE_COLUMNS:
                raise HardContractError(f"unexpected isolated score schema: {path}")
            if not _score_group_matches(frame, contract, METHOD_LABELS[method], seed):
                raise HardContractError(f"isolated method/seed sealed evaluation differs: {method}/{seed}")
            scores.append(frame)
    destination = root / "audit" / "sealed_test_scores.tsv.gz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise HardContractError("refusing to overwrite consolidated sealed-test scores")
    with gzip.open(destination, "wt", encoding="utf-8", newline="") as handle:
        for index, frame in enumerate(scores):
            frame.to_csv(handle, sep="\t", index=False, header=index == 0, lineterminator="\n")
    write_seed_metrics(results, root)


def run_parallel(config: dict[str, Any], contract: Any, expression: Any,
                 root: Path, methods: tuple[str, ...]) -> list[dict[str, Any]]:
    seeds = tuple(int(s) for s in config["seeds"])
    workers = config.get("parallel_workers", 1)
    if type(workers) is not int or not 1 <= workers <= 8:
        raise HardContractError("parallel_workers must be an integer between 1 and 8")
    jobs = [(m, s) for m in methods for s in seeds]
    shards = root / "runtime" / "shards"
    if shards.exists():
        raise HardContractError(f"refusing pre-existing parallel shards: {shards}")
    shards.mkdir(parents=True)
    results = []
    # Explicit spawn, not threads: PyTorch/Pyro/NumPy global random state must not leak.
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        future_map = {
            pool.submit(_run_one, method, seed, config, contract, expression, str(shards)): (method, seed)
            for method, seed in jobs
        }
        for future in as_completed(future_map):
            method, seed = future_map[future]
            try:
                result = future.result()
            except Exception as exc:
                for queued in future_map:
                    queued.cancel()
                raise HardContractError(f"parallel worker failed {method}/seed_{seed}: {exc}") from exc
            results.append(result)
            print(f"RUN_COMPLETE method={method} seed={seed}", flush=True)
    order = {(METHOD_LABELS[m],s):i for i,(m,s) in enumerate(jobs)}
    results.sort(key=lambda x:order[(x["method"], int(x["seed"]))])
    consolidate_shards(contract, root, methods, seeds, results)
    return results


def parallel_pmf_qc(root: Path, seeds: tuple[int, ...]) -> dict[str, Any]:
    audits: dict[str, Any] = {}
    for seed in seeds:
        path = require_file(
            root / "runtime" / "shards" / "pmf_grn" / f"seed_{seed}"
            / "runtime" / "pmf_inputs" / "pmf_raw_count_qc.json",
            f"PMF raw count QC for seed {seed}",
        )
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise HardContractError(f"invalid PMF QC for seed {seed}")
        audits[str(seed)] = data
    return {"status": "PASS", "per_seed": audits}
