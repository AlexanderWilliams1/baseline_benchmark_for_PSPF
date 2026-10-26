"""Process-isolated formal baseline execution with verified seed-shard resume.

Only the parent writes consolidated metrics. Isolated workers never share
Pyro/torch global state or append to shared score files.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any

import pandas as pd

from .contracts import HardContractError, require_file, atomic_json, sha256_file
from .reporting import SEALED_SCORE_COLUMNS, METHOD_LABELS, write_seed_metrics


def _identity(config: dict[str, Any], contract: Any, method: str, seed: int) -> str:
    # Worker scheduling is intentionally excluded; model and frozen input
    # identities are not. Include the new HPO selection artifact as well.
    path = Path(config["_hpo_selection_path"])
    if not path.is_file():
        raise HardContractError(f"HPO selection missing: {path}")
    material = {
        "method": method, "seed": int(seed),
        "seeds": [int(s) for s in config["seeds"]],
        "benchmark_protocol": config["benchmark_protocol"],
        "model_settings": config[method],
        "selection_sha256": sha256_file(path),
        "contract_hashes": contract.hashes,
        "cogaps_sha256": sha256_file(config["cogaps_input_h5ad"]),
    }
    return hashlib.sha256(json.dumps(material, sort_keys=True,
                                      default=str, allow_nan=False).encode()).hexdigest()


def _init_worker() -> None:
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _run_one(method: str, seed: int, config: dict[str, Any],
             contract: Any, expression: Any, shards_root: str, identity: str) -> dict[str, Any]:
    from .runner import _method_runner
    destination = Path(shards_root) / method / f"seed_{seed}"
    destination.mkdir(parents=True, exist_ok=False)
    result = _method_runner(method)(config, contract, expression, seed, destination)
    if result["method"] != METHOD_LABELS[method] or int(result["seed"]) != seed:
        raise HardContractError(f"worker identity mismatch: {method}/seed_{seed}")
    score_path = require_file(destination / "audit" / "sealed_test_scores.tsv.gz",
                              "seed sealed-test output")
    atomic_json({"identity": identity, "method": method, "seed": int(seed),
                 "score_sha256": sha256_file(score_path), "result": result},
                destination / "completed.json")
    return result


def _read_shard(path: Path, method: str, seed: int, identity: str, contract: Any):
    if not path.exists():
        return None
    marker = path / "completed.json"
    if not marker.is_file():
        raise HardContractError(f"incomplete seed shard: {path}; preserve for diagnosis")
    try:
        payload = json.loads(marker.read_text(encoding="utf8"))
    except (OSError, ValueError) as exc:
        raise HardContractError(f"invalid completed shard: {path}") from exc
    if (payload.get("identity") != identity or payload.get("method") != method
            or payload.get("seed") != seed):
        raise HardContractError(f"seed shard identity mismatch: {path}")
    score_path = require_file(path / "audit" / "sealed_test_scores.tsv.gz", "seed sealed score")
    if sha256_file(score_path) != payload.get("score_sha256"):
        raise HardContractError(f"seed score checksum mismatch: {path}")
    result = payload.get("result")
    if not isinstance(result, dict) or result.get("method") != METHOD_LABELS[method] or result.get("seed") != seed:
        raise HardContractError(f"seed result record mismatch: {path}")
    from .runner import _score_group_matches
    frame = pd.read_csv(score_path, sep="\t", compression="gzip", keep_default_na=False)
    if tuple(frame.columns) != SEALED_SCORE_COLUMNS or not _score_group_matches(frame, contract, METHOD_LABELS[method], seed):
        raise HardContractError(f"invalid seed score rows: {path}")
    if (result.get("test", {}).get("evaluation_sha256") != contract.hashes["test_evaluation_sha256"]):
        raise HardContractError(f"seed evaluation contract mismatch: {path}")
    return result


def consolidate_shards(contract: Any, root: Path, methods: tuple[str, ...],
                       seeds: tuple[int, ...], results: list[dict[str, Any]]) -> None:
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
    from .pmf_random10 import choose_workers
    seeds = tuple(int(s) for s in config["seeds"])
    if len(set(seeds)) != len(seeds):
        raise HardContractError("duplicate final seeds")
    requested = config.get("pmf_final_workers", 20) if methods == ("pmf_grn",) else config.get("parallel_workers", 1)
    if type(requested) is not int or requested < 1:
        raise HardContractError("invalid final worker request")
    jobs = [(m, s) for m in methods for s in seeds]
    shards = root / "runtime" / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    expected_dirs = {Path(m) / f"seed_{s}" for m, s in jobs}
    existing = {p.relative_to(shards) for p in shards.glob("*/seed_*") if p.is_dir()}
    if existing - expected_dirs:
        raise HardContractError(f"unexpected seed shards: {sorted(str(x) for x in existing - expected_dirs)}")
    identities = {(m, s): _identity(config, contract, m, s) for m, s in jobs}
    results = []
    pending = []
    for method, seed in jobs:
        shard = shards / method / f"seed_{seed}"
        result = _read_shard(shard, method, seed, identities[(method, seed)], contract)
        if result is None:
            pending.append((method, seed))
        else:
            results.append(result)
            print(f"RUN_RESUMED method={method} seed={seed}", flush=True)
    if pending:
        workers = choose_workers(min(requested, len(pending)))
        print(f"FINAL_PARALLEL_START fits={len(pending)} requested={requested} workers={workers}", flush=True)
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker) as pool:
            future_map = {
                pool.submit(_run_one, method, seed, config, contract, expression,
                            str(shards), identities[(method, seed)]): (method, seed)
                for method, seed in pending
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
    order = {(METHOD_LABELS[m], s): i for i, (m, s) in enumerate(jobs)}
    results.sort(key=lambda x: order[(x["method"], int(x["seed"]))])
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
