"""No external Wu data required: resource caps, seed isolation and resume guards."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from grn_baselines.contracts import HardContractError
from grn_baselines.pmf_random10 import choose_workers
from grn_baselines.parallel_runs import _init_worker, _read_shard


def test_resource_cap_respects_23_20_and_memory():
    gib = 1024**3
    assert choose_workers(23, cpu=32, available_bytes=64*gib) == 23
    assert choose_workers(20, cpu=32, available_bytes=64*gib) == 20
    assert choose_workers(23, cpu=12, available_bytes=64*gib) == 12
    assert choose_workers(23, cpu=32, available_bytes=14*gib) == 7
    with pytest.raises(HardContractError):
        choose_workers(23, cpu=32, available_bytes=gib)
    for requested in (0, -1, 2.5, True):
        with pytest.raises(HardContractError):
            choose_workers(requested, cpu=32, available_bytes=64*gib)


def test_parallel_final_is_isolated_process_and_seed_shard(tmp_path):
    from inspect import getsource
    from grn_baselines.parallel_runs import run_parallel, _run_one
    source = getsource(run_parallel)
    assert 'mp.get_context("spawn")' in source
    assert 'initializer=_init_worker' in source
    assert 'config.get("pmf_final_workers", 20)' in source
    assert 'consolidate_shards(' in source
    assert 'RUN_RESUMED' in source
    assert 'completed.json' in getsource(_run_one)


def test_final_resume_rejects_unfinished_and_wrong_identity(tmp_path):
    contract = SimpleNamespace(hashes={"test_evaluation_sha256": "sealed"})
    path = tmp_path / "pmf_grn" / "seed_17"
    path.mkdir(parents=True)
    with pytest.raises(HardContractError, match="incomplete"):
        _read_shard(path, "pmf_grn", 17, "current-id", contract)
    (path / "completed.json").write_text(json.dumps({
        "identity": "obsolete-id", "method": "pmf_grn", "seed": 17}))
    with pytest.raises(HardContractError, match="identity mismatch"):
        _read_shard(path, "pmf_grn", 17, "current-id", contract)
