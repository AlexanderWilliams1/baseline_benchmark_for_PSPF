"""Source-only parallel HPO isolation and scientific contract regression tests."""
from inspect import getsource

from grn_baselines.cli import main
from grn_baselines.hpo_runner import _genelink_fit_worker, _init_genelink_worker, _read_formal_shard, run_hpo
from grn_baselines.contracts import HardContractError
from grn_baselines.hpo_contract import FORMAL_HPO_SEARCH_POLICY
import json
import pytest


def test_default_hpo_concurrency_and_process_rng_isolation():
    import inspect
    assert inspect.signature(run_hpo).parameters["requested_workers"].default == 10
    assert inspect.signature(run_hpo).parameters["genelink_workers"].default == 10
    source = getsource(run_hpo)
    assert "ProcessPoolExecutor" in source
    assert 'get_context("spawn")' in source
    assert "initializer=_init_genelink_worker" in source
    assert "choose_workers(genelink_workers)" in source
    assert "choose_workers(requested_workers)" in source
    assert "pending_genelink" in source and "pending_pmf" in source
    initializer = getsource(_init_genelink_worker)
    assert "torch.set_num_threads(1)" in initializer
    assert "contract_identity(contract, config) != expected_identity" in initializer
    assert "ThreadPoolExecutor" not in source


def test_shards_reject_changed_identity_and_early_stop(tmp_path):
    path = tmp_path / "trial.json"
    baseline = {
        "contract_identity": {"snapshot_sha256": "example", "hpo_method_settings_sha256": "settings"},
        "search_policy": FORMAL_HPO_SEARCH_POLICY,
        "method": "pmf_grn", "candidate_index": 0,
        "parameters": {"prior_std_logit_A": 1.0},
        "seed": 17, "result": {"selection_AUPRC": 0.2, "selected_epoch": 200,
                              "epochs_ran": 4000, "stop_reason": "max_epochs", "full_budget": True}
    }
    path.write_text(json.dumps(baseline))
    kwargs = dict(identity=baseline["contract_identity"], method="pmf_grn",
                  index=0, params=baseline["parameters"], seed=17)
    assert _read_formal_shard(path, **kwargs)["epochs_ran"] == 4000
    with pytest.raises(HardContractError):
        _read_formal_shard(path, **{**kwargs, "identity": {"snapshot_sha256": "changed"}})
    baseline["result"]["epochs_ran"] = 1025
    path.write_text(json.dumps(baseline))
    with pytest.raises(HardContractError):
        _read_formal_shard(path, **kwargs)
