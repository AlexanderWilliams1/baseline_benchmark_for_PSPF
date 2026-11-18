"""Source-only parallel HPO isolation and scientific contract regression tests."""
from inspect import getsource

from grn_baselines.cli import main
from grn_baselines.hpo_runner import _genelink_fit_worker, _init_genelink_worker, _read_formal_shard, run_hpo
from grn_baselines.contracts import HardContractError
from grn_baselines.hpo_contract import FORMAL_HPO_SEARCH_POLICY, PMF_HPO_POLICY
import json
import pytest


def test_default_hpo_concurrency_and_process_rng_isolation():
    import inspect
    assert inspect.signature(run_hpo).parameters["requested_workers"].default == 20
    assert inspect.signature(run_hpo).parameters["genelink_workers"].default == 23
    source = getsource(run_hpo)
    assert "ProcessPoolExecutor" in source
    assert 'get_context("spawn")' in source
    assert "initializer=_init_genelink_worker" in source
    assert "choose_workers(min(genelink_workers, len(pending_genelink)))" in source
    assert "choose_workers(min(requested_workers, len(pending_pmf)))" in source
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
        "seed": 17, "result": {"selection_AUPRC": 0.2, "selection_AUROC": 0.55, "selected_epoch": 900,
                              "epochs_ran": 1000, "stop_reason": "prior_AUPRC_plateau",
                              "full_budget": False, "hpo_policy": PMF_HPO_POLICY,
                              "validation_trace": [
                                  {"epoch": e, "prior_AUPRC": 0.2 if e >= 900 else 0.1,
                                   "prior_AUROC": 0.55,
                                   "training_loss": 1.0,
                                   "best_so_far": 0.2 if e >= 900 else 0.1}
                                  for e in range(10, 1001, 10) if e <= 100
                              ] + [
                                  {"epoch": e, "prior_AUPRC": 0.2 if e >= 900 else 0.1,
                                   "prior_AUROC": 0.55,
                                   "training_loss": 1.0,
                                   "best_so_far": 0.2 if e >= 900 else 0.1}
                                  for e in range(125, 1001, 25)
                              ]}
    }
    path.write_text(json.dumps(baseline))
    kwargs = dict(identity=baseline["contract_identity"], method="pmf_grn",
                  index=0, params=baseline["parameters"], seed=17)
    assert _read_formal_shard(path, **kwargs)["epochs_ran"] == 1000
    with pytest.raises(HardContractError):
        _read_formal_shard(path, **{**kwargs, "identity": {"snapshot_sha256": "changed"}})
    baseline["result"]["epochs_ran"] = 1025
    path.write_text(json.dumps(baseline))
    with pytest.raises(HardContractError):
        _read_formal_shard(path, **kwargs)
