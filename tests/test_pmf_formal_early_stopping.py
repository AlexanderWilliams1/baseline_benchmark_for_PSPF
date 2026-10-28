"""Frozen, data-free formal PMF early stopping policy checks."""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from grn_baselines.contracts import HardContractError
from grn_baselines.hpo_contract import (
    PMF_HISTORICAL_FINAL_POLICY, PMF_HPO_POLICY, checked_pmf_final_policy, contract_identity,
    pmf_final_plateau_stopped, pmf_plateau_stopped, pmf_validation_due,
    verify_pmf_trial_outcome,
)


def test_final_policy_requires_explicit_runtime_budget_and_rejects_drift():
    settings = {"epochs":4000, "final_max_epochs":10000,
                "final_min_epochs":1000, "final_patience_epochs":500,
                "mll_val_after":100, "final_min_delta":0, "mll_samples":100}
    expected = {**PMF_HISTORICAL_FINAL_POLICY, "max_epochs":10000}
    assert checked_pmf_final_policy(settings) == expected

    legacy_config = {k:v for k,v in settings.items() if k != "final_max_epochs"}
    with pytest.raises(HardContractError, match="final_max_epochs must be explicit"):
        checked_pmf_final_policy(legacy_config)

    for name, value in (("final_patience_epochs", 100),
                        ("epochs", 20000), ("mll_val_after", 25),
                        ("mll_samples", 99), ("final_min_delta", 0.01)):
        with pytest.raises(HardContractError):
            checked_pmf_final_policy({**settings, name:value})


def test_final_budget_can_increase_without_changing_hpo_policy():
    base = {"epochs":4000, "final_min_epochs":1000,
            "final_patience_epochs":500, "mll_val_after":100,
            "final_min_delta":0, "mll_samples":100}
    # These are regression-test examples, not a production allowlist/menu.
    for max_epochs in (4000, 10000, 20000):
        runtime = checked_pmf_final_policy({**base, "final_max_epochs":max_epochs})
        assert runtime["max_epochs"] == max_epochs
        assert runtime["patience_epochs"] == 500
        assert runtime["interval"] == 100
    assert PMF_HISTORICAL_FINAL_POLICY["max_epochs"] == 4000
    for invalid in (True, 999, 1001, 10000.0, "10000", 0, -100, None):
        with pytest.raises(HardContractError):
            checked_pmf_final_policy({**base, "final_max_epochs": invalid})


def test_final_budget_does_not_change_frozen_hpo_fingerprint(monkeypatch):
    monkeypatch.setattr(
        "grn_baselines.hpo_contract.sha256_file", lambda path: "inputsha"
    )
    contract = SimpleNamespace(
        snapshot=SimpleNamespace(
            manifest={"canonical_snapshot_sha256": "snapshot"},
            snapshot_root=Path("/unused")
        ),
        hashes={"candidate_sha256": "candidate", "split_sha256": "split"}
    )
    base = {"cogaps_input_h5ad": "/unused/cogaps.h5ad",
            "genelink": {"learning_rate": 0.007},
            "pmf_grn": {"epochs": 4000, "hpo_epochs": 4000}}
    old_identity = contract_identity(contract, base)
    legacy_hash = hashlib.sha256(json.dumps(
        {method: base[method] for method in ("genelink", "pmf_grn")},
        sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf8")).hexdigest()
    assert old_identity["hpo_method_settings_sha256"] == legacy_hash
    for max_epochs in (4000, 10000, 20000):
        updated = {**base, "pmf_grn": {**base["pmf_grn"],
                                      "final_max_epochs":max_epochs}}
        assert contract_identity(contract, updated) == old_identity
    changed_hpo = {**base, "pmf_grn": {**base["pmf_grn"],
                                       "hpo_epochs": 5000}}
    assert contract_identity(contract, changed_hpo) != old_identity


def test_plateau_measured_in_epochs_not_validation_count():
    assert not pmf_plateau_stopped(999, 700)
    assert pmf_plateau_stopped(1000, 900)
    assert not pmf_plateau_stopped(1875, 1800)
    assert pmf_plateau_stopped(1900, 1800)
    assert not pmf_final_plateau_stopped(999, 100)
    assert not pmf_final_plateau_stopped(1600, 1200)
    assert pmf_final_plateau_stopped(1700, 1200)


def _outcome():
    trace = []
    for epoch in range(1, 1001):
        if pmf_validation_due(epoch):
            value = 0.2 if epoch >= 900 else 0.1
            trace.append({"epoch":epoch, "prior_AUPRC":value,
                          "prior_AUROC":0.55, "training_loss":1.,
                          "best_so_far":value})
    return {"full_budget":False, "hpo_policy":dict(PMF_HPO_POLICY),
            "epochs_ran":1000, "stop_reason":"prior_AUPRC_plateau",
            "selected_epoch":900, "selection_AUPRC":0.2,
            "selection_AUROC":0.55, "validation_trace":trace}


def test_hpo_trace_and_stop_verified_not_just_flag():
    valid = _outcome()
    verify_pmf_trial_outcome(valid)
    for mutate in (
        lambda a: a.update(full_budget=True),
        lambda a: a.update(selected_epoch=925),
        lambda a: a.update(epochs_ran=1025),
        lambda a: a.update(stop_reason="max_epochs"),
        lambda a: a["validation_trace"].pop(),
        lambda a: a["validation_trace"][0].update(best_so_far=0.9),
    ):
        broken = copy.deepcopy(valid)
        mutate(broken)
        with pytest.raises(HardContractError):
            verify_pmf_trial_outcome(broken)
