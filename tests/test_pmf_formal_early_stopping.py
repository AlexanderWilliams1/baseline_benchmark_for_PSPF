"""Frozen, data-free formal PMF early stopping policy checks."""
import copy

import pytest

from grn_baselines.contracts import HardContractError
from grn_baselines.hpo_contract import (
    PMF_FINAL_POLICY, PMF_HPO_POLICY, checked_pmf_final_policy,
    pmf_final_plateau_stopped, pmf_plateau_stopped, pmf_validation_due,
    verify_pmf_trial_outcome,
)


def test_final_policy_is_explicit_and_rejects_drift():
    settings = {"epochs":4000, "final_min_epochs":1000,
                "final_patience_epochs":500, "mll_val_after":100,
                "final_min_delta":0, "mll_samples":100}
    assert checked_pmf_final_policy(settings) == PMF_FINAL_POLICY
    for name, value in (("final_patience_epochs", 100),
                        ("epochs", 20000), ("mll_val_after", 25),
                        ("mll_samples", 99), ("final_min_delta", 0.01)):
        with pytest.raises(HardContractError):
            checked_pmf_final_policy({**settings, name:value})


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
