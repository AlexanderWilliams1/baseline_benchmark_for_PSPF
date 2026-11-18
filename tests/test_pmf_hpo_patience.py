"""Source-only checks of the revised PMF HPO contract."""
from pathlib import Path
import pytest
from grn_baselines.contracts import HardContractError
from grn_baselines.hpo_contract import (
    PMF_HPO_POLICY, checked_pmf_hpo_policy, pmf_validation_due,
    pmf_plateau_stopped, HPO_SELECTION_SCHEMA,
)

def test_pmf_fixed_patience_and_cadence():
    cfg = {"hpo_epochs":4000,"hpo_min_epochs":1000,
           "hpo_patience_epochs":100,"hpo_val_after":25}
    assert checked_pmf_hpo_policy(cfg) == PMF_HPO_POLICY
    assert [e for e in range(1,151) if pmf_validation_due(e)] == list(range(10,101,10)) + [125,150]
    assert not pmf_plateau_stopped(999,800)
    assert not pmf_plateau_stopped(1000,925)
    assert pmf_plateau_stopped(1025,925)
    assert HPO_SELECTION_SCHEMA == "formal-original-method-hpo-v4-es100-mll500"
    with pytest.raises(HardContractError):
        checked_pmf_hpo_policy({**cfg,"hpo_patience_epochs":99})

def test_author_cli_typo_fixed():
    root=Path(__file__).resolve().parents[1]
    gen=(root/"third_party/pmf_grn/create_hp_search_scripts.py").read_text()
    train=(root/"third_party/pmf_grn/training/train.py").read_text()
    assert "--min-annealing-factor" not in gen
    assert "--initial-annealing-factor {4}" in gen
    assert 'add_argument("--initial-annealing-factor"' in train

def test_pmf_hpo_isolation():
    from inspect import getsource
    from grn_baselines.hpo_runner import _pmf_trial
    s=getsource(_pmf_trial)
    assert "torch.random.fork_rng" in s
    assert "native_prior_aupr(y, score)" in s
    assert "test_eval_edges" not in s
