"""No-input regression checks for standalone PMF full-budget Random Search."""
import pytest
from grn_baselines.contracts import HardContractError
from grn_baselines.pmf_random10 import (
    sample_unique, choose_workers, summarize, DEFAULT_WORKERS, TRIALS, EPOCHS, RANDOM_U_STDS, RANDOM_ANNEAL
)
from grn_baselines.hpo_contract import HPO_SEEDS, PMF_A_STDS, PMF_U_STDS, PMF_ANNEAL


def test_unique_frozen_configurations():
    a = sample_unique()
    assert a == sample_unique()
    assert len(a) == TRIALS == 20
    assert len({tuple(sorted(x.items())) for x in a}) == 20
    for x in a:
        assert x["prior_std_logit_A"] in PMF_A_STDS
        assert x["prior_std_log_U"] in RANDOM_U_STDS
        assert x["initial_annealing_factor"] in RANDOM_ANNEAL
    assert EPOCHS == 4000
    assert len(PMF_A_STDS) * len(RANDOM_U_STDS) * len(RANDOM_ANNEAL) == 96
    assert RANDOM_U_STDS == (2.0, 5.0, 10.0, 20.0)
    assert RANDOM_ANNEAL == (1.0, 10.0, 20.0)


def test_worker_cap():
    assert DEFAULT_WORKERS == 10
    assert choose_workers(10, cpu=24, available_bytes=24 * 1024**3) == 10
    assert choose_workers(10, cpu=4, available_bytes=24 * 1024**3) == 4
    assert choose_workers(10, cpu=24, available_bytes=6 * 1024**3) == 3
    with pytest.raises(HardContractError):
        choose_workers(10, cpu=1, available_bytes=1024**3)
    assert choose_workers(11, cpu=24, available_bytes=24 * 1024**3) == 11


def test_mean_seed_selection():
    vals = [0.1, 0.2, 0.3]
    rows = [{"parameters": x, "per_seed": [
        {"seed": seed, "selection_AUPRC": vals[j] - i * 0.001,
         "selection_AUROC": 0.6 + j * 0.01}
        for j, seed in enumerate(HPO_SEEDS)]}
        for i, x in enumerate(sample_unique())]
    trials, winner = summarize(rows)
    assert len(trials) == 20
    assert winner["candidate_index"] == 0
    assert abs(winner["mean_selection_AUROC"] - 0.61) < 1e-12
    bad = [dict(row) for row in rows]
    bad[0] = {**bad[0], "per_seed": bad[0]["per_seed"][:2]}
    with pytest.raises(HardContractError):
        summarize(bad)


def test_full_budget_worker_contract_source():
    import inspect
    from grn_baselines.pmf_random10 import _fit
    code = inspect.getsource(_fit)
    assert "full_budget=True" in code
    assert 'result["epochs_ran"] != EPOCHS' in code
    assert "selection_AUPRC" in code
