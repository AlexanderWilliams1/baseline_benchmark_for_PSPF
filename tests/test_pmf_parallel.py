"""PMF parallel-work safety and science guards, without genuine Wu inputs."""
import json
from types import SimpleNamespace
from pathlib import Path
import pytest
from grn_baselines.pmf_parallel import normalized, key, reconcile
from grn_baselines.contracts import HardContractError
from grn_baselines.hpo_pilot import SMAC3_WORKERS, SMAC3_TRIALS, summarize_pmf

def test_parallel_budget():
    assert SMAC3_WORKERS == 2
    assert SMAC3_TRIALS == 8

def test_runhistory_reconciliation_fails_closed(tmp_path):
    params = [
        {"prior_std_logit_A": float(a), "prior_std_log_U": 5.0,
         "initial_annealing_factor": 10.0}
        for a in [0.1, 0.2, 0.3, 0.4, 0.5, 1, 2, 4]]
    for p in params:
        (tmp_path / (key(p)+".json")).write_text(json.dumps({
            "parameters":p, "per_seed":[{"seed":17,"selection_AUPRC":0.1}]}))
    class History:
        def get_configs(self):
            return params
    result = reconcile(tmp_path, History())
    assert len(result) == 8
    assert result[0]["candidate_index"] == 0
    (tmp_path / (key(params[0])+".json")).unlink()
    with pytest.raises(HardContractError):
        reconcile(tmp_path, History())

def test_pmf_pilot_summary_counts_exact_fits():
    points=[(0.1,2,1),(0.2,2,10),(0.3,5,1),(0.4,5,10),
            (0.5,10,1),(1,10,10),(2,2,1),(4,10,10)]
    trials=[]
    for i,(a,u,t) in enumerate(points):
        seeds=[17,42,101] if i>=6 else [17]
        trials.append({"candidate_index":i, "parameters":{
            "prior_std_logit_A":a,"prior_std_log_U":u,
            "initial_annealing_factor":t},
            "per_seed":[{"seed":seed,"selection_AUPRC":0.1+i*.01} for seed in seeds]})
    for t in trials[-2:]:
        t["full_budget_seed17"] = {"selection_AUPRC": t["per_seed"][0]["selection_AUPRC"],
                                   "selected_epoch": 800, "epochs_ran": 4000}
    result = summarize_pmf(trials)
    assert result["total_fit_count"] == 12
    assert len(result["full_budget_verification"]) == 2
    assert all(x["full_4000_epochs_ran"] == 4000
               for x in result["full_budget_verification"])
