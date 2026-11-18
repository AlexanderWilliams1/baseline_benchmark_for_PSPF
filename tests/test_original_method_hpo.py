"""Pure no-data scientific-contract tests for original-method HPO."""
import numpy as np
import pytest

from grn_baselines.contracts import HardContractError
from grn_baselines.hpo_contract import (
    GENELINK_GRID, HPO_SEEDS, HPO_SELECTION_SCHEMA, PMF_HPO_POLICY, PMF_FINAL_POLICY, deterministic_pmf_grid,
    prior_row_holdout, verify_selection, validate_pmf_author_settings, AUTHOR_PMF_FIXED,
)


def test_frozen_search_budgets_and_reproducibility():
    assert len(GENELINK_GRID) == 15
    assert len(HPO_SEEDS) == 3
    assert deterministic_pmf_grid() == deterministic_pmf_grid()
    assert len(deterministic_pmf_grid()) == 20
    assert len({tuple(sorted(x.items())) for x in deterministic_pmf_grid()}) == 20


def test_pmf_prior_split_holds_out_target_rows_not_individual_edges():
    prior = np.arange(50, dtype=np.float32).reshape(10, 5) % 2
    train, rows, validation = prior_row_holdout(prior, seed=17, frac=0.2)
    assert len(rows) == 2
    assert not np.any(train[rows])
    assert np.array_equal(train + validation, prior)
    assert np.array_equal(validation[rows], prior[rows])
    assert np.all(validation[np.setdiff1d(np.arange(10), rows)] == 0)


def test_prior_split_rejects_no_positive_validation():
    with pytest.raises(HardContractError):
        prior_row_holdout(np.zeros((10, 5)), seed=17, frac=0.2)


def test_selection_fails_closed_on_identity_and_method_mutation():
    from grn_baselines.hpo_contract import FORMAL_HPO_SEARCH_POLICY
    identity = {"candidate_sha256": "candidate", "split_sha256": "split",
                "development_prior_sha256": "prior", "input_h5ad_sha256": "data"}
    trials = {}
    for method, candidates in (("genelink", GENELINK_GRID),
                               ("pmf_grn", deterministic_pmf_grid())):
        trials[method] = []
        for i, parameters in enumerate(candidates):
            outcomes = []
            for seed in HPO_SEEDS:
                outcome = {"seed": seed, "selection_AUPRC": 0.1 + i * 0.001,
                           "selected_epoch": 10}
                if method == "pmf_grn":
                    outcome.update(full_budget=False, epochs_ran=1000,
                                   selected_epoch=900, hpo_policy=PMF_HPO_POLICY,
                                   stop_reason="prior_AUPRC_plateau", selection_AUROC=0.55,
                                   selection_AUPRC=0.1+i*0.001,
                                   validation_trace=[
                                       {"epoch": e, "prior_AUPRC": 0.1+i*0.001 if e >= 900 else 0.01,
                                        "prior_AUROC": 0.55, "training_loss": 1.0,
                                        "best_so_far": 0.1+i*0.001 if e >= 900 else 0.01}
                                       for e in list(range(10,101,10))+list(range(125,1001,25))
                                   ])
                outcomes.append(outcome)
            trials[method].append({"candidate_index": i, "parameters": parameters,
                                   "per_seed": outcomes,
                                   "mean_selection_AUPRC": 0.1 + i * 0.001})
    selection = {
        "schema": HPO_SELECTION_SCHEMA, "pmf_hpo_policy": PMF_HPO_POLICY,
        "pmf_final_policy": PMF_FINAL_POLICY,
        "search_policy": FORMAL_HPO_SEARCH_POLICY,
        "contract_identity": identity, "hpo_seeds": list(HPO_SEEDS),
        "selection_criteria": {"genelink": "TRRUST development AUPRC",
                               "pmf_grn": "held-out target-row CollecTRI prior AUPRC"},
        "complete": True, "total_fits": 105,
        "sealed_test_used": False, "grnboost2_external_hpo": False,
        "trials": trials, "selected": {"genelink": GENELINK_GRID[-1],
                                      "pmf_grn": deterministic_pmf_grid()[-1]},
    }
    verify_selection(selection, identity)
    with pytest.raises(HardContractError):
        verify_selection(selection, {**identity, "split_sha256": "changed"})
    with pytest.raises(HardContractError):
        verify_selection({**selection, "selected": {**selection["selected"], "grnboost2": {}}}, identity)
    import copy
    early = copy.deepcopy(selection)
    early["trials"]["pmf_grn"][0]["per_seed"][0]["epochs_ran"] = 1025
    with pytest.raises(HardContractError):
        verify_selection(early, identity)
    incomplete = copy.deepcopy(selection)
    incomplete["trials"]["genelink"].pop()
    with pytest.raises(HardContractError):
        verify_selection(incomplete, identity)


def test_pmf_author_configuration_fails_closed():
    validate_pmf_author_settings(dict(AUTHOR_PMF_FIXED))
    with pytest.raises(HardContractError):
        validate_pmf_author_settings({**AUTHOR_PMF_FIXED, "learning_rate": 0.001})
