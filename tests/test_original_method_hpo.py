"""Pure no-data scientific-contract tests for original-method HPO."""
import numpy as np
import pytest

from grn_baselines.contracts import HardContractError
from grn_baselines.hpo_contract import (
    GENELINK_GRID, HPO_SEEDS, HPO_SELECTION_SCHEMA, PMF_HPO_POLICY, deterministic_pmf_grid,
    prior_row_holdout, verify_selection, validate_pmf_author_settings, AUTHOR_PMF_FIXED,
)


def test_frozen_search_budgets_and_reproducibility():
    assert len(GENELINK_GRID) == 9
    assert len(HPO_SEEDS) == 3
    assert deterministic_pmf_grid() == deterministic_pmf_grid()
    assert len(deterministic_pmf_grid()) == 10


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
    identity = {
        "candidate_sha256": "candidate",
        "split_sha256": "split",
        "development_prior_sha256": "prior",
        "input_h5ad_sha256": "data",
    }
    selection = {
        "schema": HPO_SELECTION_SCHEMA,
        "pmf_hpo_policy": PMF_HPO_POLICY,
        "contract_identity": identity,
        "hpo_seeds": list(HPO_SEEDS),
        "selected": {
            "genelink": GENELINK_GRID[0],
            "pmf_grn": deterministic_pmf_grid()[0],
        },
    }
    verify_selection(selection, identity)
    with pytest.raises(HardContractError):
        verify_selection(selection, {**identity, "split_sha256": "changed"})
    with pytest.raises(HardContractError):
        verify_selection({**selection, "selected": {**selection["selected"], "grnboost2": {}}}, identity)


def test_pmf_author_configuration_fails_closed():
    validate_pmf_author_settings(dict(AUTHOR_PMF_FIXED))
    with pytest.raises(HardContractError):
        validate_pmf_author_settings({**AUTHOR_PMF_FIXED, "learning_rate": 0.001})
