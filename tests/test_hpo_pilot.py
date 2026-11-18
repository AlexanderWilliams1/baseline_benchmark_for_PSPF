"""Lightweight scientific pilot tests, no external input or SMAC required."""
import pytest
from grn_baselines.contracts import HardContractError
from grn_baselines.hpo_contract import GENELINK_GRID, HPO_SEEDS
from grn_baselines.hpo_pilot import summarize_genelink, summarize_pmf, SMAC3_TRIALS


def test_grid_boundary_counts_complete():
    records = []
    for index, params in enumerate(GENELINK_GRID):
        # Highest dimension and LR are best in all three seeds.
        score = 0.1 + 0.01 * index
        records.append({"parameters": params, "per_seed": [
            {"seed": seed, "selection_AUPRC": score} for seed in HPO_SEEDS
        ]})
    result = summarize_genelink(records)
    assert result["possible_upper_boundary_pressure"] == {
        "learning_rate": True, "output_dim": True
    }
    assert result["boundary_best_seed_counts"]["output_dim_upper"] == 3


def test_grid_fails_closed_on_missing_trial_or_seed():
    rows = [{"parameters": p, "per_seed": [
        {"seed": seed, "selection_AUPRC": .1} for seed in HPO_SEEDS
    ]} for p in GENELINK_GRID]
    with pytest.raises(HardContractError):
        summarize_genelink(rows[:-1])
    rows[0]["per_seed"] = rows[0]["per_seed"][:-1]
    with pytest.raises(HardContractError):
        summarize_genelink(rows)


def test_pmf_fails_closed_on_incomplete_search():
    with pytest.raises(HardContractError):
        summarize_pmf([])
    assert SMAC3_TRIALS == 8
