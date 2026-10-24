"""Pure contract checks for the formal matched benchmark (no external inputs)."""
import pytest

from grn_baselines.contracts import HardContractError
from grn_baselines.seed_protocol import FORMAL_SEEDS, FORMAL_PROTOCOL, validate_formal_seeds


def test_formal_roster_exactly_20_and_unique():
    assert len(FORMAL_SEEDS) == 20
    assert len(set(FORMAL_SEEDS)) == 20
    assert validate_formal_seeds(list(FORMAL_SEEDS)) == FORMAL_SEEDS
    assert FORMAL_PROTOCOL == "wu-formal-v1629-matched-20seed-v1"


@pytest.mark.parametrize("mutation", [
    lambda values: values[:-1],
    lambda values: values + [42],
    lambda values: [17] + values[1:],
    lambda values: values[::-1],
    lambda values: values[:1] + [values[0]] + values[2:],
    lambda values: [str(values[0])] + values[1:],
])
def test_roster_mutations_fail_closed(mutation):
    with pytest.raises(HardContractError):
        validate_formal_seeds(mutation(list(FORMAL_SEEDS)))


def test_reporting_aggregation_is_not_hardcoded_to_three():
    import pandas as pd
    from grn_baselines.reporting import aggregate_baseline_performance, BASELINE_METHOD_ORDER
    rows = [
        {"method": method, "seed": seed, "test_AUPRC": 0.1 + index / 1000,
         "test_AUROC": 0.6 + index / 1000}
        for method in BASELINE_METHOD_ORDER
        for index, seed in enumerate(FORMAL_SEEDS)
    ]
    summary = aggregate_baseline_performance(pd.DataFrame(rows), FORMAL_SEEDS)
    assert len(summary) == 3
    assert all(row["n_runs"] == 20 and row["aggregation"] == "mean_sd_across_20_seeds" for row in summary)


def test_complete_benchmark_entry_imports_frozen_hpo_selection(monkeypatch, tmp_path):
    """Catch unresolved names before expensive formal data reconstruction."""
    from grn_baselines import runner

    class StopAtValidation(Exception):
        pass

    monkeypatch.setattr(runner, "load_config", lambda _: ({"output_dir": str(tmp_path)}, tmp_path / "config.json"))
    monkeypatch.setattr(runner, "output_dir", lambda cfg, p: tmp_path)
    monkeypatch.setattr(runner, "_require_clean_formal_output", lambda _: (_ for _ in ()).throw(StopAtValidation()))
    with pytest.raises(StopAtValidation):
        runner.run_all(tmp_path / "config.json")
