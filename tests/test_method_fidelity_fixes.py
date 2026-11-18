"""Method-fidelity regression checks; no external scientific inputs needed."""
import numpy as np
import pytest
import torch
from grn_baselines.pmf_prior_metric import native_prior_aupr
from grn_baselines.contracts import HardContractError
from grn_baselines.methods.genelink_adapter import _score
from grn_baselines.reporting import _seed_metric_row


def test_pmf_prior_metric_is_trapezoid_not_sklearn_average_precision():
    from sklearn.metrics import average_precision_score
    y = np.array([1, 0, 1, 0], dtype=np.int64)
    s = np.array([0.8, 0.7, 0.6, 0.2], dtype=float)
    native = native_prior_aupr(y, s)
    assert native == pytest.approx((1 + (2 / 3 + 0.5) / 2) / 2, abs=1e-12)
    assert native != pytest.approx(average_precision_score(y, s), abs=1e-8)


def test_pmf_reporting_does_not_require_fabricated_development_auprc():
    result = {
        "method": "PMF-GRN", "seed": 17,
        "adapter": {"development_selection": {
            "selected_epoch": 100, "best_development_AUPRC": "NA"}},
        "test": {"AUPRC": 0.1, "AUROC": 0.6, "evaluation_sha256": "frozen"},
    }
    row = _seed_metric_row(result)
    assert row["selected_epoch"] == 100
    assert row["best_development_AUPRC"] == "NA"


def test_native_genelink_inference_rng_pinned_without_changing_vendor():
    class StochasticNative(torch.nn.Module):
        def forward(self, feature, adjacency, edges):
            return torch.nn.functional.dropout(
                torch.ones((len(edges), 2)), p=0.4
            )
    model = StochasticNative()
    edges = torch.zeros((512, 2), dtype=torch.long)
    kwargs = dict(feature=torch.zeros((2, 2)), adjacency=torch.eye(2).to_sparse(),
                  edges=edges, batch_size=64, score_seed=17)
    x = _score(model, **kwargs)
    y = _score(model, **kwargs)
    assert np.array_equal(x, y)


def test_invalid_prior_gold_standard_rejected():
    with pytest.raises(HardContractError):
        native_prior_aupr(np.array([0, 0]), np.array([0.3, 0.2]))
