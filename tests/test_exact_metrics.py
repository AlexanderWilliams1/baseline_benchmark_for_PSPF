import numpy as np
import pytest

from grn_baselines.evaluation.exact_metrics import metric_row


def test_golden_metrics_and_stable_tie_ordering():
    row = metric_row(np.array([1, 0, 1, 0, 0]), np.array([0.5, 0.9, 0.5, 0.1, 0.1]), "gold", "test", 3)
    assert row["AUPRC"] == pytest.approx(2.0 / 3.0, abs=1e-15)
    assert row["AUROC"] == pytest.approx(2.0 / 3.0, abs=1e-15)
    assert row["precision_at_k"] == pytest.approx(2.0 / 3.0, abs=1e-15)
    tie = metric_row(np.array([1, 0, 1, 0]), np.array([0.8, 0.8, 0.2, 0.2]), "tie", "test", 2)
    assert tie["AUPRC"] == pytest.approx(0.5, abs=1e-15)
    assert tie["AUROC"] == pytest.approx(0.5, abs=1e-15)
    assert tie["precision_at_k"] == pytest.approx(0.5, abs=1e-15)
