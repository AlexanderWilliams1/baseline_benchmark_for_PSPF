import numpy as np
import pytest

from grn_baselines.contracts import edge_set, reverse_edge_set
from grn_baselines.frozen_contract import load_frozen_contract


pytestmark = pytest.mark.external


def test_archived_snapshot_is_self_contained_and_complete(external_frozen_contract_root):
    historical_root = external_frozen_contract_root
    contract = load_frozen_contract(historical_root, expected_version="1.6.23")
    assert contract.snapshot_root == historical_root
    assert contract.gene_index.num_nodes == 960
    assert len(contract.gene_index.tf_ids) == 86
    assert len(contract.candidate_universe.edges) == 82474
    assert len(contract.test_eval_edges) == 8246
    assert int(contract.test_eval_labels.sum()) == 13
    assert contract.hashes["candidate_sha256"] == "4c4676ce0528c87dd4ccabbb705227e243e1584f0929f05067eed1222e21820f"


def test_complete_u_evaluation_and_stage_masks_are_preserved(external_frozen_contract_root):
    historical_root = external_frozen_contract_root
    contract = load_frozen_contract(historical_root, expected_version="1.6.23")
    expected = np.concatenate([contract.split.test, contract.candidate_universe.pools["test"].unlabeled_edges], axis=0)
    assert np.array_equal(contract.test_eval_edges, expected)
    invisible = edge_set(contract.split.calibration) | edge_set(contract.split.test) | edge_set(contract.split.quarantined)
    invisible |= reverse_edge_set(contract.split.calibration) | reverse_edge_set(contract.split.test) | reverse_edge_set(contract.split.quarantined)
    assert not edge_set(contract.final_prior.pairs).intersection(invisible)
    assert contract.final_mask_audit["invisible_pmid_count"] > 0
