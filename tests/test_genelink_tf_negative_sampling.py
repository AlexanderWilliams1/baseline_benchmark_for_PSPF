"""GENELink source-conditioned negative sampling contract."""
import numpy as np
import pytest
from grn_baselines.contracts import HardContractError
from grn_baselines.negative_sampling import sample_genelink_training_edges


def fixture():
    positives=np.array([[1,4],[1,5],[2,6]],dtype=np.int64)
    pool=np.array([[1,1],[1,7],[1,8],[1,9],[1,10],[2,2],[2,7],[2,8],[3,7],[3,8]],dtype=np.int64)
    return positives,pool


def test_native_tf_quotas_and_visibility():
    positive,pool=fixture()
    a=sample_genelink_training_edges(positive,pool,frozenset({(1,7)}),frozenset({(2,7)}),seed=17)
    edges,labels,audit=a
    negative=edges[labels==0]
    assert len(negative)==len(positive)==3
    assert (negative[:,0]==1).sum()==2
    assert (negative[:,0]==2).sum()==1
    assert not any(tuple(x) in {(1,7),(2,7),(1,1),(2,2)} for x in negative.tolist())
    assert audit["negative_sampling"]=="per_tf_count_matched_without_replacement"
    assert audit["cross_tf_fallback"] is False
    again=sample_genelink_training_edges(positive,pool,frozenset({(1,7)}),frozenset({(2,7)}),seed=17)
    np.testing.assert_array_equal(edges,again[0])
    assert audit["negative_edge_sha256"]==again[2]["negative_edge_sha256"]


def test_same_tf_insufficient_fails_closed_without_cross_tf_fallback():
    positive,pool=fixture()
    with pytest.raises(HardContractError,match="TF 1"):
        sample_genelink_training_edges(positive,pool,frozenset({(1,7),(1,8),(1,9)}),frozenset(),seed=17)


def test_no_duplicate_or_positive_reuse():
    positive,pool=fixture()
    pool=np.vstack([pool,positive])
    edges,labels,_=sample_genelink_training_edges(positive,pool,frozenset(),frozenset(),seed=42)
    assert len(set(map(tuple,edges[labels==0].tolist())))==3
    assert not set(map(tuple,edges[labels==0].tolist())) & set(map(tuple,positive.tolist()))


def test_candidate_duplicates_rejected():
    positive,pool=fixture()
    with pytest.raises(HardContractError,match="duplicates"):
        sample_genelink_training_edges(positive,np.vstack([pool,pool[:1]]),frozenset(),frozenset(),seed=17)
