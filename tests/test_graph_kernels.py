"""Regression checks for WL invariance, multiplicity and inductive features."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from blockchain_anomaly.graph_kernels.audit import audited_metrics, audit_threshold
from blockchain_anomaly.graph_kernels.experiment import metrics, validate_candidate
from blockchain_anomaly.graph_kernels.graphs import read_graphs
from blockchain_anomaly.graph_kernels.models import model_matrices
from blockchain_anomaly.graph_kernels.wl import (
    REPRESENTATIONS, at_depth, csr_signatures, distinguishability, histograms,
    raw_signature, vectorize,
)


@pytest.mark.parametrize("representation", REPRESENTATIONS)
def test_relabeling_and_order_invariance(representation):
    nodes = {"a": "account", "b": "transaction", "c": "instruction"}
    edges = [("a", "b", "participates"), ("b", "c", "contains"),
             ("a", "b", "participates")]
    mapping = {"a": "unrelated-id-3", "b": "unrelated-id-2", "c": "unrelated-id-1"}
    renamed = {mapping[k]: v for k, v in reversed(list(nodes.items()))}
    renamed_edges = [(mapping[a], mapping[b], r) for a, b, r in reversed(edges)]
    actual = histograms(nodes, edges, representation)
    assert actual == histograms(renamed, renamed_edges, representation)
    assert sum(actual.values()) == len(nodes) * 6


@pytest.mark.parametrize("representation", REPRESENTATIONS)
def test_parallel_edges_and_loops_not_discarded(representation):
    nodes = {"a": "account", "b": "transaction"}
    edge = ("a", "b", "participates")
    single = histograms(nodes, [edge], representation)
    assert single != histograms(nodes, [edge, edge], representation)
    assert single != histograms(nodes, [edge, ("a", "a", "settled_transfer")],
                                representation)


def test_direction_relation_and_type_information():
    nodes = {"a": "account", "b": "transaction"}
    forward = [("a", "b", "participates")]
    reverse = [("b", "a", "participates")]
    other = [("a", "b", "contains")]
    different_types = {"a": "account", "b": "account"}
    for rep in ("topology", "node_types"):
        assert histograms(nodes, forward, rep) == histograms(nodes, reverse, rep)
        assert histograms(nodes, forward, rep) == histograms(nodes, other, rep)
    assert histograms(nodes, forward, "topology") == histograms(
        different_types, forward, "topology")
    assert histograms(nodes, forward, "node_types") != histograms(
        different_types, forward, "node_types")
    assert histograms(nodes, forward, "directed_relations") != histograms(
        nodes, reverse, "directed_relations")
    assert histograms(nodes, forward, "directed_relations") != histograms(
        nodes, other, "directed_relations")


def test_wl_collision_not_isomorphism():
    nodes = {i: "account" for i in range(6)}
    cycle = [(i, (i+1) % 6, "settled_transfer") for i in range(6)]
    triangles = [(i, 3*(i//3)+(i+1) % 3, "settled_transfer") for i in range(6)]
    # Connected C6 and two disconnected triangles are nonisomorphic, but 1-WL
    # cannot distinguish these regular graphs.
    a = histograms(nodes, cycle, "topology")
    b = histograms(nodes, triangles, "topology")
    assert a == b
    report = distinguishability([raw_signature(a), raw_signature(b)], [0, 1])
    assert report["unique_representations"] == 1
    assert report["mixed_label_groups"] == 1
    assert report["accuracy_upper_bound"] == .5


def test_train_only_vocabulary_and_full_kernel_normalization():
    train = [{"0:a": 3, "1:b": 4}]
    val = [{"0:a": 3, "1:unseen": 4}]
    encoder, matrices = vectorize(train, {"validation": val})
    assert set(encoder.vocabulary_) == {"0:a", "1:b"}
    assert sparse.isspmatrix_csr(matrices["validation"])
    assert matrices["validation"].nnz == 1
    assert csr_signatures(matrices["validation"])[0] != csr_signatures(matrices["train"])[0]
    normalized = model_matrices(matrices, "svm",
                                norms={"train": np.array([5.]), "validation": np.array([5.])})
    assert (normalized["train"] @ normalized["validation"].T).toarray()[0, 0] == pytest.approx(9/25)
    assert at_depth({"0:a": 1, "2:b": 1}, 1) == {"0:a": 1}


def test_empirical_bound_and_validation_rank():
    report = distinguishability(["a", "a", "a", "b", "c"], [0, 0, 1, 1, 1])
    assert report == dict(objects=5, unique_representations=3, mixed_label_groups=1,
                          mixed_label_objects=3, unavoidable_errors=1, accuracy_upper_bound=.8)
    candidate = dict(average_precision=.8, f1=.7, depth=2, representation="node_types")
    assert validate_candidate(dict(candidate, depth=1)) > validate_candidate(candidate)
    assert validate_candidate(dict(candidate, average_precision=.81, depth=5)) > (
        validate_candidate(candidate)
    )
    score = metrics([0, 0, 1, 1], [-2, 1, 2, -1], 0)
    assert (score["tn"], score["fp"], score["fn"], score["tp"]) == (1, 1, 1, 1)


def test_frozen_reader_preserves_duplicates_and_isolated_anchor(tmp_path):
    path = tmp_path / "full"
    path.mkdir()
    tx = json.dumps(["net", "transaction", "tx"])
    isolated = json.dumps(["net", "transaction", "isolated"])
    account = json.dumps(["net", "account", "a"])
    pd.DataFrame({"tx_id": ["t", "i"], "node_id": [tx, isolated]}).to_parquet(
        path / "transactions.parquet", index=False)
    pd.DataFrame({"tx_id": ["t", "t", "outside"], "src": [account]*3,
                  "dst": [tx]*3, "relation": ["participates"]*3}).to_parquet(
        path / "edges.parquet", index=False)
    graphs = {key: (nodes, edges) for key, nodes, edges
              in read_graphs(tmp_path, [path], ["t", "i"])}
    assert graphs["t"] == ({account: "account", tx: "transaction"},
                           [(account, tx, "participates")]*2)
    assert graphs["i"] == ({isolated: "transaction"}, [])
    with pytest.raises(ValueError, match="Missing graph anchors"):
        list(read_graphs(tmp_path, [path], ["missing"]))


def test_independent_metric_audit_with_tied_scores():
    y = np.array([0, 1, 0, 1])
    score = np.array([.8, .8, .2, .1])
    threshold = audit_threshold(y, score)
    assert threshold == .1
    result = audited_metrics(y, score, threshold)
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (0, 2, 0, 2)
    assert result["f1"] == pytest.approx(2/3)


def test_catboost_frequency_filter_uses_train_only():
    train = sparse.csr_matrix([[1, 0, 1], [2, 1, 0], [3, 0, 0]])
    val = sparse.csr_matrix([[0, 10, 10]])
    projected = model_matrices({"train": train, "validation": val}, "catboost")
    assert projected["train"].shape == (3, 1)
    assert projected["validation"].nnz == 0
