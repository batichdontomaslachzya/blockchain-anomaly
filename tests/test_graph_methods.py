import math

from blockchain_anomaly.graph_methods.examples import numerical_examples


def test_analytic_examples():
    rows = numerical_examples()
    assert len(rows) >= 20
    assert len({row["example"] for row in rows}) == len(rows)
    for row in rows:
        assert math.isclose(row["expected"], row["computed"], abs_tol=1e-10), row


def test_required_edge_cases():
    rows = {r["example"]: r for r in numerical_examples()}
    for name in ("parallel_count", "zero_weight_degree", "isolated_degree", "weak_components",
                 "strong_components", "typed_degree", "bipartite_incidence", "window_boundary"):
        assert name in rows


def test_catalog_is_complete_and_feasibility_covers_each_method():
    from blockchain_anomaly.graph_methods.catalog import catalog, feasibility

    rows = catalog()
    ids = {row["method_id"] for row in rows}
    assert len(ids) == len(rows) == 27
    assert sum(row["category"] == "representation" for row in rows) == 6
    assert all(all(str(value).strip() for value in row.values()) for row in rows)
    decisions = feasibility()
    assert ids <= {row["method_id"] for row in decisions}
    assert len({row["method_id"] for row in decisions}) == len(decisions)
    assert {row["method_id"] for row in numerical_examples()} <= ids


def test_projection_and_cutoff():
    from blockchain_anomaly.graph_methods.examples import (
        directed_projection,
        temporal_events,
        transfer_graph,
        window_events,
    )

    graph = transfer_graph()
    graph.add_edge("A", "A", key="loop", amount=0)
    projected = directed_projection(graph)
    assert set(projected) == set(graph)
    assert not projected.has_edge("A", "A")
    assert projected.number_of_edges() == 4
    assert projected.has_edge("B", "C")
    assert window_events(temporal_events(), (3, 1), 2) == [
        (3, 0, "B", "C"), (3, 1, "A", "C")
    ]
