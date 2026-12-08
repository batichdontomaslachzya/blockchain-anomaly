"""Synthetic fixtures and independent, analytical reference values."""

from collections import Counter

import networkx as nx
import numpy as np
from scipy.spatial.distance import jaccard
from scipy.stats import ecdf, entropy


def transfer_graph():
    """One synthetic mint, amounts in atoms; E is an observed isolate."""
    graph = nx.MultiDiGraph()
    graph.add_nodes_from("ABCDE")
    graph.add_edge("A", "B", key="e1", amount=2, relation="transfer")
    graph.add_edge("A", "B", key="e2", amount=3, relation="transfer")
    graph.add_edge("B", "A", key="e3", amount=1, relation="transfer")
    graph.add_edge("B", "C", key="e4", amount=0, relation="transfer")
    graph.add_edge("C", "D", key="e5", amount=4, relation="transfer")
    return graph


def directed_projection(graph):
    """Unweighted, loop-free, unique directed pairs; preserves isolates."""
    projected = nx.DiGraph()
    projected.add_nodes_from(graph.nodes)
    projected.add_edges_from((u, v) for u, v in graph.edges() if u != v)
    return projected


def heterogeneous_graph():
    graph = nx.MultiDiGraph()
    graph.add_nodes_from([
        ("A", {"kind": "account"}), ("B", {"kind": "account"}),
        ("T", {"kind": "transaction"}), ("I", {"kind": "instruction"}),
        ("P", {"kind": "program"}),
    ])
    graph.add_edge("A", "T", relation="participates")
    graph.add_edge("B", "T", relation="participates")
    graph.add_edge("T", "I", relation="contains")
    graph.add_edge("I", "P", relation="invokes")
    graph.add_edge("A", "B", relation="transfer", amount=2)
    return graph


def temporal_events():
    """(time, ledger position, source, destination), already ordered."""
    return [(1, 0, "A", "B"), (3, 0, "B", "C"), (3, 1, "A", "C"),
            (3, 2, "C", "A"), (5, 0, "C", "B")]


def window_events(events, cutoff, width):
    """Trailing time window with lexicographic ledger cutoff for ties."""
    time, _ = cutoff
    return [event for event in events
            if time - width < event[0] and event[:2] <= cutoff]


def numerical_examples():
    rows = []

    def check(method, name, expected, actual, fixture, derivation):
        rows.append(dict(method_id=method, example=name, fixture=fixture,
                         analytical_derivation=derivation, expected=float(expected),
                         computed=float(actual)))

    graph = transfer_graph()
    simple = directed_projection(graph)
    nodes = list("ABCDE")
    fixture = "A->B:2,3; B->A:1; B->C:0; C->D:4; E isolated; one mint"
    counts = nx.adjacency_matrix(graph, nodelist=nodes, weight=None).toarray()
    weighted = nx.adjacency_matrix(graph, nodelist=nodes, weight="amount").toarray()
    keys = list(graph.edges(keys=True))
    incidence = nx.incidence_matrix(
        graph, nodelist=nodes, edgelist=keys, oriented=True
    ).toarray()
    first = keys.index(("A", "B", "e1"))
    check("adjacency", "parallel_count", 2, counts[0, 1], fixture, "two distinct arcs")
    check("adjacency", "parallel_weight", 5, weighted[0, 1], fixture, "2+3")
    check("adjacency", "zero_weight_edge_exists", 1, counts[1, 2], fixture,
          "B->C exists even though amount=0")
    check("incidence", "incidence_source", -1, incidence[0, first], fixture, "A is tail")
    check("incidence", "incidence_target", 1, incidence[1, first], fixture, "B is head")
    check("incidence", "incidence_column_sum", 0, np.max(abs(incidence.sum(axis=0))),
          fixture, "every nonloop column has -1 and +1")
    check("degree", "parallel_degree", 2, graph.out_degree("A"), fixture, "two A->B arcs")
    check("degree", "isolated_degree", 0, graph.degree("E"), fixture, "no incident arcs")
    check("degree", "zero_amount_counts", 1, graph.in_degree("C"), fixture, "one B->C arc")
    check("strength", "zero_weight_degree", 0, graph.in_degree("C", weight="amount"),
          fixture, "B->C has weight zero")
    check("strength", "out_strength", 5, graph.out_degree("A", weight="amount"),
          fixture, "2+3")
    check("density", "directed_density", 1/5, nx.density(simple), fixture, "4/(5*4)")
    check("reciprocity", "reciprocal_arcs", 1/2, nx.reciprocity(simple), fixture,
          "A->B and B->A of four arcs")
    check("components", "weak_components", 2,
          nx.number_weakly_connected_components(simple), fixture, "{A,B,C,D}; {E}")
    check("components", "strong_components", 4,
          nx.number_strongly_connected_components(simple), fixture, "{A,B}; {C}; {D}; {E}")
    paths = nx.single_source_shortest_path_length(simple, "A")
    check("shortest", "directed_hops", 3, paths["D"], fixture, "A->B->C->D")
    check("shortest", "unreachable_isolate", 0, int("E" in paths), fixture, "E unreachable")
    check("shortest", "reverse_unreachable", 0, int(nx.has_path(simple, "D", "A")),
          fixture, "D has no outgoing arc")
    check("degree_centrality", "directional_centrality", 1/4,
          nx.out_degree_centrality(simple)["A"], fixture, "one unique out-neighbor / 4")

    triangle = nx.complete_graph(3)
    check("clustering", "triangle_clustering", 1, nx.clustering(triangle, 0),
          "undirected K3", "one linked neighbor pair / one possible")
    undirected = simple.to_undirected()
    check("clustering", "projected_path_clustering", 0, nx.clustering(undirected, "B"),
          fixture, "explicit simple undirected projection; A and C not linked")
    check("laplacian", "path_algebraic_connectivity", 1,
          np.linalg.eigvalsh(nx.laplacian_matrix(nx.path_graph(3)).toarray())[1],
          "undirected path on 3 nodes", "spectrum (0,1,3)")
    check("laplacian", "disconnected_algebraic_connectivity", 0,
          np.linalg.eigvalsh(nx.laplacian_matrix(undirected).toarray())[1],
          fixture, "two components imply two zero eigenvalues")

    for name, edges, kind in (
        ("fan", [("A", "B"), ("A", "C")], "021D"),
        ("chain", [("A", "B"), ("B", "C")], "021C"),
        ("cycle", [("A", "B"), ("B", "C"), ("C", "A")], "030C"),
        ("transitive", [("A", "B"), ("B", "C"), ("A", "C")], "030T"),
    ):
        triad = nx.DiGraph(edges)
        check("triads", "triad_" + name, 1, nx.triadic_census(triad)[kind],
              str(edges), "exactly one induced three-node set of type " + kind)

    amounts = np.array([3, 1, 0])
    probabilities = amounts / amounts.sum()
    check("entropy", "entropy_equal_shares", 1, entropy([1, 1, 0], base=2),
          "shares (1/2,1/2,0)", "-2*(1/2)*log2(1/2)=1")
    check("entropy", "entropy_concentrated", 0, entropy([4, 0], base=2),
          "shares (1,0)", "-1*log2(1)=0")
    check("hhi", "hhi_fractional", 5/8, np.dot(probabilities, probabilities),
          "amounts (3,1,0)", "(3/4)^2+(1/4)^2")
    check("flow_ecdf", "ecdf_includes_zero", 1/2, ecdf([0, 1, 2, 4]).cdf.evaluate(1),
          "one-mint amounts 0,1,2,4", "2 of 4 amounts <=1")

    typed = heterogeneous_graph()
    outgoing = Counter(d["relation"] for _, _, d in typed.out_edges("A", data=True))
    types = Counter(d["relation"] for _, _, d in typed.edges(data=True))
    check("typed_degree", "typed_degree", 1, outgoing["participates"],
          "A->T, B->T, T->I, I->P, A->B", "A participates in exactly one transaction")
    check("typed_distribution", "typed_share", 2/5, types["participates"]/typed.size(),
          "A->T, B->T, T->I, I->P, A->B", "two participation edges out of five")
    bipartite = nx.Graph([("A", "T"), ("B", "T")])
    matrix = nx.bipartite.biadjacency_matrix(bipartite, ["A", "B"], ["T"]).toarray()
    check("bipartite", "bipartite_incidence", 2, matrix.sum(),
          "accounts A,B; transaction T", "two incidences")
    check("bipartite", "bipartite_valid", 1, int(nx.is_bipartite(bipartite)),
          "accounts A,B; transaction T", "all arcs cross partitions")

    events = temporal_events()
    window = window_events(events, (3, 1), 2)
    check("snapshots", "window_boundary", 2, len(window), str(events),
          "1 excluded; positions (3,0),(3,1) included; (3,2) and 5 excluded")
    previous = window_events(events, (1, 0), 2)
    before = nx.DiGraph([(e[2], e[3]) for e in previous])
    after = nx.DiGraph([(e[2], e[3]) for e in window])
    check("degree_change", "degree_delta", 0, after.out_degree("A") - before.out_degree("A"),
          str(events), "A has one outgoing edge in each window")
    check("neighborhood_change", "jaccard_disjoint", 1,
          jaccard([True, False], [False, True]), "A neighbors B then C", "intersection empty")
    check("neighborhood_change", "jaccard_empty", 0,
          jaccard([False, False], [False, False]), "two observed empty sets", "zero by convention")
    check("intervals", "same_timestamp_interval", 0, np.diff([1, 3, 3])[1],
          "times 1,3,3", "3-3=0 seconds")
    return rows
