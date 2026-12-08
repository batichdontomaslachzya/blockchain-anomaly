"""Established graph projections and sparse matrices on explicit graph objects."""
import networkx as nx
import numpy as np
from scipy import sparse


def project(graph, *, directed=True, relation=None, asset=None, keep_loops=False,
            node_types=None):
    """Collapse parallel edges; unknown amount makes total unknown.

    All eligible nodes, including isolates, survive. An asset layer contains
    settled transfers only. Known subtotal is separate from the complete total.
    """
    result = nx.DiGraph() if directed else nx.Graph()
    if asset is not None and relation not in (None, "settled_transfer"):
        raise ValueError("Monetary layers contain settled transfers only")
    for node, attrs in graph.nodes(data=True):
        if node_types is None or attrs.get("node_type") in node_types:
            result.add_node(node, **attrs)
    for u, v, data in graph.edges(data=True):
        if u not in result or v not in result or (u == v and not keep_loops):
            continue
        if relation is not None and data["relation"] != relation:
            continue
        if asset is not None and (
            data["relation"] != "settled_transfer" or data.get("asset") != asset
        ):
            continue
        if not result.has_edge(u, v):
            result.add_edge(u, v, multiplicity=0)
            if asset is not None:
                result[u][v].update(known_atoms=0, unknown_count=0, amount_atoms=0)
        attrs = result[u][v]
        attrs["multiplicity"] += 1
        if asset is not None:
            value = data.get("amount_atoms")
            if value is None:
                attrs["unknown_count"] += 1
            else:
                attrs["known_atoms"] += int(value)
            attrs["amount_atoms"] = (
                None if attrs["unknown_count"] else attrs["known_atoms"]
            )
    return result


def bipartite(graph):
    result = project(graph, directed=False, relation="participates",
                     node_types={"account", "transaction"})
    if not nx.is_bipartite(result):
        raise ValueError("Invalid bipartite graph")
    return result


def matrices(graph, *, asset=None):
    """Count adjacency, directed incidence, known-weight adjacency and mappings.

    The known-weight matrix alone is not a complete monetary matrix: the event
    mapping and count adjacency preserve unknown and explicit zero amounts.
    SciPy float64 weights may round large atomic values; source values stay exact.
    """
    ids = sorted(graph.nodes)
    lookup = {node: i for i, node in enumerate(ids)}
    edges = sorted(graph.edges(keys=True, data=True), key=lambda row: row[2])
    if asset is not None:
        edges = [e for e in edges if e[3]["relation"] == "settled_transfer"
                 and e[3].get("asset") == asset]
    keys = [e[2] for e in edges]
    n, m = len(ids), len(edges)
    u = np.asarray([lookup[e[0]] for e in edges], dtype=np.int64)
    v = np.asarray([lookup[e[1]] for e in edges], dtype=np.int64)
    a = sparse.coo_matrix((np.ones(m, dtype=np.int64), (u, v)), shape=(n, n)).tocsr()
    columns = np.arange(m, dtype=np.int64)
    b = sparse.coo_matrix((np.r_[-np.ones(m, dtype=np.int8), np.ones(m, dtype=np.int8)],
                           (np.r_[u, v], np.r_[columns, columns])),
                          shape=(n, m)).tocsr()
    b.eliminate_zeros()
    w = None
    if asset is not None:
        known = np.asarray([e[3].get("amount_atoms") is not None for e in edges], dtype=bool)
        values = [float(e[3]["amount_atoms"]) for e in edges
                  if e[3].get("amount_atoms") is not None]
        w = sparse.coo_matrix((values, (u[known], v[known])), shape=(n, n)).tocsr()
    return a, b, w, ids, keys
