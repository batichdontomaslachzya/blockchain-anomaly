"""Established local graph measures. Counts describe observations only."""
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
from math import fsum, log2
from statistics import median

import networkx as nx
import numpy as np

from ..graphs.projections import project
from ..graphs.schema import RELATION_TYPES

NODE_TYPES = ("account", "transaction", "instruction", "program", "asset", "pool")
TRIADS = ("021D", "021U", "021C", "030T", "030C", "111D", "111U", "120D",
          "120U", "120C", "201", "210", "300", "003", "012", "102")
MAX_PATH_N = 128
MAX_MOTIF_N = 64
MAX_SPECTRAL_N = 64


def shares(values):
    total = sum(values)
    if not values or total <= 0:
        return None, None
    p = [v / total for v in values if v > 0]
    return -fsum(v * log2(v) for v in p), fsum(v * v for v in p)


def structural(g, simple=None):
    s = project(g) if simple is None else simple
    n, m = len(g), g.number_of_edges()
    pairs = len(set(g.edges()))
    return dict(
        struct_nodes=n, struct_edges=m, struct_pairs=s.number_of_edges(),
        struct_parallel_events=m-pairs, struct_loops=nx.number_of_selfloops(g),
        struct_max_in_degree=max((v for _, v in g.in_degree()), default=0),
        struct_max_out_degree=max((v for _, v in g.out_degree()), default=0),
        struct_max_in_centrality=max((v for _, v in s.in_degree()), default=0)/(n-1)
        if n > 1 else None,
        struct_max_out_centrality=max((v for _, v in s.out_degree()), default=0)/(n-1)
        if n > 1 else None,
        struct_max_neighbors=max((len(set(s.predecessors(v)) | set(s.successors(v)))
                                  for v in s), default=0),
        struct_density=nx.density(s) if n > 1 else None,
        struct_reciprocity=nx.reciprocity(s) if s.number_of_edges() else None,
    )


def connectivity(g, expensive=False, simple=None):
    s = project(g) if simple is None else simple
    n = len(s)
    weak = list(nx.weakly_connected_components(s))
    strong = list(nx.strongly_connected_components(s))
    result = dict(conn_weak_components=len(weak), conn_strong_components=len(strong),
                  conn_largest_weak_fraction=max(map(len, weak), default=0)/n if n else None,
                  conn_largest_strong_fraction=max(map(len, strong), default=0)/n if n else None,
                  conn_reachable_fraction=None, conn_mean_reachable_distance=None,
                  conn_max_radius1=None, conn_max_radius2=None)
    if expensive and 0 < n <= MAX_PATH_N:
        reach = distance = 0
        for source, lengths in nx.all_pairs_shortest_path_length(s):
            reach += len(lengths)-1
            distance += sum(lengths.values())
        undirected = s.to_undirected()
        result.update(
            conn_reachable_fraction=reach/(n*(n-1)) if n>1 else None,
            conn_mean_reachable_distance=distance/reach if reach else None,
            conn_max_radius1=max(dict(undirected.degree()).values(), default=0),
            conn_max_radius2=max(len(nx.single_source_shortest_path_length(
                undirected, v, cutoff=2))-1 for v in undirected))
    return result


FIN_NAMES = ("event_count", "known_count", "unknown_count", "known_volume_atoms",
             "volume_atoms", "max_in_strength_atoms", "max_out_strength_atoms",
             "min_atoms", "max_atoms", "mean_atoms", "median_atoms", "amount_entropy",
             "amount_hhi", "recipient_entropy", "recipient_hhi", "distinct_recipients",
             "distinct_senders")


def financial(g):
    layers = defaultdict(list)
    for u,v,d in g.edges(data=True):
        if d.get("relation") == "settled_transfer" and d.get("asset") is not None:
            layers[d["asset"]].append((u,v,d.get("amount_atoms")))
    return financial_layers(layers)


def financial_layers(layers):
    result = {}
    for asset, events in layers.items():
        known = [int(w) for _,_,w in events if w is not None]
        complete = len(known)==len(events)
        incoming, outgoing = Counter(), Counter()
        for u,v,w in events:
            if w is not None:
                incoming[v] += int(w)
                outgoing[u] += int(w)
        with localcontext() as context:
            context.prec = 50
            exact_median = median([Decimal(w) for w in known]) if complete else None
        h, hhi = shares(known) if complete else (None,None)
        rh, rhhi = shares(list(incoming.values())) if complete else (None,None)
        result[asset] = dict(
            event_count=len(events), known_count=len(known),
            unknown_count=len(events)-len(known),
            known_volume_atoms=sum(known) if known else None,
            volume_atoms=sum(known) if complete else None,
            max_in_strength_atoms=max(incoming.values()) if complete else None,
            max_out_strength_atoms=max(outgoing.values()) if complete else None,
            min_atoms=min(known) if complete else None, max_atoms=max(known) if complete else None,
            mean_atoms=sum(known)/len(known) if complete else None,
            median_atoms=exact_median,
            amount_entropy=h, amount_hhi=hhi, recipient_entropy=rh, recipient_hhi=rhhi,
            distinct_recipients=len({v for _,v,_ in events}),
            distinct_senders=len({u for u,_,_ in events}))
    return result


def heterogeneous(g):
    types = Counter(d.get("node_type") for _,d in g.nodes(data=True))
    rel = Counter()
    incoming, outgoing = defaultdict(Counter), defaultdict(Counter)
    programs = Counter()
    for u,v,d in g.edges(data=True):
        r = d["relation"]
        rel[r] += 1
        incoming[r][v] += 1
        outgoing[r][u] += 1
        if r == "invokes":
            programs[v] += 1
    result = {"hetero_nodes_"+k:types[k] for k in NODE_TYPES}
    for r in RELATION_TYPES:
        result.update({"hetero_edges_"+r:rel[r],
                       "hetero_max_in_"+r:max(incoming[r].values(),default=0),
                       "hetero_max_out_"+r:max(outgoing[r].values(),default=0)})
    result["hetero_edge_entropy"] = shares(list(rel.values()))[0]
    result["hetero_program_hhi"] = shares(list(programs.values()))[1]
    return result


def motifs(g, expensive=False, simple=None):
    s = project(g) if simple is None else simple
    census = nx.triadic_census(s) if expensive and len(s)<=MAX_MOTIF_N else {}
    return {"motif_"+k:census.get(k) for k in TRIADS}


def spectral(g, expensive=False, simple=None):
    s = project(g) if simple is None else simple
    result = dict(spectral_radius=None, spectral_algebraic_connectivity=None,
                  spectral_laplacian_max=None, spectral_normalized_laplacian_max=None)
    n = len(s)
    if not expensive or not 0 < n <= MAX_SPECTRAL_N:
        return result
    a = nx.to_numpy_array(s, dtype=float)
    u = s.to_undirected()
    l = nx.laplacian_matrix(u).toarray()
    nl = nx.normalized_laplacian_matrix(u).toarray()
    result.update(spectral_radius=float(max(abs(np.linalg.eigvals(a)))),
                  spectral_algebraic_connectivity=(
                      0.0 if not nx.is_connected(u) else
                      max(0.0,float(np.linalg.eigvalsh(l)[1]))) if n>1 else None,
                  spectral_laplacian_max=max(0.0,float(np.linalg.eigvalsh(l)[-1])),
                  spectral_normalized_laplacian_max=max(
                      0.0,float(np.linalg.eigvalsh(nl)[-1])))
    return result
