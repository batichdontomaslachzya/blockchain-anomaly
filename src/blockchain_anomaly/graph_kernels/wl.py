"""Standard 1-WL color refinement and explicit subtree histogram feature map.

Subtree kernel: Shervashidze et al. (JMLR 2011),
https://jmlr.org/papers/v12/shervashidze11a.html
Directed, edge-labeled multiset refinement including loops and parallel edges:
https://graph-tool.skewed.de/static/docs/stable/autosummary/graph_tool.topology.weisfeiler_lehman_hash.html
"""

from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np
from sklearn.feature_extraction import DictVectorizer

REPRESENTATIONS = ("topology", "node_types", "directed_relations")
DEPTHS = (1, 2, 3, 5)


def color(signature):
    # Content-addressed encoding, not a fitted vocabulary or an object identifier.
    return sha256(repr(signature).encode("utf-8")).hexdigest()


def histograms(node_types, edges, representation, depth=5):
    """Count colors at rounds 0..depth, retaining each edge incidence.

    Input keys are used solely to index adjacency. No key enters a color signature.
    Undirected loops have two incidences; a directed loop has one in and one out.
    """
    if representation not in REPRESENTATIONS or depth < 0:
        raise ValueError("Invalid WL configuration")
    typed = representation != "topology"
    directed = representation == "directed_relations"
    adj = {node: [] for node in node_types}
    for src, dst, relation in edges:
        adj[src].append((("out", relation) if directed else (), dst))
        adj[dst].append((("in", relation) if directed else (), src))
    labels = {
        node: color(("initial", kind if typed else "vertex"))
        for node, kind in node_types.items()
    }
    counts = Counter(f"0:{label}" for label in labels.values())
    for round_number in range(1, depth + 1):
        labels = {
            node: color((labels[node], tuple(sorted(
                (tag, labels[neighbor]) for tag, neighbor in neighbors
            ))))
            for node, neighbors in adj.items()
        }
        counts.update(f"{round_number}:{label}" for label in labels.values())
    return counts


def at_depth(counts, depth):
    return {key: value for key, value in counts.items() if int(key.split(":", 1)[0]) <= depth}


def vectorize(train, others):
    """Fit the feature dictionary on train only; unseen coordinates map to zero."""
    encoder = DictVectorizer(sparse=True, dtype=np.float32, sort=True)
    train_matrix = encoder.fit_transform(train).tocsr()
    matrices = {"train": train_matrix}
    for name, documents in others.items():
        matrices[name] = encoder.transform(documents).tocsr()
    return encoder, matrices


def raw_signature(counts):
    return tuple(sorted(counts.items()))


def csr_signatures(matrix):
    matrix = matrix.tocsr(copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    return [
        tuple(zip(matrix.indices[a:b].tolist(), matrix.data[a:b].tolist()))
        for a, b in zip(matrix.indptr[:-1], matrix.indptr[1:])
    ]


def distinguishability(signatures, labels):
    """Finite-sample majority-per-equivalence-class bound, not an isomorphism test."""
    groups = defaultdict(Counter)
    for signature, label in zip(signatures, labels, strict=True):
        groups[signature][int(label)] += 1
    if not groups:
        raise ValueError("Empty cohort")
    mixed = [counts for counts in groups.values() if len(counts) > 1]
    n = sum(sum(counts.values()) for counts in groups.values())
    correct = sum(max(counts.values()) for counts in groups.values())
    return dict(
        objects=n,
        unique_representations=len(groups),
        mixed_label_groups=len(mixed),
        mixed_label_objects=sum(sum(counts.values()) for counts in mixed),
        unavoidable_errors=n - correct,
        accuracy_upper_bound=correct / n,
    )
