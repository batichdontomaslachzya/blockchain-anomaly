"""Read only frozen graph tables, one transaction multigraph at a time."""

from itertools import groupby
import json

import duckdb
import pandas as pd

from ..graphs.schema import RELATION_TYPES


def batches(cursor):
    while rows := cursor.fetchmany(4096):
        yield from rows


def vertex_type(key):
    # Existing node-key schema is [network, kind, source_id]; only kind is a label.
    _, kind, _ = json.loads(key)
    return kind


def read_graphs(root, corpus_paths, ids):
    """Yield (tx_id, node types, edge triples), preserving every persisted edge."""
    remaining = set(ids)
    if len(remaining) != len(ids):
        raise ValueError("Duplicate requested transaction")
    for path in corpus_paths:
        with duckdb.connect(config={"threads": 2, "memory_limit": "768MB"}) as db:
            db.register("selected", pd.DataFrame({"tx_id": sorted(ids)}))
            anchors = db.execute(
                """SELECT t.tx_id, t.node_id FROM read_parquet(?) t
                   JOIN selected s USING(tx_id) ORDER BY t.tx_id""",
                [str(path / "transactions.parquet")],
            ).fetchall()
            anchor_map = dict(anchors)
            if len(anchor_map) != len(anchors) or not set(anchor_map).issubset(remaining):
                raise ValueError("Duplicate graph anchor across corpus tables")
            if not anchors:
                continue
            db.register("anchors", pd.DataFrame({"tx_id": list(anchor_map)}))
            cursor = db.execute(
                """SELECT e.tx_id, e.src, e.dst, e.relation
                   FROM read_parquet(?) e JOIN anchors a USING(tx_id)
                   ORDER BY e.tx_id""",
                [str(path / "edges.parquet")],
            )
            for tx_id, rows in groupby(batches(cursor), key=lambda row: row[0]):
                anchor = anchor_map.pop(tx_id)
                nodes = {anchor: vertex_type(anchor)}
                edges = []
                for _, src, dst, relation in rows:
                    if relation not in RELATION_TYPES:
                        raise ValueError(f"Unknown relation: {relation}")
                    for endpoint in (src, dst):
                        if endpoint not in nodes:
                            nodes[endpoint] = vertex_type(endpoint)
                    edges.append((src, dst, relation))
                remaining.remove(tx_id)
                yield tx_id, nodes, edges
            for tx_id, anchor in anchor_map.items():
                remaining.remove(tx_id)
                yield tx_id, {anchor: vertex_type(anchor)}, []
    if remaining:
        raise ValueError(f"Missing graph anchors: {len(remaining)}")
