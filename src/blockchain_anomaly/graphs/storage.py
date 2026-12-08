"""Query persisted edge tables without materializing the full graph in NetworkX."""
import json
from pathlib import Path

import networkx as nx
import numpy as np
from scipy import sparse

from .construction import connect, quote
from .temporal import predicate
from .schema import LAYERS, RELATION_TYPES


class GraphStore:
    """One corpus/view per store; selection and projection never read source labels."""

    def __init__(self, path):
        self.path = Path(path)
        self.db = connect()
        for table in ("nodes", "edges", "transactions"):
            self.db.execute(f"CREATE VIEW {table} AS SELECT * FROM "
                            f"read_parquet({quote(self.path / (table + '.parquet'))})")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.db.close()

    def rows(self, sql, params=()):
        cursor = self.db.execute(sql, params)
        cols = [d[0] for d in cursor.description]
        return [dict(zip(cols, values)) for values in cursor.fetchall()]

    @staticmethod
    def add_node(graph, key):
        network, kind, source = json.loads(key)
        graph.add_node(key, network=network, node_type=kind, source_id=source)

    def read_graph(self, where="TRUE", params=(), *, isolates=(), max_edges=50000):
        """Guard local materialization; use table/sparse APIs for full graphs."""
        rows = self.rows(f"SELECT * FROM edges WHERE ({where}) LIMIT {max_edges + 1}", params)
        if len(rows) > max_edges:
            raise ValueError("Selection too large for local graph; use table or sparse query")
        g = nx.MultiDiGraph()
        for key in isolates:
            self.add_node(g, key)
        for row in rows:
            u, v, k = row.pop("src"), row.pop("dst"), row.pop("edge_id")
            for node in (u, v):
                if node not in g:
                    self.add_node(g, node)
            g.add_edge(u, v, key=k, **row)
        return g

    def transaction(self, tx_id, *, max_edges=50000):
        nodes = self.rows("SELECT node_id FROM transactions WHERE tx_id=?", [tx_id])
        if not nodes:
            raise KeyError(tx_id)
        return self.read_graph("tx_id=?", [tx_id],
                               isolates=[n["node_id"] for n in nodes], max_edges=max_edges)

    def anchor(self, tx_id):
        rows = self.rows("SELECT slot,tx_index,block_time FROM transactions WHERE tx_id=?",
                         [tx_id])
        if not rows:
            raise KeyError(tx_id)
        return rows[0]

    def causal_predicate(self, tx_id, **kwargs):
        anchor = self.anchor(tx_id)
        where, params = predicate(anchor["slot"], anchor["tx_index"], **kwargs)
        # Exact identity of the completed anchor is evidence even when its
        # position within the slot is unavailable. Do not include its peers.
        if anchor["tx_index"] is None and kwargs.get("completed", True):
            own = "tx_id=?"
            own_params = [tx_id]
            for field, column, op in (("start_slot", "slot", ">="),
                                      ("utc_start", "block_time", ">="),
                                      ("utc_end", "block_time", "<")):
                if kwargs.get(field) is not None:
                    own += f" AND {column} {op} ?"
                    own_params.append(kwargs[field])
            where = f"(({where}) OR ({own}))"
            params += own_params
        return where, params

    def causal(self, tx_id, *, max_edges=50000, **kwargs):
        where, params = self.causal_predicate(tx_id, **kwargs)
        nodes = self.rows(f"SELECT node_id FROM transactions WHERE ({where}) "
                          f"LIMIT {max_edges + 1}", params)
        if len(nodes) > max_edges:
            raise ValueError("Selection too large; request a local window")
        return self.read_graph(where, params, isolates=[n["node_id"] for n in nodes],
                               max_edges=max_edges)

    def visible_nodes(self, ids, where, params):
        if not ids:
            return set()
        query = f"""
            SELECT src AS node_id FROM edges WHERE ({where}) AND src IN (SELECT unnest(?))
            UNION SELECT dst FROM edges WHERE ({where}) AND dst IN (SELECT unnest(?))
            UNION SELECT node_id FROM transactions WHERE ({where})
                AND node_id IN (SELECT unnest(?))
        """
        ordered = sorted(ids)
        return {r[0] for r in self.db.execute(
            query, [*params, ordered, *params, ordered, *params, ordered]).fetchall()}

    def induced(self, ids, *, where="TRUE", params=(), max_edges=50000):
        ids = sorted(self.visible_nodes(set(ids), where, params))
        return self.read_graph(f"({where}) AND src IN (SELECT unnest(?)) "
                               "AND dst IN (SELECT unnest(?))",
                               [*params, ids, ids], isolates=ids, max_edges=max_edges)

    def neighborhood(self, ids, radius=1, *, where="TRUE", params=(), relation=None,
                     max_nodes=10000, max_edges=50000):
        """Undirected radius ball, induced on original directed multigraph."""
        if radius not in (0, 1, 2):
            raise ValueError("Supported radii are 0, 1, and 2")
        nodes = self.visible_nodes(set(ids), where, params)
        if relation is not None:
            allowed = RELATION_TYPES[relation]
            nodes = {key for key in nodes if json.loads(key)[1] in allowed}
            where, params = f"({where}) AND relation=?", [*params, relation]
        if len(nodes) > max_nodes:
            raise ValueError("Neighborhood exceeds node limit")
        for _ in range(radius):
            ordered = sorted(nodes)
            neighbors = self.db.execute(
                f"SELECT dst AS node FROM edges WHERE ({where}) AND src IN (SELECT unnest(?)) "
                f"UNION SELECT src FROM edges WHERE ({where}) AND dst IN (SELECT unnest(?)) "
                f"LIMIT {max_nodes + 1}",
                [*params, ordered, *params, ordered]).fetchall()
            nodes.update(r[0] for r in neighbors)
            if len(nodes) > max_nodes:
                raise ValueError("Neighborhood exceeds node limit")
        ordered = sorted(nodes)
        return self.read_graph(f"({where}) AND src IN (SELECT unnest(?)) "
                               "AND dst IN (SELECT unnest(?))",
                               [*params, ordered, ordered], isolates=ordered,
                               max_edges=max_edges)

    def layer_edges(self, layer, *, outcome=None, batch_size=65536):
        """Stream a named semantic layer; consume the reader before another query.

        Declared and executed instructions remain distinguishable by outcome.
        A monetary layer contains only confirmed settled transfers.
        """
        relations = list(LAYERS[layer])
        where = "relation IN (SELECT unnest(?))"
        params = [relations]
        if outcome is not None:
            where += " AND outcome=?"
            params.append(outcome)
        return self.db.execute(
            f"SELECT * FROM edges WHERE {where}", params).fetch_record_batch(batch_size)

    @staticmethod
    def edge_filter(relation=None, asset=None, keep_loops=True):
        if asset is not None and relation not in (None, "settled_transfer"):
            raise ValueError("One monetary layer contains settled transfers only")
        terms, params = ["TRUE"], []
        if relation is not None or asset is not None:
            terms.append("relation=?")
            params.append(relation or "settled_transfer")
        if asset is not None:
            terms.append("asset=?")
            params.append(asset)
        if not keep_loops:
            terms.append("src<>dst")
        return " AND ".join(terms), params

    def projection(self, *, directed=True, relation=None, asset=None, keep_loops=False,
                   output=None):
        """Return a simple projection as an Arrow table or stream it to Parquet.

        Full vertex universe remains in nodes.parquet; for bipartite or monetary
        layers select account/transaction or account nodes respectively.
        """
        where, params = self.edge_filter(relation, asset, keep_loops)
        u, v = ("src", "dst") if directed else ("least(src,dst)", "greatest(src,dst)")
        weights = ""
        if asset is not None:
            weights = (", count(*)-count(amount_atoms) AS unknown_count,"
                       " coalesce(sum(amount_atoms),0) AS known_atoms,"
                       " CASE WHEN count(*)=count(amount_atoms) THEN sum(amount_atoms) END"
                       " AS amount_atoms")
        sql = (f"SELECT {u} AS source,{v} AS target,count(*) AS multiplicity{weights}"
               f" FROM edges WHERE {where} GROUP BY 1,2 ORDER BY 1,2")
        if output is not None:
            if Path(output).exists():
                raise FileExistsError(output)
            # DuckDB COPY supports the same parameterized query.
            self.db.execute(f"COPY ({sql}) TO {quote(output)} "
                            "(FORMAT PARQUET, COMPRESSION ZSTD)", params)
            return Path(output)
        return self.db.execute(sql, params).fetch_arrow_table()

    @staticmethod
    def vertex_filter(relation=None, asset=None):
        if asset is not None or relation == "settled_transfer":
            return "node_type='account'"
        if relation == "participates":
            return "node_type IN ('account','transaction')"
        return "TRUE"

    def projection_nodes(self, *, relation=None, asset=None):
        """The explicit vertex universe, including isolated vertices."""
        where = self.vertex_filter(relation, asset)
        return self.db.execute(
            f"SELECT * FROM nodes WHERE {where} ORDER BY node_id").fetch_arrow_table()

    def event_keys(self, event_rows):
        """Resolve physical edge row indices without reading all string IDs."""
        path = quote(self.path / "edges.parquet")
        return self.db.execute(f"""
            SELECT file_row_number AS event_row,edge_id
            FROM read_parquet({path},file_row_number=true)
            WHERE file_row_number IN (SELECT unnest(?)) ORDER BY event_row
        """, [list(map(int,event_rows))]).fetch_arrow_table()

    def sparse(self, *, relation=None, asset=None, keep_loops=True, indexed=False):
        """Sparse count adjacency and oriented incidence for the persisted graph.

        Returns mappings and (for one asset) known-weight and unknown-count
        CSR matrices. Weight values are float64; exact decimals are in edges.
        With indexed=True, incidence columns map to physical Parquet event rows;
        use event_keys() for IDs without materializing millions of strings.
        """
        where, params = self.edge_filter(relation, asset, keep_loops)
        node_filter = self.vertex_filter(relation, asset)
        self.db.execute(f"""
            CREATE OR REPLACE TEMP TABLE vertex_index AS
            SELECT node_id,row_number() OVER (ORDER BY node_id)-1 AS idx
            FROM nodes WHERE {node_filter}
        """)
        ids = self.db.execute(
            "SELECT node_id FROM vertex_index ORDER BY idx").fetch_arrow_table()["node_id"]
        table = "edges"
        key = "edge_id"
        if indexed:
            table = ("read_parquet(" + quote(self.path / "edges.parquet")
                     + ",file_row_number=true)")
            key = "file_row_number"
        amount = ", amount_atoms" if asset is not None else ""
        edges = self.db.execute(f"""
            SELECT e.{key}, u.idx AS source, v.idx AS target{amount}
            FROM (SELECT * FROM {table} WHERE {where}) e
            JOIN vertex_index u ON e.src=u.node_id
            JOIN vertex_index v ON e.dst=v.node_id
            ORDER BY e.{key}
        """, params).fetch_arrow_table()
        u = edges["source"].combine_chunks().to_numpy()
        v = edges["target"].combine_chunks().to_numpy()
        n, m = len(ids), len(u)
        columns = np.arange(m, dtype=np.int64)
        a = sparse.coo_matrix((np.ones(m, dtype=np.int64), (u, v)), shape=(n, n)).tocsr()
        b = sparse.coo_matrix((np.r_[-np.ones(m, dtype=np.int8), np.ones(m, dtype=np.int8)],
                               (np.r_[u, v], np.r_[columns, columns])),
                              shape=(n, m)).tocsr()
        b.eliminate_zeros()
        result = dict(adjacency=a, incidence=b, node_ids=ids)
        result["event_rows" if indexed else "edge_ids"] = edges[key]
        if asset is not None:
            import pyarrow.compute as pc
            values = edges["amount_atoms"].combine_chunks()
            known = pc.is_valid(values).to_numpy(zero_copy_only=False)
            amounts = pc.cast(pc.filter(values, known), "float64").to_numpy()
            result["known_weights"] = sparse.coo_matrix(
                (amounts, (u[known], v[known])), shape=(n, n)).tocsr()
            result["unknown_counts"] = sparse.coo_matrix(
                (np.ones((~known).sum(), dtype=np.int64), (u[~known], v[~known])),
                shape=(n, n)).tocsr()
        return result
