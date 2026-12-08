"""Build isolated graph corpora and compact structural validation reports."""
import argparse
import csv
import hashlib
import json
import threading
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import psutil

from .construction import construct
from .storage import GraphStore
from .temporal import validate_slice
from .validation import scalar, validate, validate_mask_pair


class PeakMemory:
    """Sample process RSS; includes native DuckDB and NumPy allocations."""
    def __init__(self):
        self.process = psutil.Process()
        self.stop = threading.Event()
        self.peak = self.process.memory_info().rss

    def sample(self):
        while not self.stop.wait(0.01):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self):
        self.worker = threading.Thread(target=self.sample, daemon=True)
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.worker.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def hashes(path):
    out = {}
    for file in sorted(Path(path).glob("*.parquet")):
        with file.open("rb") as stream:
            out[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return out


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def inputs(real_root, synthetic_root, corpus_summary):
    for name in ("research", "independent"):
        yield dict(corpus=name, mode="full", split="reference" if name == "research"
                   else "independent", source=Path(real_root) / name)
    with Path(corpus_summary).open(encoding="utf-8", newline="") as file:
        records = list(csv.DictReader(file))
    if len(records) != 6 or len({r["corpus_id"] for r in records}) != 6:
        raise ValueError("Expected six distinct synthetic corpus IDs")
    for record in records:
        root = Path(synthetic_root) / record["corpus_id"]
        views = {"full": root / "full" / "observed"}
        for mode in ("events", "fields"):
            for rate in (10, 25, 50):
                name = f"{mode}-{rate}"
                views[name] = root / "observations" / name / "observed"
        for mode, source in views.items():
            yield dict(corpus=record["corpus_id"], mode=mode, split=record["split"],
                       source=source)


def summarize(store, identity):
    db = store.db
    node_types = store.rows("SELECT node_type,count(*) AS vertices FROM nodes "
                            "GROUP BY 1 ORDER BY 1")
    edge_types = store.rows("SELECT relation,count(*) AS edges FROM edges "
                            "GROUP BY 1 ORDER BY 1")
    total_nodes = sum(r["vertices"] for r in node_types)
    total_edges = sum(r["edges"] for r in edge_types)
    base = dict(identity, vertices=total_nodes, edges=total_edges)
    aggregate = store.rows("""
        SELECT count(*) AS transactions,
            count(*)-count(block_time) AS unknown_block_time,
            count(*)-count(tx_index) AS unknown_position
        FROM transactions
    """)[0]
    transfer = store.rows("""
        SELECT count(*) AS transfer_edges,count(*)-count(amount_atoms) AS unknown_weights,
            count(*) FILTER(WHERE amount_atoms=0) AS zero_weights,
            count(*) FILTER(WHERE asset IS NULL) AS unknown_asset,
            count(*) FILTER(WHERE src=dst) AS transfer_loops
        FROM edges WHERE relation='settled_transfer'
    """)[0]
    parallel = scalar(db, """
        SELECT coalesce(sum(n-1),0) FROM
            (SELECT count(*) n FROM edges GROUP BY src,dst,relation)
    """)
    monetary_parallel = scalar(db, """
        SELECT coalesce(sum(n-1),0) FROM (SELECT count(*) n FROM edges
            WHERE relation='settled_transfer' GROUP BY src,dst)
    """)
    base.update(aggregate, **transfer, parallel_events=int(parallel),
                transfer_parallel_events=int(monetary_parallel),
                loops=scalar(db, "SELECT count(*) FROM edges WHERE src=dst"))
    projections = []
    for name, where, undirected, types in (
        ("simple_directed", "src<>dst", False, None),
        ("simple_undirected", "src<>dst", True, None),
        ("settled_transfer", "relation='settled_transfer' AND src<>dst", False,
         ("account",)),
        ("bipartite", "relation='participates' AND src<>dst", True,
         ("account", "transaction")),
        ("native_weighted", "relation='settled_transfer' AND asset='native' AND src<>dst",
         False, ("account",)),
    ):
        u, v = ("least(src,dst)", "greatest(src,dst)") if undirected else ("src", "dst")
        count = scalar(db, f"SELECT count(*) FROM (SELECT {u},{v} FROM edges "
                       f"WHERE {where} GROUP BY 1,2)")
        vertices = sum(r["vertices"] for r in node_types
                       if types is None or r["node_type"] in types)
        events = scalar(db, f"SELECT count(*) FROM edges WHERE {where}")
        projections.append(dict(identity, projection=name, vertices=vertices,
                                unique_edges=count, original_events=events,
                                collapsed_events=events-count))
    return (base, [dict(identity, **r) for r in node_types],
            [dict(identity, **r) for r in edge_types], projections)


def temporal_checks(store):
    row = store.rows("""
        SELECT tx_id,node_id,slot,tx_index,block_time FROM transactions
        WHERE slot IS NOT NULL AND tx_index IS NOT NULL
        ORDER BY slot,tx_index,tx_id LIMIT 1 OFFSET 10
    """)[0]
    start = perf_counter()
    tx = store.transaction(row["tx_id"])
    tx_seconds = perf_counter()-start
    start = perf_counter()
    causal = store.causal(row["tx_id"], start_slot=row["slot"])
    causal_seconds = perf_counter()-start
    after = list(causal.edges(data=True))
    validate_slice([data for _, _, data in after], row["slot"], row["tx_index"])
    before = store.causal(row["tx_id"], start_slot=row["slot"], completed=False)
    validate_slice([data for _, _, data in before.edges(data=True)],
                   row["slot"], row["tx_index"], completed=False)
    assert all(data["tx_id"] != row["tx_id"] for _, _, data in before.edges(data=True))
    assert set(tx.edges(keys=True)).issubset(causal.edges(keys=True))
    where, params = store.causal_predicate(row["tx_id"], start_slot=row["slot"])
    timings = {}
    for radius in (1, 2):
        start = perf_counter()
        local = store.neighborhood([row["node_id"]], radius, where=where, params=params)
        timings[f"radius_{radius}_seconds"] = perf_counter()-start
        validate_slice([data for _, _, data in local.edges(data=True)],
                       row["slot"], row["tx_index"])
        assert set(local.edges(keys=True)).issubset(causal.edges(keys=True))
        assert set(local.edges(keys=True)) == set(causal.subgraph(local.nodes).edges(keys=True))
    utc_anchor = row
    if row["block_time"] is None:
        candidates = store.rows("""
            SELECT tx_id,slot,tx_index,block_time FROM transactions
            WHERE block_time IS NOT NULL AND slot IS NOT NULL AND tx_index IS NOT NULL
            ORDER BY slot,tx_index,tx_id LIMIT 1
        """)
        utc_anchor = candidates[0] if candidates else None
    utc_checked = utc_anchor is not None
    if utc_checked:
        start_utc = utc_anchor["block_time"]-timedelta(seconds=1)
        end_utc = utc_anchor["block_time"]+timedelta(microseconds=1)
        utc = store.causal(utc_anchor["tx_id"], utc_start=start_utc, utc_end=end_utc)
        validate_slice([data for _, _, data in utc.edges(data=True)],
                       utc_anchor["slot"], utc_anchor["tx_index"])
        assert all(start_utc <= d["block_time"] < end_utc for _, _, d in utc.edges(data=True))
    # Local sparse consistency is independent of the SQL projection implementation.
    from .projections import matrices
    a, b, _, ids, keys = matrices(tx)
    assert a.sum() == tx.number_of_edges() == len(keys)
    assert b.shape == (len(ids), len(keys)) and (b.sum(axis=0) == 0).all()
    return dict(causal_slice=True, before_execution=True, radius_one_two=True,
                utc_window=utc_checked, utc_alternate_known_anchor=utc_anchor is not row,
                local_sparse=True, own_events=True,
                sampled_tx_edges=tx.number_of_edges(), causal_edges=len(after),
                transaction_seconds=tx_seconds, causal_seconds=causal_seconds, **timings)


def run(output, reports, real_root, synthetic_root, corpus_summary):
    output, reports = Path(output), Path(reports)
    if output.exists() or reports.exists():
        raise FileExistsError("Output and reports must be new directories")
    output.mkdir(parents=True)
    reports.mkdir(parents=True)
    rows, nodes, edges, projections, performance, validations, temporal = (
        [], [], [], [], [], [], [])
    records = list(inputs(real_root, synthetic_root, corpus_summary))
    networks = {}
    for record in records:
        source = record["source"]
        identity = {k: record[k] for k in ("corpus", "mode", "split")}
        path = output / record["corpus"] / record["mode"]
        start = perf_counter()
        with PeakMemory() as memory:
            construct(source, path)
            elapsed = perf_counter()-start
            with GraphStore(path) as store:
                checks = validate(store, source)
                network = scalar(store.db, "SELECT DISTINCT network FROM transactions")
                assert networks.setdefault(record["corpus"], network) == network
                summary, n, e, p = summarize(store, identity)
                times = temporal_checks(store)
                # Cross-check full native sparse layer on one graph per corpus.
                if record["mode"] == "full":
                    m = store.sparse(asset="native")
                    count = scalar(store.db, "SELECT count(*) FROM edges WHERE "
                                   "relation='settled_transfer' AND asset='native'")
                    assert m["adjacency"].sum() == count
                    assert len(m["edge_ids"]) == count
                    assert m["incidence"].shape[1] == count
                    assert (m["incidence"].sum(axis=0) == 0).all()
                    checks["native_sparse"] = True
                    del m
        summary["bytes"] = sum(f.stat().st_size for f in path.glob("*.parquet"))
        rows.append(summary)
        nodes.extend(n)
        edges.extend(e)
        projections.extend(p)
        validations.append(dict(identity, checks=checks, sha256=hashes(path)))
        timing = {k: v for k, v in times.items() if k.endswith("_seconds")}
        temporal.append(dict(identity, **{k: v for k, v in times.items()
                                          if not k.endswith("_seconds")}))
        performance.append(dict(identity, construction_seconds=elapsed,
                                total_seconds=perf_counter()-start,
                                peak_rss_bytes=memory.peak, **timing))
        print(identity["corpus"], identity["mode"], summary["vertices"], summary["edges"],
              f"{elapsed:.2f}s", flush=True)
        # Keep completed measurements available if an external interruption occurs.
        for name, content in (("graph_summary", rows), ("node_type_distribution", nodes),
                              ("edge_type_distribution", edges),
                              ("projection_summary", projections),
                              ("graph_performance", performance)):
            write_csv(reports / (name + ".csv"), content)
        write_json(reports / "graph_validation.json", {"corpora": validations})
        write_json(reports / "temporal_validation.json", {"corpora": temporal})
    # One bounded representative replay, including the masked input semantics.
    sample = records[-1]
    with TemporaryDirectory(dir=output) as tmp:
        reproduced = construct(sample["source"], Path(tmp) / "replay")
        expected = output / sample["corpus"] / sample["mode"]
        replay = hashes(reproduced) == hashes(expected)
        if not replay:
            raise ValueError("Representative deterministic replay differs")
    for item in validations:
        assert hashes(output / item["corpus"] / item["mode"]) == item["sha256"]
    result = {"corpora": validations, "replay": dict(corpus=sample["corpus"],
              mode=sample["mode"], identical_sha256=replay),
              "all_manifest_hashes_verified": True}
    audit_masks(output, result)
    synthetic = {v for k, v in networks.items() if k not in ("research", "independent")}
    assert len(synthetic) == 6 and not synthetic & {networks["research"], networks["independent"]}
    result["corpus_isolation"] = dict(distinct_synthetic_networks=6,
        separate_real_stores=2, all_44_views_preserve_split_and_network=True)
    prior = Path(corpus_summary).with_name("scenario_validation.json")
    if prior.is_file():
        result["previous_synthetic_manifest_files_unchanged"] = verify_previous_manifest(
            synthetic_root, prior)
    result["research_full_sparse"] = benchmark_full_sparse(output / "research" / "full")
    write_json(reports / "graph_validation.json", result)


def audit_masks(output, result):
    """Independently verify masked views against full graph after construction."""
    for item in result["corpora"]:
        if item["mode"] == "full":
            continue
        root = Path(output) / item["corpus"]
        checks = validate_mask_pair(root / "full", root / item["mode"], item["mode"])
        if not all(checks.values()):
            raise ValueError(f"Mask consistency failed: {item['corpus']}/{item['mode']}")
        item["mask_checks"] = checks


def verify_previous_manifest(synthetic_root, manifest_path):
    previous = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    count = 0
    for corpus in previous["corpora"]:
        base = Path(synthetic_root) / corpus["corpus_id"]
        for name, digest in corpus["files_sha256"].items():
            with (base / name).open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                    raise ValueError(f"Synthetic source changed: {corpus['corpus_id']}/{name}")
            count += 1
    return count


def benchmark_full_sparse(path):
    start = perf_counter()
    with PeakMemory() as peak, GraphStore(path) as store:
        n = scalar(store.db, "SELECT count(*) FROM nodes")
        e = scalar(store.db, "SELECT count(*) FROM edges")
        matrices = store.sparse(indexed=True)
        a, b = matrices["adjacency"], matrices["incidence"]
        assert a.shape == (n, n) and b.shape == (n, e)
        assert a.sum() == e == len(matrices["event_rows"])
        assert (b.sum(axis=0) == 0).all()
        if e:
            sample = [matrices["event_rows"][0].as_py(), matrices["event_rows"][-1].as_py()]
            assert len(store.event_keys(sample)) == len(set(sample))
        result = dict(adjacency_shape=list(a.shape), incidence_shape=list(b.shape),
                      adjacency_nnz=int(a.nnz), incidence_nnz=int(b.nnz),
                      mapping_rows=e, adjacency_sum=int(a.sum()), incidence_column_sum_zero=True)
        del matrices, a, b
    return dict(result, seconds=perf_counter()-start, peak_rss_bytes=peak.peak)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/graphs")
    parser.add_argument("--reports", default="results/graphs")
    parser.add_argument("--real", default="data/processed")
    parser.add_argument("--synthetic", default="data/synthetic/scenarios")
    parser.add_argument("--corpus-summary",
                        default="results/simulation/anomalies/corpus_summary.csv")
    args = parser.parse_args()
    run(args.output, args.reports, args.real, args.synthetic, args.corpus_summary)


if __name__ == "__main__":
    main()
