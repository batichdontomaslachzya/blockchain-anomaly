"""Read-only descriptive audit of the frozen experimental environment."""
import argparse
import hashlib
import json
from collections import defaultdict, deque
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from ..feature_analysis.experiment import read_view
from ..graphs.construction import TRANSFER_OPS
from ..models.data import file_hash

FAMILIES = ("AAT", "ISA", "STMT")
TABLES = ("transactions", "transaction_accounts", "instructions",
          "instruction_accounts", "transfers", "authority_changes", "swaps",
          "balance_changes")
ORDER = {
    "transaction_accounts": ["account_index"],
    "instructions": ["outer_index", "inner_index"],
    "instruction_accounts": ["instruction_id", "ordinal"],
    "transfers": ["instruction_id", "event_index"],
    "authority_changes": ["instruction_id", "event_index"],
    "swaps": ["instruction_id", "swap_id"],
    "balance_changes": ["account_index", "asset_type", "mint"],
}
IDENTITIES = {"account_id", "source_account", "destination_account", "authority",
              "target_account", "old_authority", "new_authority", "pre_owner",
              "post_owner", "actor", "pool", "mint", "mint_in", "mint_out",
              "program_id", "pre_program", "post_program", "asset", "lookup_table"}
MONEY = {"amount_atoms", "allowance_atoms", "expected_fee_atoms", "specified_in_atoms",
         "specified_out_atoms", "minimum_out_atoms", "maximum_in_atoms",
         "actual_in_atoms", "actual_out_atoms", "fee_atoms", "pre_atoms",
         "post_atoms", "delta_atoms"}
IGNORE = {"network", "tx_id", "slot", "tx_index", "block_time", "signatures",
          "block_hash", "recent_blockhash", "balance_id", "raw_data",
          "raw_parsed_json", "log_messages", "source_details_json"}
GRAPH_ATTRS = ("relation", "signer", "writable", "authority_type", "outcome",
               "operation", "outer_index", "inner_index", "execution_status",
               "amount_evidence", "asset", "mint_in", "mint_out")
GRAPH_MONEY = ("amount_atoms", "allowance_atoms", "actual_in_atoms", "actual_out_atoms")


def scalar(x):
    if x is None or pd.isna(x):
        return None
    if isinstance(x, np.generic):
        return x.item()
    return x


def digest(obj):
    return hashlib.sha256(json.dumps(obj, default=str, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def read(path, ids=None):
    if ids is None:
        return pd.read_parquet(path)
    with duckdb.connect() as db:
        db.execute("SET threads=1")
        db.register("chosen", pd.DataFrame({"tx_id": list(ids)}))
        return db.execute("SELECT p.* FROM read_parquet(?) p SEMI JOIN chosen USING(tx_id)",
                          [str(path)]).fetch_arrow_table().to_pandas()


def groups(frame, table):
    if table in ORDER:
        frame = frame.sort_values(ORDER[table], kind="stable", na_position="last")
    return {tx: part.to_dict("records") for tx, part in frame.groupby("tx_id", sort=False)}


class Identity:
    """Role-order anonymization; not a general graph-isomorphism algorithm."""
    def __init__(self, accounts, txs):
        self.ids = {}
        self.txs = {tx: i for i, tx in enumerate(txs)}
        for tx in txs:
            for row in accounts.get(tx, []):
                self.get(row["account_id"])

    def get(self, value):
        value = scalar(value)
        if value is None or value == "native":
            return value
        if value not in self.ids:
            self.ids[value] = len(self.ids)
        return self.ids[value]

    def node(self, value):
        _, kind, key = json.loads(value)
        if kind == "transaction":
            key = self.txs[key]
        elif kind == "instruction":
            tx, inst = json.loads(key)
            key = (self.txs[tx], inst)
        else:
            key = self.get(key)
        return kind, key


def observed_profile(txs, data, money=False, balances=False):
    identity = Identity(data["transaction_accounts"], txs)
    result = []
    for tx in txs:
        tables = {}
        for table in TABLES:
            if table == "balance_changes" and not balances:
                continue
            rows = []
            for row in data[table].get(tx, []):
                fields = {}
                for col, value in row.items():
                    if col in IGNORE or (not money and col in MONEY):
                        continue
                    fields[col] = identity.get(value) if col in IDENTITIES else scalar(value)
                rows.append(fields)
            tables[table] = rows
        result.append(tables)
    return digest(result)


def graph_profile(txs, data, edges, money=False):
    identity = Identity(data["transaction_accounts"], txs)
    for tx in txs:
        for table in TABLES:
            for row in data[table].get(tx, []):
                for col, val in row.items():
                    if col in IDENTITIES:
                        identity.get(val)
    rows = []
    for tx in txs:
        local = []
        for e in edges.get(tx, []):
            attrs = {}
            for c in GRAPH_ATTRS + (GRAPH_MONEY if money else ()):
                attrs[c] = identity.get(e[c]) if c in IDENTITIES else scalar(e[c])
            event = json.loads(e["event_id"])
            local.append([identity.node(e["src"]), identity.node(e["dst"]),
                          event[0], event[2], event[3], attrs])
        rows.append(sorted(local, key=lambda x: json.dumps(x, sort_keys=True, default=str)))
    return digest(rows)


def signer_history(transactions, accounts, window=32):
    """Strictly earlier observed signer activity; no truth or future rows used."""
    signer = accounts.loc[accounts.signer.eq(True)].groupby("tx_id").account_id.agg(set)
    histories = defaultdict(deque)
    rows = {}
    for tx, slot, pos in transactions.sort_values(
            ["slot", "tx_index"], kind="stable")[["tx_id", "slot", "tx_index"]].itertuples(index=False, name=None):
        actors = signer.get(tx, set())
        prior = set()
        for a in actors:
            q = histories[a]
            while q and q[0][0] <= slot-window:
                q.popleft()
            prior.update(v[2] for v in q if (v[0], v[1]) < (slot, pos))
        rows[tx] = len(prior)
        for a in actors:
            histories[a].append((slot, pos, tx))
    return rows


def collision_rows(frame, levels, keys):
    rows = []
    for key, group in frame.groupby(keys, dropna=False):
        for level in levels:
            part = group.dropna(subset=[level])
            counts = part.groupby([level, "label"]).size().unstack(fill_value=0)
            counts = counts.reindex(columns=["anomaly", "control"], fill_value=0)
            mixed = counts.anomaly.gt(0) & counts.control.gt(0)
            rows.append(dict(zip(keys, key if isinstance(key, tuple) else (key,)),
                             level=level, objects=len(group), measured=len(part),
                             distinct=len(counts), mixed_profiles=int(mixed.sum()),
                             anomaly_in_mixed=int(counts.loc[mixed, "anomaly"].sum()),
                             control_in_mixed=int(counts.loc[mixed, "control"].sum()),
                             cross_label_pairs=int((counts.anomaly*counts.control).sum()),
                             unavoidable_errors_in_sample=int(counts.min(axis=1).sum())))
    return rows


def feature_signatures(frame, columns):
    return [digest([scalar(v) for v in row]) for row in frame[columns].itertuples(index=False, name=None)]


def compare_retention(corpus, tables, edges):
    """Compare persisted edge attributes with independent event-key expectations."""
    rows = []
    def check(table, relation, keycols, fields, predicate=None):
        source = tables[table]
        if predicate is not None:
            source = source.loc[predicate(source)]
        e = edges.loc[edges.relation.eq(relation)].copy()
        e["event_position"] = e.event_id.map(lambda x: json.loads(x)[3])
        left = source.copy()
        if len(keycols) > 2 or keycols[-1] == "account_index":
            left["event_position"] = left[keycols[-1]].map(str)
            keys = keycols[:-1]+["event_position"]
        else:
            keys = keycols
        left = left.set_index(keys)
        e = e.set_index(keys)
        assert left.index.is_unique and e.index.is_unique, (table, relation)
        shared = left.index.intersection(e.index)
        for src, dst in fields:
            a, b = left.loc[shared, src], e.loc[shared, dst]
            rows.append(dict(corpus=corpus, table=table, relation=relation, attribute=src,
                             source_rows=len(left), graph_rows=len(e), matched=len(shared),
                             source_only=len(left.index.difference(e.index)),
                             graph_only=len(e.index.difference(left.index)),
                             source_known=int(a.notna().sum()), graph_known=int(b.notna().sum()),
                             value_mismatches=sum(scalar(x) != scalar(y) for x, y in zip(a, b))))
    check("transaction_accounts", "participates", ["tx_id", "account_index"],
          [("signer", "signer"), ("writable", "writable")])
    check("instructions", "contains", ["tx_id", "instruction_id"],
          [("outer_index", "outer_index"), ("inner_index", "inner_index"),
           ("operation", "operation"), ("outcome", "outcome")])
    check("transfers", "settled_transfer", ["tx_id", "instruction_id", "event_index"],
          [("amount_atoms", "amount_atoms"), ("operation", "operation")],
          lambda f: f.outcome.eq("settled") & f.operation.isin(TRANSFER_OPS)
          & f.source_account.notna() & f.destination_account.notna())
    check("authority_changes", "authority_change", ["tx_id", "instruction_id", "event_index"],
          [("authority_type", "authority_type"), ("allowance_atoms", "allowance_atoms")],
          lambda f: f.target_account.notna())
    return rows


def profiles(tables, edges, frame):
    tx = tables["transactions"].set_index("tx_id")
    p = pd.DataFrame(index=tx.index)
    for name in ("fee_atoms", "compute_units", "cost_units", "signer_count"):
        p[name] = tx[name]
    p["success"] = tx.execution_status.map({"success": 1, "failed": 0})
    for name in TABLES[1:]:
        p[name+"_count"] = tables[name].groupby("tx_id").size().reindex(p.index, fill_value=0)
    p["graph_edges"] = edges.groupby("tx_id").size().reindex(p.index, fill_value=0)
    native = tables["transfers"]
    native = native[native.asset_type.eq("native") & native.outcome.eq("settled")
                    & native.operation.isin(TRANSFER_OPS)]
    p["settled_native_atoms"] = native.groupby("tx_id").amount_atoms.sum(min_count=1)
    p["temporal_measured"] = frame.filter(regex="^time_").notna().any(axis=1).astype(int)
    return p.join(frame.drop(columns=frame.filter(regex="^time_").columns).add_prefix("feature_"))


def distribution(a, b, feature, family, label):
    def stats(x, prefix):
        x = pd.to_numeric(x, errors="coerce").replace([np.inf, -np.inf], np.nan)
        known = x.dropna()
        d = {prefix+"_n": len(x), prefix+"_known": len(known),
             prefix+"_missing": float(x.isna().mean())}
        for q in (.1, .5, .9):
            d[prefix+"_q"+str(int(q*100))] = float(known.quantile(q)) if len(known) else None
        return d, known
    da, xa = stats(a, "synthetic")
    db, xb = stats(b, "real")
    return dict(family=family, label=label, attribute=feature, **da, **db,
                ks=float(ks_2samp(xa, xb).statistic) if len(xa) and len(xb) else None)


def run(root, out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    hashes = {}
    def track(path):
        hashes[path.relative_to(root).as_posix()] = file_hash(path)
        return path
    state = json.loads(track(root/"results/features/feature_validation.json").read_text(encoding="utf-8"))
    sets = json.loads(track(root/"results/feature_analysis/feature_sets.json").read_text(encoding="utf-8"))["sets"]
    splits = pd.read_parquet(track(root/"results/feature_analysis/splits.parquet"))
    scenario_rows, tx_rows, retention, coverage, real_synth, distribution_rows, operation_rows = [], [], [], [], [], [], []
    def load(corpus, source, ids=None):
        tables = {n: read(track(source/(n+".parquet")), ids) for n in TABLES}
        graph = root/"data/graphs"/corpus/"full"
        e = read(track(graph/"edges.parquet"), ids)
        fdir = root/"data/features"/corpus/"full"
        for path in fdir.glob("*.parquet"):
            track(path)
        f, _ = read_view(fdir)
        if ids is not None:
            f = f.loc[list(ids)]
        return tables, e, f
    for item in state["corpora"]:
        corpus, split = item["corpus"], item["split"]
        if item["mode"] != "full" or corpus in ("research", "independent"):
            continue
        base = root/"data/synthetic/scenarios"/corpus/"full"
        membership = pd.read_parquet(track(base/"ground_truth/membership.parquet"))
        meta = pd.DataFrame(json.loads(track(base/"ground_truth/scenarios.json").read_text(encoding="utf-8")))
        selected = membership[membership.scenario_family.isin(FAMILIES) &
                              membership.experimental_label.isin(["anomaly", "control"])].copy()
        ids = set(selected.tx_id)
        tables, edges, frame = load(corpus, base/"observed")
        assert set(frame.index) == set(membership.tx_id)
        history = signer_history(tables["transactions"], tables["transaction_accounts"])
        subset = {n: x[x.tx_id.isin(ids)].copy() for n, x in tables.items()}
        edge = edges[edges.tx_id.isin(ids)].copy()
        retention.extend(compare_retention(corpus, subset, edge))
        for table, data in subset.items():
            for col in data.columns:
                coverage.append(dict(corpus=corpus, layer="observed", table=table,
                                     attribute=col, rows=len(data), known=int(data[col].notna().sum())))
        for col in edge.columns:
            coverage.append(dict(corpus=corpus, layer="graph", table="edges",
                                 attribute=col, rows=len(edge), known=int(edge[col].notna().sum())))
        grouped = {n: groups(x, n) for n,x in subset.items()}
        ge = groups(edge, "edges")
        tx = tables["transactions"].set_index("tx_id")
        variants = meta.set_index("scenario_id").template_variant
        for sid, g in selected.groupby("scenario_id"):
            g = g.sort_values(["slot", "tx_index"])
            keys = g.tx_id.tolist()
            assert len(g.experimental_label.unique()) == 1
            timing = tx.loc[keys]
            relative_slots = (timing.slot-timing.slot.iloc[0]).tolist()
            relative_ms = ((timing.block_time-timing.block_time.iloc[0]).dt.total_seconds()*1000).round().astype(int).tolist()
            hist = [history[k] for k in keys]
            scenario_rows.append(dict(corpus=corpus, split=split, scenario=sid,
                family=g.scenario_family.iloc[0], label=g.experimental_label.iloc[0],
                variant=int(variants.loc[sid]), transactions=len(keys),
                event_shape=observed_profile(keys, grouped),
                event_amounts=observed_profile(keys, grouped, money=True),
                event_balances=observed_profile(keys, grouped, money=True, balances=True),
                graph_shape=graph_profile(keys, grouped, ge),
                graph_amounts=graph_profile(keys, grouped, ge, money=True),
                timing=digest([relative_slots, relative_ms]),
                timing_history=digest([relative_slots, relative_ms, hist]),
                duration_ms=relative_ms[-1], span_slots=relative_slots[-1],
                previous_signer_transactions=sum(hist)))
        f = frame.loc[selected.tx_id]
        rows = selected[["tx_id","scenario_family","experimental_label","scenario_id"]].rename(
            columns={"scenario_family":"family","experimental_label":"label"})
        rows["corpus"], rows["split"] = corpus, split
        for name in ("baseline","graph_only","combined"):
            rows[name] = feature_signatures(f, sets[name])
        rows["all_persisted"] = feature_signatures(f, list(f.columns))
        rows["temporal_measured"] = f.filter(regex="^time_").notna().any(axis=1).to_numpy()
        rows["temporal"] = [s if ok else None for s,ok in zip(
            feature_signatures(f, list(f.filter(regex="^time_").columns)), rows.temporal_measured)]
        tx_rows.append(rows)
        if split == "training":
            p = profiles(subset, edge, f).join(rows.set_index("tx_id")[["family","label"]])
            real_synth.append(p)
            ops = subset["instructions"].merge(rows[["tx_id","family","label"]], on="tx_id")
            operation_rows.extend(ops.groupby(["family","label","operation"]).size().rename("count").reset_index().assign(domain="synthetic",corpus=corpus).to_dict("records"))
        print(corpus, split, len(selected), flush=True)
    real_labels = splits[splits.analysis_split.eq("train")].set_index("tx_id")
    real_tables, real_edges, real_frame = load("research", root/"data/processed/research", real_labels.index)
    retention.extend(compare_retention("research_train", real_tables, real_edges))
    real = profiles(real_tables, real_edges, real_frame).join(real_labels[["label","family"]])
    synth = pd.concat(real_synth)
    for (family,label), group in synth.groupby(["family","label"]):
        reference = real[real.label.eq(int(label=="anomaly"))]
        if label == "anomaly":
            reference = reference[reference.family.eq(family)]
        for col in group.columns.difference(["family","label"]):
            distribution_rows.append(distribution(group[col],reference[col],col,family,label))
    ops = real_tables["instructions"].merge(real_labels[["family","label"]], left_on="tx_id", right_index=True)
    operation_rows.extend(ops.groupby(["family","label","operation"], dropna=False).size().rename("count").reset_index().assign(domain="real",corpus="research").to_dict("records"))
    scenario = pd.DataFrame(scenario_rows)
    txn = pd.concat(tx_rows, ignore_index=True)
    levels = ["event_shape","event_amounts","event_balances","graph_shape","graph_amounts","timing","timing_history"]
    feature_levels = ["baseline","graph_only","combined","all_persisted","temporal"]
    collisions = []
    for keys in (["family"], ["family","split"], ["family","corpus"], ["family","variant"]):
        collisions.extend(dict(scope="+".join(keys), unit="scenario", **r)
                          for r in collision_rows(scenario, levels, keys))
    for keys in (["family"], ["family","split"], ["family","corpus"]):
        collisions.extend(dict(scope="+".join(keys), unit="transaction", **r)
                          for r in collision_rows(txn, feature_levels, keys))
    for name, old in hashes.items():
        assert file_hash(root/name) == old, name
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("collisions",collisions),("attribute_coverage",coverage),
                       ("graph_retention",retention),("domain_shift",distribution_rows),
                       ("operation_distribution",operation_rows)):
        pd.DataFrame(rows).to_csv(out/(name+".csv"), index=False)
    scenario.to_parquet(out/"scenario_profiles.parquet",index=False)
    txn.to_parquet(out/"transaction_profiles.parquet",index=False)
    scenario.groupby(["family","label","variant"]).agg(
        scenarios=("scenario","size"), duration_median_ms=("duration_ms","median"),
        span_median_slots=("span_slots","median"),
        previous_signer_transactions_median=("previous_signer_transactions","median")
    ).reset_index().to_csv(out/"temporal_summary.csv",index=False)
    info = dict(scenarios=len(scenario), transactions=len(txn), real_train=len(real),
                synthetic_train=len(synth), input_sha256=hashes,
                graph_retention_rows=len(retention), collision_rows=len(collisions),
                domain_shift_rows=len(distribution_rows),
                caveats=["role-order anonymized projections; not full isomorphism",
                         "scenario boundaries used retrospectively for audit only",
                         "absolute identities/times excluded; raw receipt stream not persisted",
                         "real controls are proxy negatives; temporal feature windows differ",
                         "KS descriptive only; no significance testing or model fitting"])
    (out/"validation.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print({k:v for k,v in info.items() if k!="input_sha256"},flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/simulation_audit"))
    args = parser.parse_args()
    run(args.root,args.output)


if __name__ == "__main__":
    main()
