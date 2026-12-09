"""Freeze chronological and participant-component partitions before feature analysis."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import duckdb
import pandas as pd
import networkx as nx


def stable(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def freeze(root, out):
    source = root / "data/processed/research"
    def read(name, sql):
        path = str(source / (name + ".parquet")).replace("'", "''")
        with duckdb.connect() as db:
            return db.execute(sql.format(path=path)).df()
    labels = read("labels", """SELECT observed_tx_id AS tx_id,label_kind,label_value,
        annotation_json FROM read_parquet('{path}') WHERE label_kind IN
        ('phishing','phishing_control') AND observed_tx_id IS NOT NULL""")
    ids = set(labels.tx_id)
    meta = read("transactions", "SELECT tx_id,slot,tx_index FROM read_parquet('{path}')")
    meta = meta[meta.tx_id.isin(ids)].set_index("tx_id")
    assert set(meta.index) == ids and meta.slot.notna().all()
    accounts = read("transaction_accounts",
                    "SELECT tx_id,account_id,signer FROM read_parquet('{path}')")
    accounts = accounts[accounts.tx_id.isin(ids)]
    g = nx.Graph()
    g.add_nodes_from(("tx", x) for x in ids)
    matched = {}
    kinds = defaultdict(set)
    positives = set()
    roles = defaultdict(set)
    for row in labels.itertuples(index=False):
        a = json.loads(row.annotation_json)
        tx = ("tx", row.tx_id)
        if row.label_kind == "phishing":
            positives.add(row.tx_id)
            kinds[row.tx_id].add(row.label_value)
            for role in ("phishers", "victims", "token_accounts"):
                for address in str(a.get(role) or "").split(","):
                    address = address.strip()
                    if address and address.lower() not in ("nan", "none"):
                        roles[role].add(address)
                        g.add_edge(tx, ("address", address))
        else:
            matched[row.tx_id] = a["matched_to"]
            g.add_edge(tx, ("tx", a["matched_to"]))
    assert len(positives) == 1440 and len(matched) == 5000
    assert set(matched.values()) <= positives
    for row in accounts[accounts.signer.fillna(False)].itertuples(index=False):
        if pd.notna(row.account_id):
            g.add_edge(("tx", row.tx_id), ("address", row.account_id))
    groups = {}
    for component in nx.connected_components(g):
        txs = sorted(x[1] for x in component if x[0] == "tx")
        if txs:
            key = stable(txs[0])
            groups.update({tx: key for tx in txs})
    frame = meta.reset_index().sort_values(["slot", "tx_id"]).copy()
    frame["label"] = frame.tx_id.isin(positives).astype(int)
    frame["family"] = frame.tx_id.map(lambda x: "|".join(sorted(kinds[x])) or "control")
    frame["group"] = frame.tx_id.map(groups)
    n = len(frame)
    cut1, cut2 = frame.iloc[int(n*.6)].slot, frame.iloc[int(n*.8)].slot
    frame["chronological"] = ["train" if slot < cut1 else "validation" if slot < cut2
                              else "test" for slot in frame.slot]
    initial = frame.set_index("tx_id").chronological.to_dict()
    # Never move a transaction to another time range; remove boundary-linked controls.
    crossed = {tx for tx, anchor in matched.items() if initial[tx] != initial[anchor]}
    frame.loc[frame.tx_id.isin(crossed), "chronological"] = "excluded_boundary"
    counts = frame.groupby("group").size().sort_index()
    targets = {"train": .6*n, "validation": .2*n, "test": .2*n}
    loads = dict.fromkeys(targets, 0)
    assigned = {}
    for group in sorted(counts.index, key=lambda x: (-counts[x], x)):
        split = max(targets, key=lambda s: (targets[s]-loads[s], s))
        assigned[group] = split
        loads[split] += int(counts[group])
    frame["grouped"] = frame.group.map(assigned)
    assert all(frame.groupby("group").grouped.nunique() == 1)
    group_label = frame.groupby("grouped").label.agg(["sum", "count"])
    viable = (len(group_label) == 3 and
              bool(((group_label["sum"] > 0) &
                    (group_label["sum"] < group_label["count"])).all()))
    primary = "grouped" if viable else "chronological"
    frame["analysis_split"] = frame[primary]
    summaries = []
    overlap = []
    for protocol in ("chronological", "grouped"):
        for split, sub in frame.groupby(protocol):
            summaries.append(dict(protocol=protocol, split=split, objects=len(sub),
                                  positives=int(sub.label.sum()),
                                  controls=int((1-sub.label).sum()),
                                  groups=sub.group.nunique(), slot_min=int(sub.slot.min()),
                                  slot_max=int(sub.slot.max()),
                                  family_counts=json.dumps(sub.family.value_counts().to_dict())))
        for left, right in (("train", "validation"), ("train", "test"),
                            ("validation", "test")):
            a = frame[frame[protocol] == left]
            b = frame[frame[protocol] == right]
            aa = accounts[accounts.tx_id.isin(a.tx_id)]
            bb = accounts[accounts.tx_id.isin(b.tx_id)]
            overlap.append(dict(protocol=protocol, left=left, right=right,
                                objects=len(set(a.tx_id) & set(b.tx_id)),
                                groups=len(set(a.group) & set(b.group)),
                                accounts=len(set(aa.account_id.dropna()) &
                                             set(bb.account_id.dropna())),
                                signers=len(set(aa.loc[aa.signer.fillna(False),
                                                       "account_id"].dropna()) &
                                            set(bb.loc[bb.signer.fillna(False),
                                                       "account_id"].dropna()))))
    assert all(x["objects"] == 0 for x in overlap)
    assert all(x["groups"] == x["signers"] == 0 for x in overlap
               if x["protocol"] == "grouped")
    assignments = frame.set_index("tx_id").grouped.to_dict()
    assert all(assignments[t] == assignments[a] for t, a in matched.items())
    chronological = frame.set_index("tx_id").chronological.to_dict()
    assert all(chronological[t] == chronological[a] or
               chronological[t] == "excluded_boundary" for t,a in matched.items())
    out.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out / "splits.parquet", index=False)
    pd.DataFrame(summaries).to_csv(out / "split_summary.csv", index=False)
    pd.DataFrame(overlap).to_csv(out / "split_overlap.csv", index=False)
    info = dict(primary=primary, grouped_viable=viable, components=len(counts),
                largest_component=int(counts.max()), publisher_phishers=len(roles["phishers"]),
                publisher_victims=len(roles["victims"]), matched_boundary_excluded=len(crossed),
                chronological_cuts=[int(cut1), int(cut2)],
                group_definition="Connected publisher phishers/victims/token accounts, "
                                 "observed signers, and matched control links; "
                                 "all-account overlap separately measured.")
    (out / "split_protocol.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return frame, info
