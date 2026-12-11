"""Trace same-transaction collisions and independently check feature retention."""
import argparse
import json
from pathlib import Path

import pandas as pd

from ..feature_analysis.experiment import read_view
from ..models.data import file_hash
from .experiment import (FAMILIES, TABLES, collision_rows, distribution, graph_profile,
                         groups, observed_profile, read, scalar)

LEVELS = ["event_shape", "event_amounts", "event_balances", "graph_shape",
          "graph_amounts"]


def run(root, out):
    if (out/"trace_validation.json").exists():
        raise FileExistsError("Trace already completed; use a new audit output directory")
    info = json.loads((out/"validation.json").read_text(encoding="utf-8"))
    state = json.loads((root/"results/features/feature_validation.json").read_text(encoding="utf-8"))
    profiles = pd.read_parquet(out/"transaction_profiles.parquet")
    records, checks, background, stats, loss = [], [], [], [], []
    def check(corpus, name, actual, expected):
        actual, expected = actual.align(expected, join="outer")
        checks.append(dict(corpus=corpus, attribute=name, objects=len(actual),
                           missing_mismatch=int((actual.isna()!=expected.isna()).sum()),
                           value_mismatch=sum(scalar(a)!=scalar(b)
                                              for a,b in zip(actual,expected))))
    for item in state["corpora"]:
        corpus, split = item["corpus"], item["split"]
        if item["mode"] != "full" or corpus in ("research","independent"):
            continue
        base = root/"data/synthetic/scenarios"/corpus/"full"
        membership = pd.read_parquet(base/"ground_truth/membership.parquet").set_index("tx_id")
        subset = profiles[profiles.corpus.eq(corpus)]
        ids = subset.tx_id.tolist()
        tables = {n: read(base/"observed"/(n+".parquet"), ids) for n in TABLES}
        edges = read(root/"data/graphs"/corpus/"full/edges.parquet", ids)
        frame, _ = read_view(root/"data/features"/corpus/"full")
        f = frame.loc[ids]
        grouped = {n:groups(x,n) for n,x in tables.items()}
        ge = groups(edges,"edges")
        for tx in ids:
            records.append(dict(tx_id=tx,corpus=corpus,
                                event_shape=observed_profile([tx],grouped),
                                event_amounts=observed_profile([tx],grouped,money=True),
                                event_balances=observed_profile([tx],grouped,money=True,balances=True),
                                graph_shape=graph_profile([tx],grouped,ge),
                                graph_amounts=graph_profile([tx],grouped,ge,money=True)))
        tx = tables["transactions"].set_index("tx_id")
        check(corpus,"fee_atoms",f.base_fee_atoms,tx.fee_atoms)
        check(corpus,"signer_count",f.base_signer_count,tx.signer_count)
        check(corpus,"account_count",f.base_account_count,
              tables["transaction_accounts"].groupby("tx_id").account_id.nunique().reindex(ids,fill_value=0))
        check(corpus,"instruction_count",f.base_instruction_count,
              tables["instructions"].groupby("tx_id").size().reindex(ids,fill_value=0))
        check(corpus,"graph_edge_count",f.struct_edges,
              edges.groupby("tx_id").size().reindex(ids,fill_value=0))
        # Count amount/authority measurements surviving the source and graph, then
        # explicitly mark whether a direct corresponding transaction feature exists.
        for table,field,relation,edge_field,direct in (
                ("transactions","fee_atoms",None,None,"base_fee_atoms"),
                ("transactions","compute_units",None,None,"base_compute_units"),
                ("transaction_accounts","writable","participates","writable",None),
                ("authority_changes","allowance_atoms","authority_change","allowance_atoms",None),
                ("balance_changes","pre_atoms",None,None,None),
                ("balance_changes","post_atoms",None,None,None),
                ("balance_changes","delta_atoms",None,None,None),
                ("instructions","raw_data",None,None,None),
                ("instructions","outer_index","contains","outer_index",None)):
            source = tables[table][field]
            g = edges.loc[edges.relation.eq(relation),edge_field] if relation else None
            loss.append(dict(corpus=corpus,table=table,attribute=field,
                             source_rows=len(source),source_known=int(source.notna().sum()),
                             graph_relation=relation,graph_known=None if g is None else int(g.notna().sum()),
                             direct_feature=direct,feature_known=None if direct is None else int(f[direct].notna().sum())))
        if split=="training":
            assert set(frame.index)==set(membership.index)
            background.append(frame.join(membership[["scenario_family","experimental_label"]]))
        print("trace",corpus,len(ids),flush=True)
    records = pd.DataFrame(records)
    merged = profiles.merge(records,on=["corpus","tx_id"],validate="one_to_one")
    assert len(merged)==len(profiles)
    cross = []
    for keys in (["family"],["family","split"],["family","corpus"]):
        cross.extend(dict(scope="+".join(keys),unit="transaction",**r)
                     for r in collision_rows(merged,LEVELS,keys))
    # For exact mixed feature buckets, count distinct richer observed profiles.
    detail = []
    for (family,split), part in merged.groupby(["family","split"]):
        for feature in ("baseline","graph_only","combined","all_persisted"):
            buckets = [g for _,g in part.groupby(feature) if g.label.nunique()==2]
            for richer in LEVELS:
                detail.append(dict(family=family,split=split,feature_set=feature,richer=richer,
                    mixed_feature_buckets=len(buckets),
                    buckets_with_multiple_richer_profiles=sum(g[richer].nunique()>1 for g in buckets),
                    objects_in_mixed_buckets=sum(len(g) for g in buckets)))
    synthetic = pd.concat(background)
    split = pd.read_parquet(root/"results/feature_analysis/splits.parquet")
    train = split[split.analysis_split.eq("train")].set_index("tx_id")
    real, _ = read_view(root/"data/features/research/full")
    real = real.loc[train.index]
    # Compare non-temporal features in entire synthetic training stream and background.
    # Avoid pretending the domain-specific temporal windows measure the same quantity.
    for scope, a, b in (
            ("all_train",synthetic,real),
            ("background_vs_proxy_controls",
             synthetic[synthetic.experimental_label.eq("background_normal")],
             real.loc[train.label.eq(0)])):
        for name in real.columns:
            if not name.startswith("time_"):
                stats.append(distribution(a[name],b[name],name,scope,"pooled"))
    for name, old in info["input_sha256"].items():
        assert file_hash(root/name)==old,name
    for name,rows in (("transaction_collisions",cross),("collision_trace",detail),
                      ("feature_retention",checks),("attribute_projection",loss),
                      ("population_shift",stats)):
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)
    merged.to_parquet(out/"transaction_profiles.parquet",index=False)
    audit = dict(transaction_profiles=len(merged),feature_retention_checks=len(checks),
                 feature_retention_mismatches=sum(r["value_mismatch"] for r in checks),
                 feature_retention_missing_mismatches=sum(r["missing_mismatch"] for r in checks),
                 synthetic_population_train=len(synthetic),
                 synthetic_background_train=int(synthetic.experimental_label.eq("background_normal").sum()),
                 real_train=len(real),input_hashes_reverified=len(info["input_sha256"]),
                 transaction_collision_rows=len(cross),collision_trace_rows=len(detail))
    (out/"trace_validation.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(audit,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--output",type=Path,default=Path("results/simulation_audit"))
    args=parser.parse_args()
    run(args.root,args.output)


if __name__=="__main__":
    main()
