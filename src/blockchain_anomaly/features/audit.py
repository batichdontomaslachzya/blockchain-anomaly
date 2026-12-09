"""Post-extraction mask, domain, and bounded replay checks on persisted results."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..graphs.experiment import hashes, inputs, write_json
from .catalog import CATALOG, GROUPS, SYNTHETIC_WINDOWS
from .extraction import extract
from .experiment import research_selection
from .validation import validate_tables


def read(path,name):
    return pq.read_table(path/(name+".parquet"))


def key_index(path):
    ids=read(path,"keys")["tx_id"].to_pylist()
    return {tx:i for i,tx in enumerate(ids)}


def aligned_full(full,partial,name,indices):
    a=read(full,name).take(pa.array(indices,type=pa.int64()))
    b=read(partial,name)
    return a,b


def asset_index(path):
    keys=read(path,"asset_keys")
    return {(tx,asset):i for i,(tx,asset) in enumerate(
        zip(keys["tx_id"].to_pylist(),keys["asset"].to_pylist()))}


def mask_checks(full,partial,mode):
    fi,pi=key_index(full),key_index(partial)
    assert set(pi)<=set(fi)
    if mode.startswith("fields"):
        assert set(pi)==set(fi)
    indices=[fi[tx] for tx in pi]
    checks={"keys_observed_only":True}
    groups=("structural","heterogeneous")
    if mode.startswith("events"):
        groups+=("baseline","financial")
    for group in groups:
        a,b=aligned_full(full,partial,group,indices)
        assert a.equals(b), (mode,group)
        checks[group+"_unchanged_on_retained_objects"]=True
    a,b=aligned_full(full,partial,"connectivity",indices)
    cheap=["conn_weak_components","conn_strong_components","conn_largest_weak_fraction",
           "conn_largest_strong_fraction"]
    assert a.select(cheap).equals(b.select(cheap))
    checks["connectivity_core_unchanged"]=True
    # Compare sampled expensive values only where both views computed the same object.
    for group in ("connectivity","motifs","spectral"):
        a,b=aligned_full(full,partial,group,indices)
        shared=0
        for name in a.column_names:
            for x,y in zip(a[name].to_pylist(),b[name].to_pylist()):
                if x is not None and y is not None:
                    assert abs(x-y)<=1e-10*max(1,abs(x)),(mode,group,name)
                    shared+=1
        checks[group+"_common_values_equal"]=shared
    fa,pa_idx=asset_index(full),asset_index(partial)
    assert set(pa_idx)<=set(fa)
    a=read(full,"asset_financial").take(
        pa.array([fa[key] for key in pa_idx],type=pa.int64()))
    b=read(partial,"asset_financial")
    if mode.startswith("events"):
        assert a.equals(b)
        checks["retained_asset_values_equal"]=True
    else:
        assert set(pa_idx)==set(fa)
        columns=("asset_event_count","asset_distinct_senders","asset_distinct_recipients")
        assert a.select(columns).equals(b.select(columns))
        for x,y in zip(a.to_pylist(),b.to_pylist()):
            assert y["asset_known_count"]<=x["asset_known_count"]
            assert y["asset_unknown_count"]>=x["asset_unknown_count"]
            assert y["asset_volume_atoms"] is None or (
                y["asset_volume_atoms"]==x["asset_volume_atoms"])
            if y["asset_unknown_count"]:
                assert y["asset_amount_entropy"] is None
                assert y["asset_amount_hhi"] is None
        checks["masked_money_not_imputed"]=True
    a,b=aligned_full(full,partial,"temporal",indices)
    compared=0
    for name in a.column_names:
        if not name.endswith(("_transactions","_events","_counterparties","_in_degree",
                              "_out_degree")):
            continue
        for x,y in zip(a[name].to_pylist(),b[name].to_pylist()):
            if x is not None and y is not None:
                if mode.startswith("events"):
                    assert y<=x,(mode,name,x,y)
                else:
                    assert x==y,(mode,name,x,y)
                compared+=1
    checks["temporal_observed_count_comparisons"]=compared
    return checks


def structural_identities(path):
    base=read(path,"baseline")
    struct=read(path,"structural")
    hetero=read(path,"heterogeneous")
    fin=read(path,"financial")
    conn=read(path,"connectivity")

    def values(table,name):
        return table[name].to_numpy()

    def equal(left,right):
        return bool(np.array_equal(left,right))

    identities={
        "instruction_partition":equal(values(base,"base_instruction_count"),
            values(base,"base_outer_count")+values(base,"base_inner_count")),
        "operation_partition":equal(values(base,"base_instruction_count"),
            sum(values(base,n) for n in base.column_names if n.startswith("base_op_"))),
        "node_type_partition":equal(values(struct,"struct_nodes"),
            sum(values(hetero,n) for n in hetero.column_names if n.startswith("hetero_nodes_"))),
        "relation_type_partition":equal(values(struct,"struct_edges"),
            sum(values(hetero,n) for n in hetero.column_names if n.startswith("hetero_edges_"))),
        "invoked_program_identity":equal(values(base,"base_program_count"),
            values(hetero,"hetero_nodes_program")),
        "transaction_contains_degree":equal(values(hetero,"hetero_edges_contains"),
            values(hetero,"hetero_max_out_contains")),
        "transaction_participation_degree":equal(values(hetero,"hetero_edges_participates"),
            values(hetero,"hetero_max_in_participates")),
        "native_event_partition":equal(values(fin,"fin_native_event_count"),
            values(fin,"fin_native_known_count")+values(fin,"fin_native_unknown_count")),
        "radius_one_identity":all(x==y for x,y in zip(
            struct["struct_max_neighbors"].to_pylist(),conn["conn_max_radius1"].to_pylist())
            if y is not None),
    }
    assert all(identities.values()),identities
    return identities


def audit(output,reports,graph_root,graph_reports,real_root,synthetic_root,corpus_summary):
    output,reports,graph_root,graph_reports=map(Path,(output,reports,graph_root,graph_reports))
    state=json.loads((reports/"feature_validation.json").read_text(encoding="utf-8"))
    assert state["all_views_completed"] and len(state["corpora"])==44
    records=list(inputs(real_root,synthetic_root,corpus_summary))
    items={(r["corpus"],r["mode"]):r for r in state["corpora"]}
    assert len(items)==44
    domains=defaultdict(set)
    mask_results=[]
    identities=[]
    research_ids,_=research_selection(Path(real_root)/"research")
    for record in records:
        key=record["corpus"],record["mode"]
        item=items[key]
        path=output/key[0]/key[1]
        assert item["split"]==record["split"]
        assert all(validate_tables(path).values())
        assert hashes(path)==item["sha256"]
        observed=set(pq.read_table(graph_root/key[0]/key[1]/"transactions.parquet",
                                   columns=["tx_id"])["tx_id"].to_pylist())
        expected=set(research_ids) if key[0]=="research" else observed
        assert set(key_index(path))==expected and expected<=observed
        identities.append(dict(corpus=key[0],mode=key[1],
                               checks=structural_identities(path)))
        if key[1]=="full":
            domain="real" if key[0] in ("research","independent") else "synthetic"
            domains[domain].update(r["feature"] for r in item["coverage"] if r["nonnull"])
        else:
            checks=mask_checks(output/key[0]/"full",path,key[1])
            mask_results.append(dict(corpus=key[0],mode=key[1],checks=checks))
            print("MASK",key[0],key[1],"OK",flush=True)
    state["mask_checks"]=mask_results
    state["mathematical_identities"]=identities
    state["observed_membership_verified"]=True
    assert len(mask_results)==36
    state["domain_availability"]={
        "both":sorted(domains["real"] & domains["synthetic"]),
        "real_only":sorted(domains["real"]-domains["synthetic"]),
        "synthetic_only":sorted(domains["synthetic"]-domains["real"]),
        "neither":sorted({r["name"] for r in CATALOG}-domains["real"]-domains["synthetic"])}
    prior=json.loads((graph_reports/"graph_validation.json").read_text(encoding="utf-8"))
    assert len(prior["corpora"])==44
    for r in prior["corpora"]:
        assert hashes(graph_root/r["corpus"]/r["mode"])==r["sha256"]
    state["source_graph_files_unchanged"]=sum(len(r["sha256"]) for r in prior["corpora"])
    # Stable 32-object replay in one masked training view; compare with the stored
    # full extraction and a second identical bounded replay. Never reconstruct masks.
    chosen=next(r for r in records if r["split"]=="training" and r["mode"]=="fields-50")
    graph=graph_root/chosen["corpus"]/chosen["mode"]
    stored=output/chosen["corpus"]/chosen["mode"]
    ids=key_index(stored)
    sample=sorted(ids,key=lambda tx:(hashlib.md5(tx.encode()).hexdigest(),tx))[:32]
    with TemporaryDirectory(dir=output) as temp:
        a,b=Path(temp)/"first",Path(temp)/"second"
        for path in (a,b):
            extract(chosen["source"],graph,path,ids=sample,expensive_limit=32,
                    windows=SYNTHETIC_WINDOWS,domain="synthetic")
        assert hashes(a)==hashes(b)
        indices=[ids[tx] for tx in key_index(a)]
        for group in GROUPS:
            assert read(stored,group).take(pa.array(indices,type=pa.int64())).equals(
                read(a,group)),group
    state["bounded_replay"]=dict(corpus=chosen["corpus"],mode=chosen["mode"],
        objects=len(sample),identical_sha256=True,matching_stored_feature_groups=True)
    state["post_extraction_audit_passed"]=True
    temp=reports/"feature_validation.tmp"
    write_json(temp,state)
    temp.replace(reports/"feature_validation.json")
    print("All 44 views, 36 masks, graph source hashes and bounded replay verified",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="data/features")
    parser.add_argument("--reports",default="results/features")
    parser.add_argument("--graphs",default="data/graphs")
    parser.add_argument("--graph-reports",default="results/graphs")
    parser.add_argument("--real",default="data/processed")
    parser.add_argument("--synthetic",default="data/synthetic/scenarios")
    parser.add_argument("--corpus-summary",
                        default="results/simulation/anomalies/corpus_summary.csv")
    args=parser.parse_args()
    audit(args.output,args.reports,args.graphs,args.graph_reports,args.real,
          args.synthetic,args.corpus_summary)


if __name__=="__main__":
    main()
