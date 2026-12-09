"""Reproducible, corpus-isolated feature extraction and bounded experiments."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from ..graphs.construction import connect, quote
from ..graphs.experiment import PeakMemory, hashes, inputs, write_csv, write_json
from .catalog import CATALOG, GROUPS, REAL_WINDOWS, SYNTHETIC_WINDOWS
from .extraction import extract
from .validation import known_redundancy, numerical_examples, validate_tables

EXPENSIVE_LIMIT=256


def research_selection(source):
    # External labels specify membership only. The extractor accepts IDs, never labels.
    with connect() as db:
        path=quote(Path(source)/"labels.parquet")
        selected={}
        for kind in ("phishing","phishing_control"):
            selected[kind]={r[0] for r in db.execute(f"""
                SELECT DISTINCT observed_tx_id FROM read_parquet({path})
                WHERE label_kind=? AND observed_tx_id IS NOT NULL
            """,[kind]).fetchall()}
    assert len(selected["phishing"])==1440 and len(selected["phishing_control"])==5000
    assert not selected["phishing"] & selected["phishing_control"]
    return sorted(set.union(*selected.values())),{k:len(v) for k,v in selected.items()}


def identity(record):
    return {k:record[k] for k in ("corpus","mode","split")}


def process(record,graph_root,destination,ids,limit=None,expensive_limit=EXPENSIVE_LIMIT):
    domain="real" if record["corpus"] in ("research","independent") else "synthetic"
    graph=Path(graph_root)/record["corpus"]/record["mode"]
    with PeakMemory() as peak:
        result=extract(record["source"],graph,destination,
            ids=ids,limit=limit,expensive_limit=expensive_limit,
            windows=REAL_WINDOWS if domain=="real" else SYNTHETIC_WINDOWS,domain=domain)
        result["checks"]=validate_tables(destination)
        result["sha256"]=hashes(destination)
    result["peak_rss_bytes"]=peak.peak
    result.update(identity(record))
    return result


def pilot(records,graph_root,output,research_ids):
    result=[]
    examples=[(records[0],research_ids,200,64),
              (next(r for r in records if r["split"]=="training"),None,1000,256)]
    for record,ids,limit,sample in examples:
        with TemporaryDirectory(dir=output) as temp:
            row=process(record,graph_root,Path(temp)/"pilot",ids,limit,sample)
        entry={k:v for k,v in row.items() if k not in ("coverage","sha256","duplicates")}
        entry["estimated_core_seconds_per_object"]=sum(
            row["group_seconds"].get(k,0) for k in
            ("baseline","assembly","structural","connectivity","heterogeneous","financial")
        )/row["objects"]
        result.append(entry)
        print("PILOT",record["corpus"],row["objects"],round(row["seconds"],3),
              "seconds",flush=True)
    return result


def persist(reports,state):
    rows,coverage,groups,performance=[],[],[],[]
    for item in state["corpora"]:
        ids=identity(item)
        cov=item["coverage"]
        total={k:sum(r[k] for r in cov) for k in
               ("nonnull","null","skipped","undefined","not_applicable","nan","infinity")}
        rows.append(dict(ids,objects=item["objects"],asset_objects=item["asset_objects"],
                         expensive_selected=item["expensive_selected"],
                         temporal_computed=item["temporal_computed"],bytes=item["bytes"],**total))
        coverage.extend(dict(ids,**r) for r in cov)
        for group in GROUPS:
            relevant=[r for r in cov if r["group"]==group]
            groups.append(dict(ids,group=group,transaction_features=sum(
                r["table"]=="transaction" for r in relevant),
                asset_features=sum(r["table"]=="asset" for r in relevant),
                seconds=item["group_seconds"].get(group,0),
                **{k:sum(r[k] for r in relevant) for k in
                   ("rows","nonnull","null","skipped","undefined","not_applicable")},
                constant_features=sum(r["constant"] for r in relevant),
                sample_skipped_objects=item["skip_reasons"].get(group+"_sample",0),
                size_skipped_objects=item["skip_reasons"].get(group+"_size",0)))
        performance.append(dict(ids,objects=item["objects"],asset_objects=item["asset_objects"],
            seconds=item["seconds"],peak_rss_bytes=item["peak_rss_bytes"],
            objects_per_second=item["objects"]/item["seconds"],bytes=item["bytes"],
            **{k+"_seconds":item["group_seconds"].get(k,0)
               for k in (*GROUPS,"assembly","batch_and_io")}))
    if rows:
        for name,content in (("feature_summary",rows),("feature_coverage",coverage),
                             ("feature_group_summary",groups),("feature_performance",performance)):
            write_csv(reports/(name+".csv"),content)
    # Write atomically: a completed view is never inferred from partial progress.
    temp=reports/"feature_validation.tmp"
    write_json(temp,state)
    temp.replace(reports/"feature_validation.json")


def run(output,reports,graph_root,real_root,synthetic_root,corpus_summary,resume=False):
    output,reports=Path(output),Path(reports)
    if not resume and (output.exists() or reports.exists()):
        raise FileExistsError("Output and reports must be new directories")
    output.mkdir(parents=True,exist_ok=resume)
    reports.mkdir(parents=True,exist_ok=resume)
    records=list(inputs(real_root,synthetic_root,corpus_summary))
    ids,selection=research_selection(Path(real_root)/"research")
    assert len(records)==44
    if resume:
        state=json.loads((reports/"feature_validation.json").read_text(encoding="utf-8"))
        assert state["selection"]==selection
        if not state["corpora"]:
            write_csv(reports/"feature_catalog.csv",CATALOG)
        else:
            with (reports/"feature_catalog.csv").open(encoding="utf-8",newline="") as file:
                assert list(csv.DictReader(file))==CATALOG
        for item in state["corpora"]:
            assert hashes(output/item["corpus"]/item["mode"])==item["sha256"]
    else:
        write_csv(reports/"feature_catalog.csv",CATALOG)
        write_csv(reports/"numerical_examples.csv",numerical_examples())
        state=dict(selection=selection,expensive_limit=EXPENSIVE_LIMIT,
                   feature_count=dict(Counter(r["group"] for r in CATALOG)),
                   redundancy=known_redundancy(),corpora=[],
                   sampling="MD5 order of transaction ID, independent of labels and values",
                   temporal_windows=dict(real=REAL_WINDOWS,synthetic=SYNTHETIC_WINDOWS),
                   predictor_alignment="keys.parquet row_id matches row position in each group; "
                       "asset_keys separately aligns asset_financial.parquet",
                   pilot=pilot(records,graph_root,output,ids))
        persist(reports,state)
    done={(r["corpus"],r["mode"]) for r in state["corpora"]}
    for record in records:
        key=record["corpus"],record["mode"]
        if key in done:
            continue
        dest=output/key[0]/key[1]
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            raise FileExistsError(dest)
        with TemporaryDirectory(dir=output) as temp:
            path=Path(temp)/"completed"
            item=process(record,graph_root,path,ids if key[0]=="research" else None)
            path.rename(dest)
        state["corpora"].append(item)
        persist(reports,state)
        print(key[0],key[1],item["objects"],round(item["seconds"],3),
              "seconds; RSS",item["peak_rss_bytes"],flush=True)
    assert len(state["corpora"])==44
    state["all_feature_hashes_verified"]=all(
        hashes(output/r["corpus"]/r["mode"])==r["sha256"] for r in state["corpora"])
    assert state["all_feature_hashes_verified"]
    state["all_views_completed"]=True
    persist(reports,state)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="data/features")
    parser.add_argument("--reports",default="results/features")
    parser.add_argument("--graphs",default="data/graphs")
    parser.add_argument("--real",default="data/processed")
    parser.add_argument("--synthetic",default="data/synthetic/scenarios")
    parser.add_argument("--corpus-summary",
                        default="results/simulation/anomalies/corpus_summary.csv")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    run(args.output,args.reports,args.graphs,args.real,args.synthetic,
        args.corpus_summary,args.resume)


if __name__=="__main__":
    main()
