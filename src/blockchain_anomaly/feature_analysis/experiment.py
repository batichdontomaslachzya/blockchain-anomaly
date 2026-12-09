"""Training-only feature investigation on existing persisted feature tables."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..features.catalog import GROUPS
from ..features.local import MAX_MOTIF_N, MAX_PATH_N, MAX_SPECTRAL_N
from ..graphs.experiment import hashes
from .sets import TECHNICAL_PROXIES, expensive, feature_sets, redundancy
from .statistics import bh, describe, domain, effect, numeric, robustness

FAMILIES = ("AAT", "ISA", "STMT")
AMOUNT = "_atoms"


def save_csv(out, name, rows):
    pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)


def read_view(path):
    keys = pd.read_parquet(path / "keys.parquet")
    assert keys.row_id.tolist() == list(range(len(keys)))
    frame = pd.concat([pd.read_parquet(path / (g + ".parquet")) for g in GROUPS], axis=1)
    assert len(frame) == len(keys)
    frame.index = pd.Index(keys.tx_id, name="tx_id")
    assert frame.index.is_unique
    ak = pd.read_parquet(path / "asset_keys.parquet")
    assets = pd.read_parquet(path / "asset_financial.parquet")
    assert ak.row_id.tolist() == list(range(len(ak))) and len(assets) == len(ak)
    assets.index = pd.MultiIndex.from_frame(ak[["tx_id", "asset"]])
    assert assets.index.is_unique
    return frame, assets


def selected(frame, count):
    return set(sorted(frame.index, key=lambda x: (hashlib.md5(x.encode()).hexdigest(),x))[:count])


def eligible(frame, sample, name, catalog, real):
    if not expensive(name, catalog):
        return pd.Series(True, index=frame.index)
    applicability = catalog[name]["applicability"]
    if applicability in ("real","synthetic") and applicability != ("real" if real else "synthetic"):
        return pd.Series(False, index=frame.index)
    mask = pd.Series(frame.index.isin(sample), index=frame.index)
    group = catalog[name]["group"]
    limit = (MAX_MOTIF_N if group=="motifs" else MAX_SPECTRAL_N if group=="spectral"
             else MAX_PATH_N if group=="connectivity" else None)
    if limit is not None:
        mask &= frame.struct_nodes <= limit
    return mask


def view_quality(frame, assets, item, catalog, sample):
    rows = []
    real = item["corpus"] in ("research","independent")
    by_name = {r["feature"]:r for r in item["coverage"]}
    for name in frame:
        q = describe(frame[name])
        prior = by_name[name]
        assert q["available"] == prior["nonnull"]
        assert q["distinct"] == prior["distinct"]
        assert q["infinity"] == prior["infinity"] == 0
        applicable = catalog[name]["applicability"]
        na = len(frame) if applicable in ("real","synthetic") and applicable != (
            "real" if real else "synthetic") else 0
        sample_skip = len(frame)-len(sample) if expensive(name,catalog) and not na else 0
        allowed = eligible(frame,sample,name,catalog,real)
        size_skip = len(sample)-int(allowed.sum()) if expensive(name,catalog) and not na else 0
        assert sample_skip+size_skip == prior["skipped"]
        assert na == prior["not_applicable"]
        # The extractor's residual null bucket includes both unknown source observations
        # and undefined formula results. Do not invent a finer attribution.
        rows.append(dict(corpus=item["corpus"],mode=item["mode"],split=item["split"],
                         scope="all_observed_unlabeled",table="transaction",
                         feature=name,group=catalog[name]["group"],**q,
                         nan=prior["nan"],sample_skipped=sample_skip,size_skipped=size_skip,
                         not_applicable=na,undefined_or_source_unavailable=prior["undefined"],
                         null_contract=catalog[name]["missing"]))
    for name in assets:
        prior=by_name[name]
        # All-asset counts only; amount distributions must stay per asset.
        counts=assets[name].dropna().value_counts()
        assert len(counts)==prior["distinct"]
        rows.append(dict(corpus=item["corpus"],mode=item["mode"],split=item["split"],
                         scope="all_observed_unlabeled",table="asset",feature=name,
                         group="financial",rows=len(assets),available=prior["nonnull"],
                         missing=prior["null"],coverage=prior["nonnull"]/len(assets)
                         if len(assets) else None,distinct=prior["distinct"],
                         constant=prior["constant"],almost_constant=bool(
                             len(counts) and counts.iloc[0]/prior["nonnull"]>=.99),
                         nan=prior["nan"],infinity=prior["infinity"],sample_skipped=0,
                         size_skipped=0,not_applicable=prior["not_applicable"],
                         undefined_or_source_unavailable=prior["undefined"],
                         null_contract=catalog[name]["missing"]))
    return rows


def descriptive(frame, name, catalog, sample, real):
    rows = []
    for feature in frame:
        ok=eligible(frame,sample,feature,catalog,real)
        q=describe(frame[feature])
        rows.append(dict(domain=name,feature=feature,group=catalog[feature]["group"],
                         eligible=int(ok.sum()),technical_or_na=int((~ok).sum()),
                         eligible_missing=int(frame.loc[ok,feature].isna().sum()),**q))
    return rows


def asset_descriptive(assets, corpus):
    rows=[]
    for asset,group in assets.groupby(level="asset",sort=True):
        for name in group:
            rows.append(dict(corpus=corpus,asset=asset,feature=name,**describe(group[name])))
    return rows


def dependence(frame, catalog, dataset, sample, real):
    rows=[]
    numeric_frame=pd.DataFrame({n:numeric(frame[n]) for n in frame},index=frame.index)
    # Pairwise available rows; technical sampling not treated as an observed value.
    available=numeric_frame.notna().astype("int64")
    counts=available.T.dot(available)
    for method in ("spearman","pearson"):
        matrix=numeric_frame.corr(method=method,min_periods=3)
        for i,a in enumerate(matrix.columns):
            for b in matrix.columns[i+1:]:
                v=matrix.loc[a,b]
                rows.append(dict(domain=dataset,method=method,feature=a,other=b,
                                 group=catalog[a]["group"],other_group=catalog[b]["group"],
                                 n=int(counts.loc[a,b]),correlation=float(v) if pd.notna(v) else None,
                                 expensive_pair=expensive(a,catalog) or expensive(b,catalog)))
    return rows


def effects(frame, labels, groups, dataset, catalog, sample, real):
    assert frame.index.equals(labels.index) and frame.index.equals(groups.index)
    rows=[]
    for name in frame:
        ok=eligible(frame,sample,name,catalog,real)
        pos=ok & labels.eq(1)
        ctrl=ok & labels.eq(0)
        x,y=frame.loc[pos,name],frame.loc[ctrl,name]
        pg=groups[pos & frame[name].notna()].nunique()
        cg=groups[ctrl & frame[name].notna()].nunique()
        row=dict(dataset=dataset,feature=name,group=catalog[name]["group"],
                 expensive=expensive(name,catalog),eligible_positive=int(pos.sum()),
                 eligible_control=int(ctrl.sum()),positive_clusters=int(pg),control_clusters=int(cg),
                 significance="descriptive_only_dependent_rows",ci_low=None,ci_high=None,
                 **effect(x,y))
        # Actual dependence is at connected component (real) or seed (synthetic)
        # level. Neither study has enough independent clusters for valid cluster inference.
        rows.append(row)
    for flag in (False,True):
        indices=[i for i,r in enumerate(rows) if r["expensive"]==flag]
        adjusted=bh([rows[i].get("nominal_p",np.nan) for i in indices])
        for i,p in zip(indices,adjusted):
            rows[i]["nominal_bh_q"]=float(p) if np.isfinite(p) else None
    return rows


def missingness(frame, labels, catalog, sample):
    rows=[]
    for name in frame:
        ok=eligible(frame,sample,name,catalog,True)
        a,b=ok & labels.eq(1),ok & labels.eq(0)
        pa=frame.loc[a,name].notna().mean() if a.any() else np.nan
        pb=frame.loc[b,name].notna().mean() if b.any() else np.nan
        gap=pa-pb
        rows.append(dict(feature=name,group=catalog[name]["group"],
                         expensive=expensive(name,catalog),eligible_positive=int(a.sum()),
                         eligible_control=int(b.sum()),positive_coverage=pa,control_coverage=pb,
                         gap=gap,technical_proxy=name in TECHNICAL_PROXIES,
                         high_risk=bool(name in TECHNICAL_PROXIES or
                                        (np.isfinite(gap) and abs(gap)>=.2)),
                         positive_not_computed_or_na=int((~ok & labels.eq(1)).sum()),
                         control_not_computed_or_na=int((~ok & labels.eq(0)).sum()),
                         reason=catalog[name]["missing"]))
    return rows


def source_diagnostics(root, ids, labels):
    source=root/"data/processed/research"
    import duckdb
    with duckdb.connect() as db:
        db.register("chosen",pd.DataFrame({"tx_id":list(ids)}))
        rows=[]
        for table,field in (("transactions","instruction_status"),("transactions","alt_status"),
                            ("instructions","parse_status"),("instructions","operation")):
            path=str(source/(table+".parquet")).replace("'","''")
            df=db.execute(f"""SELECT tx_id,CAST({field} AS VARCHAR) AS value,count(*) AS n
                FROM read_parquet('{path}') SEMI JOIN chosen USING(tx_id) GROUP BY ALL""").df()
            df["label"]=df.tx_id.map(labels)
            for (label,value),part in df.groupby(["label","value"],dropna=False):
                rows.append(dict(table=table,field=field,label=int(label),
                                 value=value,records=int(part.n.sum()),
                                 transactions=part.tx_id.nunique()))
        path=str(source/"transfers.parquet").replace("'","''")
        df=db.execute(f"""SELECT tx_id,asset_type,amount_atoms IS NULL AS unknown,count(*) AS n
            FROM read_parquet('{path}') SEMI JOIN chosen USING(tx_id) GROUP BY ALL""").df()
        df["label"]=df.tx_id.map(labels)
        for (label,asset,unknown),part in df.groupby(["label","asset_type","unknown"],dropna=False):
            rows.append(dict(table="transfers",field="amount_unknown:"+str(asset),label=int(label),
                             value=str(unknown),records=int(part.n.sum()),
                             transactions=part.tx_id.nunique()))
    return rows


def mask_rows(full,partial,fa,pa,catalog,full_sample,partial_sample,corpus,mode):
    assert set(partial.index)<=set(full.index)
    assert set(pa.index)<=set(fa.index)
    rows=[]
    for name in full:
        index=partial.index
        if expensive(name,catalog):
            a=eligible(full,full_sample,name,catalog,False)
            b=eligible(partial,partial_sample,name,catalog,False)
            index=index[a.reindex(index).to_numpy() & b.to_numpy()]
        rows.append(dict(corpus=corpus,mode=mode,table="transaction",asset=None,feature=name,
                         full_objects=len(full),masked_objects=len(partial),
                         **robustness(full.loc[index,name],partial.loc[index,name])))
    for asset,group in pa.groupby(level="asset"):
        for name in pa:
            rows.append(dict(corpus=corpus,mode=mode,table="asset",asset=asset,feature=name,
                             full_objects=len(fa.xs(asset,level="asset",drop_level=False)),
                             masked_objects=len(group),
                             **robustness(fa.loc[group.index,name],group[name])))
    return rows


def fingerprint(paths):
    result={}
    for path in paths:
        h=hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda:f.read(1024*1024),b""):
                h.update(chunk)
        result[str(path)]=h.hexdigest()
    return result


def run(root, out):
    started=perf_counter()
    source=root/"data/features"
    reports=root/"results/features"
    state=json.loads((reports/"feature_validation.json").read_text(encoding="utf-8"))
    assert state["post_extraction_audit_passed"] and state["all_views_completed"]
    catalog={r["name"]:r for r in csv.DictReader((reports/"feature_catalog.csv").open(
        encoding="utf-8",newline=""))}
    assert len(catalog)==183
    split=pd.read_parquet(out/"splits.parquet").set_index("tx_id")
    protocol=json.loads((out/"split_protocol.json").read_text(encoding="utf-8"))
    train_ids=split.index[split.analysis_split=="train"]
    assert split.index.is_unique and not set(train_ids)&set(split.index[split.analysis_split!="train"])
    inputs=[reports/"feature_validation.json",reports/"feature_catalog.csv",
            root/"data/processed/research/labels.parquet",
            root/"data/processed/research/transactions.parquet",
            root/"data/processed/research/transaction_accounts.parquet",
            root/"data/processed/research/instructions.parquet",
            root/"data/processed/research/transfers.parquet",
            out/"splits.parquet",out/"split_protocol.json"]
    training={r["corpus"] for r in state["corpora"] if r["split"]=="training"}
    inputs += [root/"data/synthetic/scenarios"/c/"full/ground_truth/membership.parquet"
               for c in sorted(training)]
    before=fingerprint(inputs)
    quality, descriptions, assets_stats, redundancies, correlations = [],[],[],[],[]
    informative, robust, domain_rows, synth_parts, synth_samples, memberships=[],[],[],[],[],[]
    train=None
    full_cache={}
    for item in state["corpora"]:
        corpus,mode=item["corpus"],item["mode"]
        path=source/corpus/mode
        assert hashes(path)==item["sha256"]
        frame,assets=read_view(path)
        sample=selected(frame,item["expensive_selected"])
        quality.extend(view_quality(frame,assets,item,catalog,sample))
        if corpus=="research" and mode=="full":
            train=frame.loc[train_ids].sort_index()
            train_sample=sample & set(train.index)
            la=split.loc[train.index,"label"]
            groups=split.loc[train.index,"group"]
            descriptions.extend(descriptive(train,"real_train",catalog,train_sample,True))
            assets_stats.extend(asset_descriptive(
                assets[assets.index.get_level_values("tx_id").isin(train.index)],"real_train"))
            redundancies.extend(redundancy(train,"real_train"))
            correlations.extend(dependence(train,catalog,"real_train",train_sample,True))
            informative.extend(effects(train,la,groups,"real_train",catalog,train_sample,True))
            miss=missingness(train,la,catalog,train_sample)
            save_csv(out,"source_missingness",source_diagnostics(root,train.index,la))
            # Persist explicit object cohort for comparable expensive experiments.
            pd.DataFrame({"tx_id":sorted(train_sample)}).to_parquet(
                out/"expensive_train_keys.parquet",index=False)
        elif corpus in training:
            if mode=="full":
                membership=pd.read_parquet(root/"data/synthetic/scenarios"/corpus/
                    "full/ground_truth/membership.parquet").set_index("tx_id")
                membership=membership.loc[frame.index]
                assert membership.index.is_unique
                # Use corpus-qualified keys even though source IDs are distinct.
                f=frame.copy(); f.index=pd.Index([corpus+":"+x for x in frame.index],name="key")
                m=membership.copy(); m.index=f.index
                memberships.append(m)
                synth_parts.append(f)
                synth_samples.extend(corpus+":"+x for x in sample)
                assets_stats.extend(asset_descriptive(assets,corpus))
                full_cache[corpus]=(frame,assets,sample)
                redundancies.extend(redundancy(frame,corpus))
            else:
                full,fa,fs=full_cache[corpus]
                robust.extend(mask_rows(full,frame,fa,assets,catalog,fs,sample,corpus,mode))
                if mode=="fields-50":
                    del full_cache[corpus]
        print("QUALITY",corpus,mode,len(frame),flush=True)
    assert train is not None and len(synth_parts)==3
    synth=pd.concat(synth_parts); membership=pd.concat(memberships); sample=set(synth_samples)
    assert synth.index.is_unique and membership.index.equals(synth.index)
    descriptions.extend(descriptive(synth,"synthetic_train",catalog,sample,False))
    correlations.extend(dependence(synth,catalog,"synthetic_train",sample,False))
    for family in FAMILIES:
        mask=membership.scenario_family.eq(family) & membership.experimental_label.isin(
            ["anomaly","control"])
        sub=synth.loc[mask]
        labels=membership.loc[mask,"experimental_label"].eq("anomaly").astype(int)
        clusters=membership.loc[mask,"corpus_id"]
        descriptions.extend(descriptive(sub,"synthetic_"+family,catalog,sample,False))
        informative.extend(effects(sub,labels,clusters,"synthetic_"+family,catalog,sample,False))
    for name in train:
        a=train.loc[eligible(train,train_sample,name,catalog,True),name]
        b=synth.loc[eligible(synth,sample,name,catalog,False),name]
        domain_rows.append(dict(feature=name,group=catalog[name]["group"],
                                expensive=expensive(name,catalog),**domain(a,b)))
    for r in correlations:
        if r["method"]=="spearman" and r["correlation"] is not None and abs(r["correlation"])>=.95:
            redundancies.append(dict(domain=r["domain"],feature=r["feature"],
                reference=r["other"],relation="statistical_spearman_not_identity",
                paired=r["n"],correlation=r["correlation"],confirmed=False))
    sets=feature_sets(train,catalog,redundancies,{r["feature"] for r in miss if r["high_risk"]})
    sets["split_protocol"]=protocol["primary"]
    sets["expensive_cohort_count"]=len(train_sample)
    sets["policy"]["selection"]="Fixed coverage/variation/semantic and missingness thresholds; no test/held-out labels."
    # Save training-only data summaries, not feature matrices or identifiers as predictors.
    for name,rows in (("feature_quality",quality),("descriptive_statistics",descriptions),
                      ("asset_descriptive_statistics",assets_stats),("feature_redundancy",redundancies),
                      ("feature_dependence",correlations),("feature_informativeness",informative),
                      ("missingness_analysis",miss),("feature_robustness",robust),
                      ("domain_comparison",domain_rows)):
        save_csv(out,name,rows)
    (out/"feature_sets.json").write_text(json.dumps(sets,indent=2,allow_nan=False),encoding="utf-8")
    assert before==fingerprint(inputs)
    assert all(hashes(source/r["corpus"]/r["mode"])==r["sha256"] for r in state["corpora"])
    result=dict(views=len(state["corpora"]),training_real=len(train),training_synthetic=len(synth),
                split=protocol,source_hashes_unchanged=True,feature_hashes_unchanged=True,
                catalog=len(catalog),quality_rows=len(quality),robustness_rows=len(robust),
                inference="Exploratory; no confirmed significance or cluster CI with "
                          "insufficient independent components/seeds.",
                method_notes={
                    "mann_whitney":"U=sum pairwise wins plus half ties; nominal asymptotic p assumes independent rows.",
                    "cliff_delta":"2U/(n_positive*n_control)-1; descriptive rank effect.",
                    "MI":"Empirical mutual information in nats, sum p(x,y)log(p(x,y)/(p(x)p(y))); "
                         "exact categories up to 20 values, otherwise pooled training deciles; "
                         "discretization and finite-sample bias; no causality.",
                    "BH":"Monotone min(m*p/rank), separate cheap/expensive families; nominal only.",
                    "correlation":"Pairwise complete cases; rank Spearman and descriptive linear Pearson; "
                                  "no significance, Pearson sensitive to outliers.",
                    "missingness":"Source unknown and mathematical undefined share extractor residual bucket; "
                                  "technical sample/size and not-applicable are separately counted.",
                    "domain":"KS distance and standardized mean difference, descriptive; native atoms only "
                             "for amounts, asset-level summaries per asset.",
                    "numeric":"Decimal preserved for exact checks; approximate float64 for statistics; "
                              "near-equal large atoms can collapse in float64 ranks.",
                    "robustness":"Retained matched IDs only; expensive intersection of eligible cohorts; "
                                 "rank/relative change pairwise; no imputation.",
                    "synthetic":"AAT/ISA/STMT separately; sandwich not treated as a transaction classifier; "
                                "synthetic labels not evidence of real phishing."},
                feature_set_sizes={k:len(v) for k,v in sets["sets"].items()},
                elapsed_seconds=perf_counter()-started)
    (out/"analysis_validation.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in ("method_notes","split")}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--output",type=Path,default=Path("results/feature_analysis"))
    args=parser.parse_args()
    if not (args.output/"splits.parquet").exists():
        from .splitting import freeze
        freeze(args.root,args.output)
    run(args.root,args.output)


if __name__=="__main__":
    main()
