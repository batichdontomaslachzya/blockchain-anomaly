"""Post-analysis diagnostics, fixed-cohort expensive comparisons, and replay checks."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from ..graphs.experiment import hashes
from .experiment import (FAMILIES, effects, eligible, fingerprint, mask_rows,
                         missingness, read_view, save_csv, selected)
from .sets import empirical_duplicates, exact, feature_sets, expensive
from .splitting import freeze
from .statistics import effect, describe


def null_reasons(frame, sample, catalog, real):
    """Attribute residual nulls using only persisted observations; retain ambiguity."""
    rows=[]
    for name in frame:
        allowed=eligible(frame,sample,name,catalog,real) if catalog[name]["table"]=="transaction" else (
            pd.Series(True,index=frame.index))
        missing=frame[name].isna() & allowed
        empty=pd.Series(False,index=frame.index)
        unknown=empty.copy()
        undefined=empty.copy()
        absent=empty.copy()
        if name in ("base_fee_atoms","base_compute_units","base_signer_count","base_success"):
            unknown=missing
        elif name.startswith(("fin_native_","asset_")) or name in (
                "base_native_known_atoms","base_native_total_atoms"):
            prefix="asset_" if name.startswith("asset_") else "fin_native_"
            if prefix+"event_count" in frame:
                absent=missing & frame[prefix+"event_count"].eq(0)
                unknown=missing & ~absent & frame[prefix+"unknown_count"].gt(0)
                if name.endswith(("entropy","hhi")):
                    undefined=missing & ~absent & ~unknown & frame[prefix+"volume_atoms"].eq(0)
        elif name.startswith(("struct_","conn_","spectral_")) or name in (
                "hetero_edge_entropy","hetero_program_hhi"):
            undefined=missing
        elif name.startswith("time_"):
            prefix=name.split("_",2)[0]+"_"+name.split("_",2)[1]
            counts=frame[prefix+"_transactions"]
            if name.endswith("mean_interval_seconds"):
                undefined=missing & counts.notna() & counts.lt(2)
                unknown=missing & ~undefined & counts.notna()
            # Anchor missing/no participant cannot be distinguished solely from feature rows.
        remaining=missing & ~(unknown|undefined|absent)
        rows.append(dict(feature=name,source_unavailable=int(unknown.sum()),
                         mathematically_undefined=int(undefined.sum()),
                         no_observed_layer=int(absent.sum()),
                         residual_ambiguous=int(remaining.sum())))
    return rows


def compare_frame(old,new,ignore=()):
    common=[x for x in new if x in old and x not in ignore]
    a=old[common].reset_index(drop=True)
    b=new[common].reset_index(drop=True)
    a=a.where(a.notna(),np.nan)
    b=b.where(b.notna(),np.nan)
    pd.testing.assert_frame_equal(a,b,
                                  check_dtype=False,check_exact=False,rtol=1e-10,atol=1e-12)


def run(root,out):
    started=perf_counter()
    report=root/"results/features"
    state=json.loads((report/"feature_validation.json").read_text(encoding="utf-8"))
    catalog={r["name"]:r for r in csv.DictReader((report/"feature_catalog.csv").open(
        encoding="utf-8",newline=""))}
    source=root/"data/features"
    split=pd.read_parquet(out/"splits.parquet").set_index("tx_id")
    protocol=json.loads((out/"split_protocol.json").read_text(encoding="utf-8"))
    inputs=[out/"splits.parquet",out/"split_protocol.json",report/"feature_catalog.csv",
            report/"feature_validation.json"]
    training={r["corpus"] for r in state["corpora"] if r["split"]=="training"}
    inputs += [root/"data/synthetic/scenarios"/c/"full/ground_truth/membership.parquet"
               for c in sorted(training)]
    before=fingerprint(inputs)
    # Rebuild the frozen splits independently, including group overlaps and class counts.
    with TemporaryDirectory(dir=out) as tmp:
        target=Path(tmp)
        freeze(root,target)
        for file in ("split_summary.csv","split_overlap.csv","split_protocol.json"):
            assert (out/file).read_bytes()==(target/file).read_bytes()
        pd.testing.assert_frame_equal(pd.read_parquet(out/"splits.parquet"),
                                      pd.read_parquet(target/"splits.parquet"))
    observed=pd.read_csv(out/"feature_quality.csv")
    reason_rows=[]; asset_ranges=[]; synth_parts=[]; member_parts=[]; synth_sample=set()
    for item in state["corpora"]:
        corpus,mode=item["corpus"],item["mode"]
        frame,assets=read_view(source/corpus/mode)
        sample=selected(frame,item["expensive_selected"])
        real=corpus in ("research","independent")
        for table,data in (("transaction",frame),("asset",assets)):
            for r in null_reasons(data,sample,catalog,real):
                reason_rows.append(dict(corpus=corpus,mode=mode,table=table,**r))
        # Never combine atomic quantities across mints. Preserve exact decimal ranges.
        for asset,group in assets.groupby(level="asset",sort=True):
            for name in group:
                v=group[name].dropna()
                asset_ranges.append(dict(corpus=corpus,mode=mode,asset=asset,feature=name,
                    rows=len(group),available=len(v),
                    minimum=str(v.min()) if len(v) else None,
                    maximum=str(v.max()) if len(v) else None))
        if corpus=="research" and mode=="full":
            train=frame.loc[split.index[split.analysis_split=="train"]].sort_index()
            train_sample=sample & set(train.index)
            labels=split.loc[train.index,"label"]
            groups=split.loc[train.index,"group"]
        elif corpus in training and mode=="full":
            membership=pd.read_parquet(root/"data/synthetic/scenarios"/corpus/
                "full/ground_truth/membership.parquet").set_index("tx_id").loc[frame.index]
            key=pd.Index([corpus+":"+x for x in frame.index],name="key")
            frame.index=membership.index=key
            synth_parts.append(frame); member_parts.append(membership)
            synth_sample.update(corpus+":"+x for x in sample)
    q=observed.drop(columns=["source_unavailable","mathematically_undefined",
        "no_observed_layer","residual_ambiguous"],errors="ignore").merge(
        pd.DataFrame(reason_rows),on=["corpus","mode","table","feature"],validate="one_to_one")
    assert len(q)==len(observed)
    reason_cols=["source_unavailable","mathematically_undefined","no_observed_layer",
                 "residual_ambiguous"]
    assert (q[reason_cols].sum(axis=1)==q.undefined_or_source_unavailable).all()
    assert (q[reason_cols+["sample_skipped","size_skipped","not_applicable"]].sum(axis=1)
            ==q.missing).all()
    q.to_csv(out/"feature_quality.csv",index=False)
    save_csv(out,"asset_quality_by_asset",asset_ranges)
    previous=pd.read_csv(out/"feature_informativeness.csv")
    rows=effects(train,labels,groups,"real_train",catalog,train_sample,True)
    synth=pd.concat(synth_parts); member=pd.concat(member_parts)
    assert synth.index.equals(member.index)
    scenarios=[]
    extra_descriptions=[]
    for family in FAMILIES:
        mask=member.scenario_family.eq(family) & member.experimental_label.isin(
            ["anomaly","control"])
        sub=synth.loc[mask]
        lab=member.loc[mask,"experimental_label"].eq("anomaly").astype(int)
        clusters=member.loc[mask,"corpus_id"]
        rows.extend(effects(sub,lab,clusters,"synthetic_"+family,catalog,synth_sample,False))
        for value in (0,1):
            m=lab.eq(value)
            scenarios.append(dict(family=family,label=value,transactions=int(m.sum()),
                scenarios=member.loc[lab.index[m],"scenario_id"].nunique(),
                seeds=clusters[m].nunique()))
            for name in sub:
                extra_descriptions.append(dict(domain="synthetic_"+family+
                    ("_anomaly" if value else "_control"),feature=name,group=catalog[name]["group"],
                    **describe(sub.loc[m,name])))
    for value in (0,1):
        for name in train:
            extra_descriptions.append(dict(domain="real_train"+
                ("_phishing" if value else "_unlabeled_control"),feature=name,
                group=catalog[name]["group"],**describe(train.loc[labels.eq(value),name])))
    current=pd.DataFrame(rows)
    compare_frame(previous,current,ignore=("mutual_information_nats",))
    # Replay corrected effect calculations twice on the same real training cohort.
    replay=pd.DataFrame(effects(train,labels,groups,"real_train",catalog,train_sample,True))
    pd.testing.assert_frame_equal(replay,current[current.dataset=="real_train"].reset_index(drop=True))
    current.to_csv(out/"feature_informativeness.csv",index=False)
    save_csv(out,"class_descriptive_statistics",extra_descriptions)
    save_csv(out,"synthetic_scenario_summary",scenarios)
    miss=pd.DataFrame(missingness(train,labels,catalog,train_sample))
    compare_frame(pd.read_csv(out/"missingness_analysis.csv"),miss,ignore=("high_risk",))
    miss.to_csv(out/"missingness_analysis.csv",index=False)
    source_diag=pd.read_csv(out/"source_missingness.csv")
    source_diag["label_total_transactions"]=source_diag.label.map(labels.value_counts())
    source_diag["fraction_with_status"]=source_diag.transactions/source_diag.label_total_transactions
    source_diag.to_csv(out/"source_missingness.csv",index=False)
    red=pd.read_csv(out/"feature_redundancy.csv")
    red=red[red.relation!="empirical_exact_train"]
    dep=pd.read_csv(out/"feature_dependence.csv")
    empirical=(empirical_duplicates(train,dep,"real_train")+
               empirical_duplicates(synth,dep,"synthetic_train"))
    red_rows=red.to_dict("records")+empirical
    save_csv(out,"feature_redundancy",red_rows)
    sets=feature_sets(train,catalog,red_rows,set(miss.loc[miss.high_risk,"feature"]))
    # Financial analysis on a separate, conditionally observed native layer.
    # No class labels are used to choose features or cohort, only to describe counts.
    native=train.loc[train.fin_native_volume_atoms.notna()]
    excluded={"fin_native_event_count","fin_native_known_count","fin_native_unknown_count",
              "fin_native_known_volume_atoms","fin_native_volume_atoms"}
    financial=[]
    conditional_decisions=[]
    for name in native:
        if not name.startswith("fin_native_"):
            continue
        q=describe(native[name])
        if name in excluded:
            reason="baseline-equivalent count/volume or technical proxy"
        elif q["coverage"]<.8 or q["almost_constant"]:
            reason="insufficient coverage or variation on conditional native cohort"
        elif any((lambda e: e["paired"] and not e["mismatches"] and not
                   e["missing_disagreements"])(exact(native[name],native[other]))
                 for other in financial):
            reason="exact duplicate on conditional native cohort"
        else:
            financial.append(name)
            reason="eligible only on conditional observed native layer"
        conditional_decisions.append(dict(feature=name,reason=reason))
    index=native.index[native[financial].notna().all(axis=1)]
    sets["conditional_financial_graph"]=dict(features=financial,decisions=conditional_decisions,
        initial_objects=len(native),complete_case_objects=len(index),
        positive=int(labels.loc[index].sum()),controls=int((1-labels.loc[index]).sum()),
        warning="Conditioning on observed complete native transfers changes the cohort; "
                "not a full-population feature set or proof of generalization.")
    pd.DataFrame({"tx_id":index}).to_parquet(out/"financial_conditional_keys.parquet",index=False)
    sets["split_protocol"]=protocol["primary"]
    sets["expensive_cohort_count"]=len(train_sample)
    sets["policy"]["selection"]="Fixed training-only coverage, variation, semantic and leakage rules."
    # Matched common cohorts for cheap versus expensive comparisons. Group-wide
    # complete-case requirement can be restrictive; report n rather than backfill.
    common_rows=[]; cohort_rows=[]; summaries=[]
    cheap=sets["sets"]["combined_without_redundancy"]
    for group in ("connectivity","temporal","motifs","spectral"):
        names=[n for n in sets["sets"]["experimental_expensive"] if catalog[n]["group"]==group]
        if not names:
            continue
        required=cheap+names
        idx=train.index[train.index.isin(train_sample) & train[required].notna().all(axis=1)]
        summaries.append(dict(group=group,expensive_features=len(names),cheap_features=len(cheap),
            objects=len(idx),positive=int(labels.loc[idx].sum()),
            controls=int((1-labels.loc[idx]).sum()),groups=groups.loc[idx].nunique()))
        cohort_rows.extend(dict(group=group,tx_id=tx) for tx in idx)
        for name in required:
            common_rows.append(dict(cohort=group,feature=name,
                expensive=expensive(name,catalog),
                **effect(train.loc[idx[labels.loc[idx].eq(1)],name],
                         train.loc[idx[labels.loc[idx].eq(0)],name])))
    save_csv(out,"expensive_comparison",common_rows)
    save_csv(out,"expensive_cohort_summary",summaries)
    pd.DataFrame(cohort_rows,columns=["group","tx_id"]).to_parquet(
        out/"expensive_common_keys.parquet",index=False)
    sets["expensive_common_cohorts"]=summaries
    sets["policy"]["experimental"]="Group-specific complete-case common cohort with all reduced cheap features; no technical skip predictors."
    (out/"feature_sets.json").write_text(json.dumps(sets,indent=2,allow_nan=False),encoding="utf-8")
    # Replay one real masked comparison with the same retained keys and sample rule.
    case=next(r for r in state["corpora"] if r["split"]=="training" and r["mode"]=="fields-50")
    c=case["corpus"]
    full,fa=read_view(source/c/"full")
    partial,pa=read_view(source/c/"fields-50")
    replay=pd.DataFrame(mask_rows(full,partial,fa,pa,catalog,selected(full,256),
                                  selected(partial,256),c,"fields-50"))
    old=pd.read_csv(out/"feature_robustness.csv")
    compare_frame(old[(old.corpus==c)&(old["mode"]=="fields-50")],replay)
    assert before==fingerprint(inputs)
    assert all(hashes(source/r["corpus"]/r["mode"])==r["sha256"] for r in state["corpora"])
    validation=json.loads((out/"analysis_validation.json").read_text(encoding="utf-8"))
    validation.update(feature_set_sizes={k:len(v) for k,v in sets["sets"].items()},
        expensive_common_cohorts=summaries,technical_risk_features=int(miss.high_risk.sum()),
        split_replay_equal=True,effect_replay_equal=True,mask_replay_equal=True,
        missing_reason_partition_verified=True,asset_ranges_rows=len(asset_ranges),
        empirical_exact_pairs_real=sum(r["domain"]=="real_train" for r in empirical),
        empirical_exact_pairs_synthetic=sum(r["domain"]=="synthetic_train" for r in empirical),
        conditional_financial_graph=sets["conditional_financial_graph"],
        training_groups=groups.nunique(),synthetic_scenarios=scenarios,
        supplemental_seconds=perf_counter()-started)
    validation["method_notes"]["MI"]=(
        "Empirical mutual information in nats; exact discrete categories <=20 values, "
        "otherwise pooled training decile cuts; finite-sample and discretization bias; no causality.")
    validation["method_notes"]["missingness"]=(
        "Separately attribute source unknown, mathematical undefined, absent observed financial layer, "
        "technical sample/size and not applicable; retain ambiguous residual where evidence is insufficient.")
    (out/"analysis_validation.json").write_text(json.dumps(validation,indent=2),encoding="utf-8")
    print(json.dumps({k:validation[k] for k in ("feature_set_sizes","expensive_common_cohorts",
        "technical_risk_features","asset_ranges_rows","supplemental_seconds")}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--output",type=Path,default=Path("results/feature_analysis"))
    args=parser.parse_args()
    run(args.root,args.output)


if __name__=="__main__":
    main()
