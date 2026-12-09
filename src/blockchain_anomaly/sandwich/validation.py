"""Audit persisted candidate membership, evaluation metrics, and input integrity."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..models.benchmark import choose_threshold
from ..models.data import file_hash
from .data import corpora, real_labels, synthetic_labels
from .experiment import evaluate, span_bin
from .windows import MAX_SLOT_SPAN, MAX_TRADES, SETS, Window


def as_window(row):
    return Window(row.program,row.pool,tuple(row.tx_ids),tuple(row.slots),
                  tuple(row.positions),tuple(row.success))


def check_candidates(frame, source):
    # Independently reconstruct the observed stream index, not from label boundaries.
    s=pd.read_parquet(source/'swaps.parquet',columns=['tx_id','program_id','pool','outcome'])
    s=s[s.outcome.isin(['settled','attempted','rolled_back'])].drop_duplicates(['tx_id','program_id','pool'])
    t=pd.read_parquet(source/'transactions.parquet',columns=['tx_id','slot','tx_index','execution_status'])
    s=s.merge(t,on='tx_id',validate='many_to_one').dropna(subset=['program_id','pool','tx_id','slot','tx_index'])
    streams={}
    expected=0
    for key,g in s.groupby(['program_id','pool']):
        g=g.sort_values(['slot','tx_index'])
        ids=g.tx_id.tolist();slots=g.slot.tolist();positions=g.tx_index.tolist()
        streams[key]=(ids,slots,positions,g.execution_status.eq('success').tolist(),{x:i for i,x in enumerate(ids)})
        for i in range(len(ids)):
            expected+=sum(slots[j]-slots[i]<=MAX_SLOT_SPAN for j in range(i+2,min(len(ids),i+MAX_TRADES)))
    seen=set()
    for r in frame.itertuples(index=False):
        w=as_window(r)
        n=len(w.tx_ids)
        assert 3<=n<=MAX_TRADES and n==r.trades and len(set(w.tx_ids))==n
        assert 0<=r.slot_span<=MAX_SLOT_SPAN and r.slot_span==w.slots[-1]-w.slots[0]
        assert all(a<b for a,b in zip(zip(w.slots,w.positions),list(zip(w.slots,w.positions))[1:]))
        ids,slots,positions,status,idx=streams[(w.program,w.pool)]
        i=idx[w.tx_ids[0]]
        assert tuple(ids[i:i+n])==w.tx_ids and tuple(slots[i:i+n])==w.slots
        assert tuple(positions[i:i+n])==w.positions and tuple(status[i:i+n])==w.success
        key=(w.program,w.pool,w.tx_ids)
        assert key not in seen
        seen.add(key)
    assert len(frame)==expected


def independent_matches(frame,episodes):
    wanted=set().union(*episodes.values())
    index=defaultdict(set)
    sets={}
    for r in frame.itertuples(index=False):
        ids=set(r.tx_ids)
        if ids.intersection(wanted):
            sets[r.candidate]=ids
        for x in ids.intersection(wanted):
            index[x].add(r.candidate)
    inc={e:set.intersection(*(index[t] for t in ids)) for e,ids in episodes.items()}
    exact={e:{i for i in inc[e] if sets[i]==ids} for e,ids in episodes.items()}
    return exact,inc


def run(root,out):
    manifest=json.loads((out/'validation.json').read_text(encoding='utf-8'))
    assert all(file_hash(root/p)==h for p,h in manifest['input_sha256'].items())
    candidates=pd.read_parquet(out/'candidates.parquet')
    features=pd.read_parquet(out/'synthetic_features.parquet')
    real_features=pd.read_parquet(out/'real_features.parquet')
    coverage=pd.read_csv(out/'episode_coverage.csv').set_index(['corpus','episode'])
    detections=pd.read_csv(out/'episode_detection.csv')
    pred=pd.read_parquet(out/'predictions.parquet')
    metrics=pd.read_csv(out/'synthetic_metrics.csv',float_precision='round_trip')
    picks=pd.read_csv(out/'validation_selection.csv')
    pairs=pd.read_csv(out/'real_matches.csv')
    real_pairs=pd.read_csv(out/'real_matched_scores.csv',float_precision='round_trip')
    assert not candidates.duplicated(['corpus','candidate']).any()
    assert not pred.duplicated(['corpus','candidate','model','feature_set']).any()
    assert pred.score.dropna().between(0,1).all()
    np.testing.assert_array_equal(pred.alert,pred.score.notna()&(pred.score>=pred.threshold))
    assert len(candidates)==manifest['candidate_count']
    all_ids=set(); checks=0; matching_refs=0
    sources=[(corpus,split,source/'observed',source) for corpus,split,source in corpora(root)]
    sources.append(('research','real',root/'data/processed/research',None))
    for corpus,split,source,truth in sources:
        frame=candidates[candidates.corpus.eq(corpus)]
        check_candidates(frame,source)
        if truth is not None:
            episodes,labels=synthetic_labels(truth)
            ids=set(pd.read_parquet(source/'transactions.parquet',columns=['tx_id']).tx_id)
            assert not all_ids.intersection(ids)
            all_ids.update(ids)
            table=features[features.corpus.eq(corpus)]
        else:
            episodes,excluded=real_labels(source)
            labels=dict.fromkeys(episodes,1)
            table=real_features
        exact,inc=independent_matches(frame,episodes)
        for e,y in labels.items():
            row=coverage.loc[(corpus,e)]
            assert row.label==y and row.exact_candidates==len(exact[e]) and row.inclusive_candidates==len(inc[e])
            if truth is not None:
                for i in exact[e]:
                    assert table.loc[table.candidate.eq(i),'label'].item()==y
            matching_refs+=len(inc[e])
        if truth is not None:
            expected={i for ids in exact.values() for i in ids}
            assert set(table.loc[table.label.notna(),'candidate'])==expected
        else:
            pub=pd.read_parquet(source/'episodes.parquet',columns=['episode_id','pool']).set_index('episode_id')
            lookup=frame.set_index('candidate')
            for e,ids in inc.items():
                assert all(lookup.loc[i,'pool']==pub.loc[e,'pool'] for i in ids)
            used=set()
            for r in pairs.itertuples(index=False):
                assert r.positive in inc[r.episode]
                if pd.isna(r.unlabeled_control):
                    continue
                a=lookup.loc[r.positive];b=lookup.loc[int(r.unlabeled_control)]
                assert a.program==b.program and a.trades==b.trades
                assert span_bin(as_window(a))==span_bin(as_window(b)) and sum(a.success)==sum(b.success)
                assert not excluded.intersection(b.tx_ids) and not used.intersection(b.tx_ids)
                used.update(b.tx_ids)
        if split=='train':
            continue
        for (model,fs),p in pred[pred.corpus.eq(corpus)].groupby(['model','feature_set']):
            a=p.set_index('candidate').alert.to_dict()
            d=detections[(detections.corpus==corpus)&(detections.model==model)&(detections.feature_set==fs)].set_index('episode')
            assert set(d.index)==set(episodes)
            for e in episodes:
                assert d.loc[e,'exact_detected']==any(a.get(i,False) for i in exact[e])
                assert d.loc[e,'inclusive_detected']==any(a.get(i,False) for i in inc[e])
                assert d.loc[e,'exact_covered']==bool(exact[e]) and d.loc[e,'inclusive_covered']==bool(inc[e])
                checks+=1
    metric_checks=0
    for (model,fs),group in metrics.groupby(['model','feature_set']):
        vp=pred[(pred.model==model)&(pred.feature_set==fs)&pred.split.eq('validation')&pred.label.notna()]
        threshold=group.loc[group.split.eq('validation'),'threshold'].item()
        assert np.all(group.threshold==threshold)
        assert threshold==.5 if fs=='structural_rule' else np.isclose(threshold,choose_threshold(vp.label.astype(int),vp.score))
        for r in group.itertuples(index=False):
            p=pred[(pred.model==model)&(pred.feature_set==fs)&pred.split.eq(r.split)&pred.label.notna()]
            assert set(zip(p.corpus,p.candidate))==set(zip(features.loc[features.split.eq(r.split)&features.label.notna(),'corpus'],features.loc[features.split.eq(r.split)&features.label.notna(),'candidate']))
            for key,value in evaluate(p.label.astype(int).to_numpy(),p.score.to_numpy(),threshold).items():
                assert np.isclose(getattr(r,key),value,atol=1e-12), (model,fs,r.split,key)
            metric_checks+=1
    for r in picks.itertuples():
        pool=metrics[metrics.split.eq('validation')&metrics.feature_set.isin(SETS)]
        if r.scope!='overall':pool=pool[pool.feature_set.eq(r.scope)]
        best=pool.sort_values(['average_precision','model','feature_set'],ascending=[False,True,True]).iloc[0]
        assert (r.model,r.feature_set)==(best.model,best.feature_set)
    real_pred=pred[pred.split.eq('real')].set_index(['model','feature_set','candidate'])
    for r in real_pairs.itertuples(index=False):
        for prefix,candidate in [('positive',r.positive_candidate),('control',r.control_candidate)]:
            row=real_pred.loc[(r.model,r.feature_set,candidate)]
            assert np.isclose(row.score,getattr(r,prefix+'_score'),equal_nan=True)
            assert row.alert==getattr(r,prefix+'_alert')
    manifest['audit']=dict(candidate_rows_checked=len(candidates),metric_rows_recomputed=metric_checks,
        episode_decisions_checked=checks,inclusive_match_references=matching_refs,
        input_hashes_verified=True,stream_order_and_completeness=True,synthetic_disjoint=True,
        real_pool_agreement=True,real_control_matching_verified=True,validation_selection_verified=True)
    (out/'validation.json').write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(manifest['audit']),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--output',type=Path,default=Path('results/sandwich'))
    a=parser.parse_args();run(a.root,a.output)


if __name__=='__main__':
    main()
