"""Synthetic training and retrospective real positive/unlabeled evaluation."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..models.benchmark import choose_threshold, fit_model, model_factories, scores
from ..models.data import file_hash
from .data import corpora, observed, real_labels, synthetic_labels
from .windows import MAX_SLOT_SPAN, MAX_TRADES, SETS, direction_rule, features, match_windows

RULES = ('outer_signer_overlap','rule_outer_signer','rule_direction')


def span_bin(w):
    span = w.slots[-1]-w.slots[0]
    return 0 if span==0 else 1 if span<=2 else 2 if span<=8 else 3


def match_controls(candidates, positive, excluded):
    """One disjoint unlabeled control per selected positive, exact program/size/span bin/success count."""
    bins = defaultdict(list)
    for i,w in enumerate(candidates):
        if not excluded.intersection(w.tx_ids):
            bins[(w.program,len(w.tx_ids),span_bin(w),sum(w.success))].append(i)
    used, matches = set(), {}
    for episode,i in sorted(positive.items()):
        w = candidates[i]
        key = (w.program,len(w.tx_ids),span_bin(w),sum(w.success))
        choices = sorted(bins[key], key=lambda j:(candidates[j].pool!=w.pool,
                         abs(candidates[j].slots[-1]-candidates[j].slots[0]-w.slots[-1]+w.slots[0]),
                         abs(candidates[j].slots[0]-w.slots[0]),j))
        for j in choices:
            if not used.intersection(candidates[j].tx_ids):
                matches[episode] = j
                used.update(candidates[j].tx_ids)
                break
    return matches


def candidate_rows(corpus, split, candidates):
    return [dict(corpus=corpus,split=split,candidate=i,program=w.program,pool=w.pool,
                 tx_ids=list(w.tx_ids),slots=list(w.slots),positions=list(w.positions),
                 success=list(w.success),
                 trades=len(w.tx_ids),slot_span=w.slots[-1]-w.slots[0])
            for i,w in enumerate(candidates)]


def featurize(corpus, split, candidates, signers, accounts, directions, ids):
    rows = []
    for i in sorted(ids):
        w = candidates[i]
        f = features(w,signers,accounts)
        rows.append(dict(corpus=corpus,split=split,candidate=i,**f,
                         rule_direction=direction_rule(w,f,directions,signers)))
    return pd.DataFrame(rows)


def label_candidates(exact, labels):
    owners = defaultdict(list)
    for episode, ids in exact.items():
        for i in ids:
            owners[i].append(episode)
    out = {}
    for i, eps in owners.items():
        values = {labels[e] for e in eps}
        if len(values)!=1:
            raise ValueError('Conflicting candidate labels')
        out[i] = values.pop()
    return out


def episode_rows(corpus, split, episodes, labels, exact, inclusive):
    return [dict(corpus=corpus,split=split,episode=e,label=labels[e],legs=len(v),
                 exact_candidates=len(exact[e]),inclusive_candidates=len(inclusive[e]))
            for e,v in episodes.items()]


def episode_detection(corpus, split, model, fs, labels, exact, inclusive, alerts):
    return [dict(corpus=corpus,split=split,model=model,feature_set=fs,episode=e,label=y,
                 exact_covered=bool(exact[e]),inclusive_covered=bool(inclusive[e]),
                 exact_detected=any(alerts.get(i,False) for i in exact[e]),
                 inclusive_detected=any(alerts.get(i,False) for i in inclusive[e]))
            for e,y in labels.items()]


def evaluate(y,p,threshold):
    p = np.asarray(p,dtype=float)
    valid = np.isfinite(p)
    if not valid.any() or len(set(y[valid]))<2:
        return dict(objects=int(valid.sum()), positives=int(y[valid].sum()),
                    total_objects=len(y), abstentions=int((~valid).sum()), threshold=threshold)
    return dict(**scores(y[valid],p[valid],threshold),total_objects=len(y),
                abstentions=int((~valid).sum()))


def run(root,out):
    out.mkdir(parents=True,exist_ok=True)
    candidate_inventory, ep_inventory, synthetic, domains = [],[],[],{}
    fingerprints = {}
    def fingerprint(path):
        key = path.relative_to(root).as_posix()
        fingerprints[key] = file_hash(path)
    fingerprint(root/'results/features/feature_validation.json')
    for corpus,split,source in corpora(root):
        for p in (source/'observed/swaps.parquet',source/'observed/transactions.parquet',
                  source/'ground_truth/membership.parquet',root/'data/graphs'/corpus/'full/edges.parquet'):
            fingerprint(p)
        candidates,signers,accounts,directions = observed(root,corpus,source/'observed')
        candidate_inventory.extend(candidate_rows(corpus,split,candidates))
        # Labels are opened only after candidate generation.
        episodes,labels = synthetic_labels(source)
        exact = match_windows(candidates,episodes)
        inclusive = match_windows(candidates,episodes,exact=False)
        mapping = label_candidates(exact,labels)
        selected = set(mapping).union(*(set(v) for v in inclusive.values()))
        frame = featurize(corpus,split,candidates,signers,accounts,directions,selected)
        frame['label'] = frame.candidate.map(mapping)
        synthetic.append(frame)
        ep_inventory.extend(episode_rows(corpus,split,episodes,labels,exact,inclusive))
        domains[corpus] = (split,labels,exact,inclusive,frame)
        print(corpus,split,'candidates',len(candidates),'exact',sum(map(bool,exact.values())),
              'inclusive',sum(map(bool,inclusive.values())),flush=True)
    source = root/'data/processed/research'
    for p in (source/'swaps.parquet',source/'transactions.parquet',source/'episodes.parquet',
              source/'episode_transactions.parquet',root/'data/graphs/research/full/edges.parquet'):
        fingerprint(p)
    candidates,signers,accounts,directions = observed(root,'research',source)
    candidate_inventory.extend(candidate_rows('research','real',candidates))
    episodes,excluded = real_labels(source)
    labels = dict.fromkeys(episodes,1)
    exact = match_windows(candidates,episodes)
    inclusive = match_windows(candidates,episodes,exact=False)
    representative = {e:min(ids,key=lambda i:(len(candidates[i].tx_ids),
                      candidates[i].slots[-1]-candidates[i].slots[0],i))
                      for e,ids in inclusive.items() if ids}
    matches = match_controls(candidates,representative,excluded)
    selected = set(matches.values()).union(*(set(v) for v in inclusive.values()))
    real = featurize('research','real',candidates,signers,accounts,directions,selected)
    ep_inventory.extend(episode_rows('research','real',episodes,labels,exact,inclusive))
    print('real candidates',len(candidates),'exact',sum(map(bool,exact.values())),
          'inclusive',len(representative),'matched controls',len(matches),flush=True)
    pd.DataFrame(candidate_inventory).to_parquet(out/'candidates.parquet',index=False)
    pd.DataFrame(ep_inventory).to_csv(out/'episode_coverage.csv',index=False)
    all_synthetic = pd.concat(synthetic,ignore_index=True)
    all_synthetic.to_parquet(out/'synthetic_features.parquet',index=False)
    real.to_parquet(out/'real_features.parquet',index=False)
    pairs = pd.DataFrame([dict(episode=e,positive=i,unlabeled_control=matches.get(e))
                          for e,i in representative.items()])
    pairs.to_csv(out/'real_matches.csv',index=False)
    labeled = all_synthetic.dropna(subset=['label'])
    train = labeled[labeled.split.eq('train')]
    val = labeled[labeled.split.eq('validation')]
    assert set(train.label)==set(val.label)=={0,1}
    # All choices made before test or real evaluation.
    configs = []
    factories = model_factories()
    assert len(factories)==5
    for fs,names in SETS.items():
        for model,factory in factories.items():
            pipeline,status = fit_model(model,factory,train[list(names)].to_numpy(),train.label.astype(int).to_numpy())
            threshold = choose_threshold(val.label.astype(int),pipeline.predict_proba(val[list(names)].to_numpy())[:,1])
            configs.append((model,fs,threshold,pipeline,status))
    configs.extend((rule,'structural_rule',.5,None,'fixed_rule') for rule in RULES)
    metrics, predictions, detections, real_rows = [],[],[],[]
    for model,fs,threshold,pipeline,status in configs:
        def predict(frame):
            if pipeline is None:
                return frame[model].to_numpy(dtype=float)
            if frame.empty:
                return np.array([],dtype=float)
            return pipeline.predict_proba(frame[list(SETS[fs])].to_numpy())[:,1]
        for split in ('validation','test','held_out'):
            frame = labeled[labeled.split.eq(split)]
            p = predict(frame)
            metrics.append(dict(split=split,model=model,feature_set=fs,fit_status=status,
                                **evaluate(frame.label.astype(int).to_numpy(),p,threshold)))
        for corpus,(split,ls,ex,inc,frame) in domains.items():
            if split=='train':
                continue
            p = predict(frame)
            alert = np.isfinite(p)&(p>=threshold)
            predictions.extend(dict(corpus=corpus,split=split,candidate=int(i),model=model,
                                    feature_set=fs,label=y,score=float(v),alert=bool(a),threshold=threshold)
                               for i,y,v,a in zip(frame.candidate,frame.label,p,alert))
            detections.extend(episode_detection(corpus,split,model,fs,ls,ex,inc,dict(zip(frame.candidate,alert))))
        p = predict(real)
        alert = np.isfinite(p)&(p>=threshold)
        lookup = dict(zip(real.candidate,p))
        alerts = dict(zip(real.candidate,alert))
        detections.extend(episode_detection('research','real',model,fs,labels,exact,inclusive,alerts))
        for e,j in matches.items():
            i = representative[e]
            real_rows.append(dict(episode=e,model=model,feature_set=fs,positive_candidate=i,
                                  control_candidate=j,positive_score=lookup[i],control_score=lookup[j],
                                  positive_alert=bool(alerts[i]),control_alert=bool(alerts[j]),threshold=threshold))
        predictions.extend(dict(corpus='research',split='real',candidate=int(i),model=model,
                                feature_set=fs,label=np.nan,score=float(v),alert=bool(a),threshold=threshold)
                           for i,v,a in zip(real.candidate,p,alert))
    m = pd.DataFrame(metrics)
    m.to_csv(out/'synthetic_metrics.csv',index=False)
    val_ml = m[m.split.eq('validation') & m.feature_set.isin(SETS)].sort_values(
        ['average_precision','model','feature_set'],ascending=[False,True,True])
    picks = pd.concat([val_ml.groupby('feature_set',sort=False).head(1).assign(scope=lambda x:x.feature_set),
                       val_ml.head(1).assign(scope='overall')],ignore_index=True)
    picks.to_csv(out/'validation_selection.csv',index=False)
    pd.DataFrame(predictions).to_parquet(out/'predictions.parquet',index=False)
    d = pd.DataFrame(detections)
    d.to_csv(out/'episode_detection.csv',index=False)
    summary = d.groupby(['split','model','feature_set','label']).agg(
        episodes=('episode','size'),exact_covered=('exact_covered','sum'),
        inclusive_covered=('inclusive_covered','sum'),exact_detected=('exact_detected','sum'),
        inclusive_detected=('inclusive_detected','sum')).reset_index()
    summary['exact_alert_rate']=summary.exact_detected/summary.episodes
    summary['inclusive_alert_rate']=summary.inclusive_detected/summary.episodes
    summary.to_csv(out/'episode_summary.csv',index=False)
    rr = pd.DataFrame(real_rows)
    rr.to_csv(out/'real_matched_scores.csv',index=False)
    if len(rr):
        rs = rr.groupby(['model','feature_set']).agg(pairs=('episode','size'),
            positive_observed=('positive_score','count'),control_observed=('control_score','count'),
            positive_alerts=('positive_alert','sum'),unlabeled_alerts=('control_alert','sum')).reset_index()
        rs.to_csv(out/'real_matched_summary.csv',index=False)
        real_summary = summary[summary.split.eq('real') & summary.feature_set.isin(SETS)].merge(
            rs,on=['model','feature_set'],validate='one_to_one')
        measures = ['exact_alert_rate','inclusive_alert_rate','positive_alerts','unlabeled_alerts']
        rb = real_summary[real_summary.feature_set.eq('baseline')][['model']+measures]
        rd = real_summary[real_summary.feature_set.ne('baseline')].merge(rb,on='model',
            suffixes=('','_baseline'),validate='many_to_one')
        for metric in measures:
            rd['delta_'+metric] = rd[metric]-rd[metric+'_baseline']
        rd.to_csv(out/'real_graph_uplift.csv',index=False)
    measure = ['average_precision','roc_auc','precision','recall','f1','mcc']
    base = m[m.feature_set.eq('baseline')][['split','model']+measure]
    delta = m[m.feature_set.isin(['graph_only','combined'])].merge(base,on=['split','model'],suffixes=('','_baseline'),validate='many_to_one')
    for metric in measure:
        delta['delta_'+metric]=delta[metric]-delta[metric+'_baseline']
    delta.to_csv(out/'graph_uplift.csv',index=False)
    assert all(file_hash(root/p)==h for p,h in fingerprints.items())
    manifest = dict(window={'max_trades':MAX_TRADES,'max_slot_span':MAX_SLOT_SPAN,'min_trades':3},
                    input_sha256=fingerprints,feature_sets=SETS,models=list(factories),
                    synthetic_corpora={k:v[0] for k,v in domains.items()},
                    threshold='max validation F1; highest on ties; rules fixed 0.5',
                    actual_amounts_used=False,real_negatives_verified=False,
                    synthetic_label='exact scenario transaction set; other windows unlabeled',
                    real_label='publisher structurally complete; exact and inclusive matches',
                    controls='same program, length, slot span bin and success count; prefer same pool, closest span and slot; no known leg or reused control transaction',
                    rule_abstention='unknown directions or signers; no alert for episode recall; metrics only observed subset',
                    candidate_count=len(candidate_inventory),
                    selection='max validation AP among ML; fixed parameters reused from phishing benchmark',
                    model_parameters={name:factory().get_params() for name,factory in factories.items()})
    clean = json.loads(json.dumps(manifest,default=str),parse_constant=lambda value:value)
    (out/'validation.json').write_text(json.dumps(clean,indent=2,allow_nan=False),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--output',type=Path,default=Path('results/sandwich'))
    args=parser.parse_args()
    run(args.root,args.output)


if __name__=='__main__':
    main()
