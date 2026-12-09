"""Read normalized observations and persisted graph edges, then separate labels."""
import json

import pandas as pd

from .windows import windows


def observed(root, corpus, source):
    graph = root/'data/graphs'/corpus/'full'
    swaps = pd.read_parquet(source/'swaps.parquet', columns=['tx_id','program_id','pool','outcome','mint_in','mint_out'])
    swaps = swaps[swaps.outcome.isin(['settled','attempted','rolled_back'])]
    directions = {}
    for key, group in swaps.groupby(['program_id','pool','tx_id']):
        pairs = group[['mint_in','mint_out']].drop_duplicates()
        if len(pairs)==1 and pairs.notna().all().all():
            directions[key] = tuple(pairs.iloc[0])
    swaps = swaps.drop_duplicates(['tx_id','program_id','pool'])
    tx = pd.read_parquet(source/'transactions.parquet',columns=['tx_id','slot','tx_index','execution_status'])
    events = swaps.merge(tx,on='tx_id',validate='many_to_one')
    candidates = windows(events)
    ids = {t for w in candidates for t in w.tx_ids}
    edges = pd.read_parquet(graph/'edges.parquet',columns=['tx_id','src','signer'],
                            filters=[('relation','==','participates')])
    edges = edges[edges.tx_id.isin(ids)]
    accounts = edges.groupby('tx_id').src.agg(set).to_dict()
    signers = edges[edges.signer.eq(True)].groupby('tx_id').src.agg(set).to_dict()
    if not ids.issubset(accounts):
        raise ValueError('Candidate graph coverage mismatch')
    return candidates, signers, accounts, directions


def synthetic_labels(source):
    m = pd.read_parquet(source/'ground_truth/membership.parquet')
    m = m[m.scenario_family.eq('sandwich') & m.experimental_label.isin(['anomaly','control'])]
    episodes, labels = {}, {}
    for key, group in m.groupby('scenario_id'):
        if group.experimental_label.nunique()!=1 or group.tx_id.duplicated().any():
            raise ValueError('Ambiguous synthetic scenario')
        episodes[key] = frozenset(group.tx_id)
        labels[key] = int(group.experimental_label.iloc[0]=='anomaly')
    return episodes, labels


def real_labels(source):
    episodes = pd.read_parquet(source/'episodes.parquet',columns=['episode_id','coverage_status','legs_expected'])
    full = episodes[episodes.coverage_status.eq('complete')].set_index('episode_id')
    legs = pd.read_parquet(source/'episode_transactions.parquet',columns=['episode_id','observed_tx_id'])
    observed = legs.dropna(subset=['observed_tx_id'])
    groups = observed[observed.episode_id.isin(full.index)].groupby('episode_id').observed_tx_id.agg(frozenset).to_dict()
    assert len(groups)==len(full)==72 and all(len(v)==full.loc[k,'legs_expected'] for k,v in groups.items())
    return groups, set(observed.observed_tx_id)


def corpora(root):
    state = json.loads((root/'results/features/feature_validation.json').read_text(encoding='utf-8'))
    split_names = {'training':'train','validation':'validation','testing':'test','held_out':'held_out'}
    for item in state['corpora']:
        if item['mode']=='full' and item['split'] in split_names:
            corpus = item['corpus']
            yield corpus,split_names[item['split']],root/'data/synthetic/scenarios'/corpus/'full'
