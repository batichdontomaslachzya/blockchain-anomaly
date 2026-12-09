"""Label-independent windows and conventional graph statistics."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

import networkx as nx
import numpy as np

MAX_TRADES = 16
MAX_SLOT_SPAN = 16
BASELINE = ('trades', 'slot_span', 'same_slot_fraction', 'success_fraction',
            'signer_count', 'signer_repeat_fraction', 'outer_signer_overlap',
            'rule_outer_signer')
GRAPH = ('graph_accounts', 'graph_edges', 'graph_density', 'graph_max_account_degree',
         'graph_mean_account_degree', 'graph_projection_density',
         'graph_projection_clustering', 'graph_projection_components',
         'graph_projection_max_degree', 'graph_projection_mean_overlap',
         'graph_nonsigner_density')
SETS = {'baseline': BASELINE, 'graph_only': GRAPH, 'combined': BASELINE + GRAPH}


@dataclass(frozen=True)
class Window:
    program: str
    pool: str
    tx_ids: tuple
    slots: tuple
    positions: tuple
    success: tuple


def windows(events, max_trades=MAX_TRADES, max_slot_span=MAX_SLOT_SPAN):
    """All contiguous observed windows within each program/pool stream.

    No label, actor, direction, or episode-boundary inputs. A gap is not proof
    of no unobserved trades. Same transaction in different pools is allowed.
    """
    cols = ['program_id', 'pool', 'tx_id', 'slot', 'tx_index', 'execution_status']
    frame = events[cols].dropna(subset=cols[:5]).drop_duplicates()
    if frame.duplicated(['program_id', 'pool', 'slot', 'tx_index']).any():
        raise ValueError('Ambiguous observed ordering')
    result = []
    for (program, pool), group in frame.sort_values(cols[:2]+cols[3:5]).groupby(cols[:2]):
        rows = list(group.itertuples(index=False, name=None))
        for start in range(len(rows)):
            for stop in range(start+3, min(len(rows), start+max_trades)+1):
                if rows[stop-1][3]-rows[start][3] > max_slot_span:
                    break
                part = rows[start:stop]
                result.append(Window(program, pool, tuple(r[2] for r in part),
                                     tuple(int(r[3]) for r in part),
                                     tuple(int(r[4]) for r in part),
                                     tuple(r[5]=='success' for r in part)))
    return result


def features(w, signers, accounts):
    n = len(w.tx_ids)
    ss = [signers.get(t, set()) for t in w.tx_ids]
    aa = [accounts.get(t, set()) for t in w.tx_ids]
    if any(not a for a in aa):
        raise ValueError('Missing observed participation graph')
    outer = ss[0] & ss[-1]
    strict = bool(outer and any(s and not (s & outer) for s in ss[1:-1]))
    sd = Counter(a for s in ss for a in s)
    ad = Counter(a for s in aa for a in s)
    projection = nx.Graph()
    projection.add_nodes_from(range(n))
    overlaps = []
    for i, j in combinations(range(n), 2):
        intersection = aa[i] & aa[j]
        if intersection:
            projection.add_edge(i, j)
        overlaps.append(len(intersection)/len(aa[i] | aa[j]))
    nonsigner = [a-s for a,s in zip(aa,ss)]
    nd = set().union(*nonsigner)
    edges = sum(ad.values())
    return dict(trades=n, slot_span=w.slots[-1]-w.slots[0],
                same_slot_fraction=np.mean(np.diff(w.slots)==0),
                success_fraction=np.mean(w.success), signer_count=len(sd),
                signer_repeat_fraction=sum(v>1 for v in sd.values())/len(sd) if sd else np.nan,
                outer_signer_overlap=float(bool(outer)) if ss[0] and ss[-1] else np.nan,
                rule_outer_signer=float(strict) if all(ss) else np.nan,
                graph_accounts=len(ad), graph_edges=edges,
                graph_density=edges/(n*len(ad)), graph_max_account_degree=max(ad.values()),
                graph_mean_account_degree=edges/len(ad),
                graph_projection_density=nx.density(projection),
                graph_projection_clustering=nx.average_clustering(projection),
                graph_projection_components=nx.number_connected_components(projection),
                graph_projection_max_degree=max(dict(projection.degree()).values()),
                graph_projection_mean_overlap=float(np.mean(overlaps)),
                graph_nonsigner_density=sum(map(len,nonsigner))/(n*len(nd)) if nd else np.nan)


def match_windows(candidates, episodes, exact=True):
    """Post-generation matching only; one candidate may cover multiple labels."""
    index = defaultdict(list)
    if exact:
        for i,w in enumerate(candidates):
            index[frozenset(w.tx_ids)].append(i)
        return {key:list(index.get(ids, [])) for key,ids in episodes.items()}
    for i,w in enumerate(candidates):
        for tx in w.tx_ids:
            index[tx].append(i)
    return {key: sorted(set.intersection(*(set(index[t]) for t in ids))) if ids else []
            for key,ids in episodes.items()}


def direction_rule(w, f, directions, signers):
    """Strict direction-aware structural rule; unknown observations abstain."""
    pairs = [directions.get((w.program,w.pool,t)) for t in w.tx_ids]
    if any(p is None for p in pairs) or np.isnan(f['rule_outer_signer']):
        return np.nan
    outer = signers.get(w.tx_ids[0],set()) & signers.get(w.tx_ids[-1],set())
    return float(bool(outer) and pairs[0] == pairs[-1][::-1] and any(
        p == pairs[0] and signers.get(tx,set()) and not (signers[tx] & outer)
        for tx,p in zip(w.tx_ids[1:-1],pairs[1:-1])))
