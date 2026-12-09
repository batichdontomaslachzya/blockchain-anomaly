import networkx as nx
import pytest
from blockchain_anomaly.graph_methods.examples import transfer_graph
from blockchain_anomaly.features.local import structural, connectivity, financial, motifs, spectral
from blockchain_anomaly.features.temporal import History


def test_analytical_graph():
    g = transfer_graph()
    for u,v,k,d in g.edges(keys=True,data=True):
        d.update(relation='settled_transfer', asset='native', amount_atoms=d['amount'])
    s = structural(g)
    assert s['struct_edges']==5 and s['struct_pairs']==4
    assert s['struct_max_out_degree']==2 and s['struct_density']==pytest.approx(.2)
    assert s['struct_reciprocity']==pytest.approx(.5)
    c = connectivity(g, expensive=True)
    assert c['conn_weak_components']==2 and c['conn_strong_components']==4
    assert 0 < c['conn_reachable_fraction'] < 1
    f = financial(g)['native']
    assert f['volume_atoms']==10 and f['max_out_strength_atoms']==5
    assert f['min_atoms']==0 and f['event_count']==5
    g.add_edge('A','B',relation='settled_transfer',asset='native',amount_atoms=None)
    f = financial(g)['native']
    assert f['volume_atoms'] is None and f['known_volume_atoms']==10
    assert f['amount_hhi'] is None and f['amount_entropy'] is None


def test_triads_spectrum_and_bounds():
    g=nx.MultiDiGraph([(0,1),(1,2),(2,0)])
    assert motifs(g, expensive=True)['motif_030C']==1
    assert spectral(g, expensive=True)['spectral_radius']==pytest.approx(1)
    assert spectral(g, expensive=True)['spectral_algebraic_connectivity']==pytest.approx(3)
    g.add_node(3)
    assert spectral(g, expensive=True)['spectral_algebraic_connectivity']==0
    assert spectral(g, expensive=False)['spectral_radius'] is None


def test_causal_history_and_unknown_order():
    h=History((4,))
    h.add(1,0,'old',None,['a'],[('a','b')])
    h.add(2,0,'first',None,['a'],[('b','a')])
    before=h.features(2,1,['a'])
    assert before['time_w4_transactions']==2 and before['time_w4_in_degree']==1
    assert before['time_w4_out_degree']==1
    assert h.features(2,None,['a'])['time_w4_transactions']==1
    h.add(3,0,'future',None,['a'],[('a','c')])
    assert h.features(2,1,['a'])==before
    assert h.features(None,0,['a'])['time_w4_transactions'] is None

def test_batch_equivalence_and_no_leakage(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from test_graphs import write_observations
    from blockchain_anomaly.features.catalog import GROUPS
    from blockchain_anomaly.features.extraction import extract, batch_local, batch_structural
    from blockchain_anomaly.features.extraction import batch_heterogeneous, local_rows, choose
    from blockchain_anomaly.features.extraction import source_views
    from blockchain_anomaly.features.local import heterogeneous
    from blockchain_anomaly.graphs.construction import construct
    from blockchain_anomaly.graphs.storage import GraphStore
    source=tmp_path/"source"
    write_observations(source,masked=True)
    graph=construct(source,tmp_path/"graph")
    with GraphStore(graph) as store:
        source_views(store.db,source)
        choose(store.db,["t1","t2"])
        for row in local_rows(store.db):
            g=store.transaction(row["tx_id"])
            state=batch_local(row)
            assert batch_structural(state)==pytest.approx(structural(g))
            assert batch_heterogeneous(state)==pytest.approx(heterogeneous(g))
    extract(source,graph,tmp_path/"batch",expensive_limit=2)
    pq.write_table(pa.table({"tx_id":["t1"],"label":[0]}),source/"labels.parquet")
    extract(source,graph,tmp_path/"one",ids=["t1"],expensive_limit=1)
    pq.write_table(pa.table({"tx_id":["t1"],"label":[1]}),source/"labels.parquet")
    extract(source,graph,tmp_path/"changed",ids=["t1"],expensive_limit=1)
    future=tmp_path/"future_source"
    write_observations(future,masked=True,future=True)
    account_path=future/"transaction_accounts.parquet"
    accounts=pq.read_table(account_path)
    rows=accounts.to_pylist()
    for row in rows:
        if row["tx_id"]=="future":
            row["account_id"]="a"
    pq.write_table(pa.Table.from_pylist(rows,schema=accounts.schema),account_path)
    future_graph=construct(future,tmp_path/"future_graph")
    extract(future,future_graph,tmp_path/"future",ids=["t1"],expensive_limit=1)
    for group in GROUPS:
        tables=[pq.read_table(tmp_path/name/(group+".parquet"))
                for name in ("batch","one","changed","future")]
        assert tables[0].slice(0,1).equals(tables[1])
        assert tables[1].equals(tables[2]) and tables[1].equals(tables[3])
        assert "tx_id" not in tables[0].column_names
        assert "label" not in tables[0].column_names
    for name in ("keys","asset_keys","asset_financial"):
        assert pq.read_table(tmp_path/"one"/(name+".parquet")).equals(
            pq.read_table(tmp_path/"changed"/(name+".parquet")))


def test_entropy_and_hhi():
    from blockchain_anomaly.features.local import shares
    assert shares([1,1,0])==pytest.approx((1,.5))
    assert shares([3,1,0])[1]==pytest.approx(.625)
    assert shares([0,0])==(None,None)

def test_large_atomic_median():
    from decimal import Decimal
    from blockchain_anomaly.features.catalog import columns
    from blockchain_anomaly.features.extraction import to_table
    g=nx.MultiDiGraph()
    large=9009999999997000
    for value in (large,large+1):
        g.add_edge("a","b",relation="settled_transfer",asset="native",amount_atoms=value)
    values=financial(g)["native"]
    assert values["median_atoms"]==Decimal("9009999999997000.5")
    table=to_table([{"asset_"+k:v for k,v in values.items()}],columns("financial","asset"))
    assert table["asset_median_atoms"][0].as_py()==Decimal("9009999999997000.5")

def test_mask_feature_contract(tmp_path):
    from test_graphs import write_observations
    from blockchain_anomaly.features.audit import mask_checks
    from blockchain_anomaly.features.extraction import extract
    from blockchain_anomaly.graphs.construction import construct
    for name,masked in (("full",False),("masked",True)):
        source=tmp_path/(name+"_source")
        write_observations(source,masked=masked)
        graph=construct(source,tmp_path/(name+"_graph"))
        extract(source,graph,tmp_path/name,expensive_limit=2)
    result=mask_checks(tmp_path/"full",tmp_path/"masked","fields-50")
    assert result["masked_money_not_imputed"]
    assert result["structural_unchanged_on_retained_objects"]
