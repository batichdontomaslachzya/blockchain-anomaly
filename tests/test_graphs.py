import networkx as nx
import pytest

from blockchain_anomaly.graphs.projections import project, matrices
from blockchain_anomaly.graphs.temporal import cutoff, validate_slice


def example():
    g = nx.MultiDiGraph()
    g.add_nodes_from(["a", "b", "isolated"])
    for key, weight in [("x", 0), ("y", 7), ("z", None)]:
        g.add_edge("a", "b", key=key, relation="settled_transfer",
                   asset="native", amount_atoms=weight)
    g.add_edge("b", "b", key="loop", relation="settled_transfer",
               asset="native", amount_atoms=2)
    return g


def test_projection_and_sparse_contract():
    g = example()
    p = project(g, asset="native", keep_loops=True)
    assert p["a"]["b"]["multiplicity"] == 3
    assert p["a"]["b"]["amount_atoms"] is None
    assert p["a"]["b"]["known_atoms"] == 7
    assert "isolated" in p
    a, b, w, ids, keys = matrices(g, asset="native")
    assert a[ids.index("a"), ids.index("b")] == 3
    assert w[ids.index("a"), ids.index("b")] == 7
    assert b[:, keys.index("loop")].nnz == 0
    assert b.shape == (3, 4)
    assert project(g, directed=False).number_of_edges() == 1


def test_causal_cutoff_unknown_position_and_future():
    assert cutoff(5, 2, 5, 2)
    assert not cutoff(5, 2, 5, 2, completed=False)
    assert not cutoff(5, None, 5, 2)
    assert cutoff(4, None, 5, 2)
    assert not cutoff(6, 0, 5, 2)
    with pytest.raises(ValueError):
        validate_slice([{"slot": 6, "tx_index": 0}], 5, 2)
    with pytest.raises(ValueError):
        validate_slice([{"slot": 4, "tx_index": 0, "scenario_id": "bad"}], 5, 2)



def write_observations(path, future=False, masked=False, network="testnet"):
    """Tiny normalized event fixture; no simulator or live chain required."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from blockchain_anomaly.normalization.schema import SCHEMA
    from blockchain_anomaly.graphs.construction import INPUTS

    path.mkdir()
    rows = {name: [] for name in INPUTS}
    for tx, slot, index, state in [("t1", 1, 0, "success"), ("t2", 1, 1, "failed")]:
        rows["transactions"].append(dict(network=network, tx_id=tx, slot=slot,
                                         tx_index=index, execution_status=state,
                                         alt_status="unknown", instruction_status="observed"))
        rows["transaction_accounts"].extend(
            dict(network=network, tx_id=tx, account_index=i, account_id=x,
                 signer=None if masked else i == 0, writable=True, key_source="static")
            for i, x in enumerate(("a", "b", "p"))
        )
        for i in ("i0", "i1"):
            rows["instructions"].append(dict(network=network, tx_id=tx, instruction_id=i,
                outer_index=0 if i=="i0" else 1, program_id="p", parse_status="decoded",
                operation=None if masked else "sol_transfer",
                outcome="settled" if state=="success" else "rolled_back"))
            for ordinal, account in enumerate(("a", "b")):
                rows["instruction_accounts"].append(dict(network=network, tx_id=tx,
                    instruction_id=i, ordinal=ordinal, account_id=account))
            rows["transfers"].append(dict(network=network, tx_id=tx, instruction_id=i,
                event_index=0, operation="sol_transfer", source_account="a",
                destination_account="b", asset_type="native",
                amount_atoms=None if masked and i=="i1" else 0 if i=="i0" else 7,
                outcome="settled" if state=="success" else "rolled_back"))
    rows["instructions"].append(dict(network=network,tx_id="t1",instruction_id="cpi",
        outer_index=0,inner_index=0,parent_instruction_id="i0",program_id="p",
        parse_status="decoded",outcome="settled"))
    rows["authority_changes"].append(dict(network=network,tx_id="t1",instruction_id="cpi",
        event_index=0,operation="approve",target_account="a",old_authority="p",
        new_authority="b",authority_type="delegate",outcome="settled",
        allowance_atoms=None if masked else 0))
    rows["swaps"].append(dict(network=network,tx_id="t1",swap_id="swap",
        instruction_id="i0",operation="swap",pool="p",actor="a",mint_in="p",
        mint_out="m",actual_in_atoms=None if masked else 99,
        actual_out_atoms=None if masked else 88,outcome="settled",
        amount_evidence="instruction_parameters"))
    if future:
        rows["transactions"].append(dict(network=network, tx_id="future", slot=2,
            tx_index=0, execution_status="success", alt_status="unknown",
            instruction_status="observed"))
        rows["transaction_accounts"].append(dict(network=network, tx_id="future",
            account_index=0, account_id="future-only", key_source="static"))
    # Identical raw string p occurs as both account and program.
    for name in INPUTS:
        pq.write_table(pa.Table.from_pylist(rows[name], schema=SCHEMA[name].arrow),
                       path/(name+".parquet"))


def test_persisted_semantics_and_unknowns(tmp_path):
    from blockchain_anomaly.graphs.construction import construct
    from blockchain_anomaly.graphs.storage import GraphStore
    from blockchain_anomaly.graphs.validation import validate
    source = tmp_path/"source"
    write_observations(source, masked=True)
    path = construct(source, tmp_path/"graph")
    with GraphStore(path) as store:
        assert all(validate(store, source).values())
        g = store.transaction("t1")
        keys = [k for k, d in g.nodes(data=True) if d["source_id"]=="p"]
        assert len(keys)==4
        assert {g.nodes[k]["node_type"] for k in keys}=={
            "account","program","pool","asset"}
        relations={d["relation"] for _,_,d in g.edges(data=True)}
        assert {"parent_cpi","authority_change","previous_authority","delegate",
                "swap_pool","swap_actor","swap_input_asset","swap_output_asset"}<=relations
        assert all(d["actual_in_atoms"] is None for _,_,d in g.edges(data=True))
        money = [(u,v,d) for u,v,d in g.edges(data=True)
                 if d["relation"]=="settled_transfer"]
        assert len(money)==2
        assert {d["amount_atoms"] for _,_,d in money}=={0,None}
        assert len({(u,v) for u,v,_ in money})==1
        assert not any(d["relation"]=="settled_transfer"
                       for _,_,d in store.transaction("t2").edges(data=True))
        assert store.projection(asset="native").to_pylist()[0]["amount_atoms"] is None
        m=store.sparse(asset="native")
        assert m["adjacency"].sum()==2 and m["unknown_counts"].sum()==1
        assert m["known_weights"].sum()==0
        assert m["incidence"].shape[1]==2
        indexed=store.sparse(asset="native",indexed=True)
        assert indexed["adjacency"].sum()==2
        assert set(store.event_keys(indexed["event_rows"].to_pylist())["edge_id"].to_pylist()
                   )==set(m["edge_ids"].to_pylist())
        assert len(store.projection_nodes(relation="settled_transfer"))==3
        from blockchain_anomaly.graphs.projections import bipartite
        assert nx.is_bipartite(bipartite(g))
        # Arrow storage contains neither aggregate lifetimes nor external labels.
        assert not any("scenario_id" in d for _,_,d in g.edges(data=True))


def test_future_append_invariance_and_local_induced(tmp_path):
    from blockchain_anomaly.graphs.construction import construct
    from blockchain_anomaly.graphs.storage import GraphStore
    source1, source2 = tmp_path/"before",tmp_path/"after"
    write_observations(source1)
    write_observations(source2, future=True)
    a=construct(source1,tmp_path/"ga")
    b=construct(source2,tmp_path/"gb")
    with GraphStore(a) as old, GraphStore(b) as new:
        g1,g2=old.causal("t1"),new.causal("t1")
        assert nx.utils.graphs_equal(g1,g2)
        assert not new.causal("t1",completed=False).nodes
        tx = next(n for n,d in g2.nodes(data=True) if d["node_type"]=="transaction")
        where,params=new.causal_predicate("t1")
        for radius in (1,2):
            sub=new.neighborhood([tx],radius,where=where,params=params)
            expected=nx.ego_graph(g2.to_undirected(),tx,radius=radius)
            assert set(sub)==set(expected)
            assert nx.utils.graphs_equal(sub,g2.subgraph(expected).copy())
        assert not new.causal("t1",utc_start="2020-01-01").nodes


def test_known_graph_methods_example():
    from blockchain_anomaly.graph_methods.examples import transfer_graph
    g=transfer_graph()
    for _,_,d in g.edges(data=True):
        d.update(relation="settled_transfer",asset="native",amount_atoms=d["amount"])
    a,b,w,ids,keys=matrices(g,asset="native")
    assert a[ids.index("A"),ids.index("B")]==2
    assert w[ids.index("A"),ids.index("B")]==5
    assert a[ids.index("B"),ids.index("C")]==1
    assert w[ids.index("B"),ids.index("C")]==0
    assert a[ids.index("E")].nnz==0
    assert (b.sum(axis=0)==0).all()


def test_mask_pair_and_negative_schema(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from blockchain_anomaly.graphs.construction import construct
    from blockchain_anomaly.graphs.storage import GraphStore
    from blockchain_anomaly.graphs.validation import validate, validate_mask_pair
    src1,src2=tmp_path/"source",tmp_path/"masked"
    write_observations(src1)
    write_observations(src2,masked=True)
    full=construct(src1,tmp_path/"full")
    mask=construct(src2,tmp_path/"mask")
    assert all(validate_mask_pair(full,mask,"fields-50").values())
    path=mask/"edges.parquet"
    table=pq.read_table(path)
    pq.write_table(table.append_column("scenario_id",pa.array(["bad"]*len(table))),path)
    with GraphStore(mask) as g:
        with pytest.raises(ValueError,match="no_predictive_labels"):
            validate(g,src2)


def test_unknown_anchor_and_semantic_layers(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from blockchain_anomaly.graphs.construction import construct
    from blockchain_anomaly.graphs.storage import GraphStore
    source=tmp_path/"source"
    write_observations(source)
    tx=source/"transactions.parquet"
    table=pq.read_table(tx)
    i=table.schema.get_field_index("tx_index")
    pq.write_table(table.set_column(i,table.schema.field(i),
                                    pa.array([None,1],type=pa.int64())),tx)
    path=construct(source,tmp_path/"graph")
    with GraphStore(path) as g:
        completed=g.causal("t1")
        assert {d["tx_id"] for _,_,d in completed.edges(data=True)}=={"t1"}
        validate_slice([d for _,_,d in completed.edges(data=True)],1,None,
                       anchor_tx_id="t1")
        assert not g.causal("t1",completed=False).nodes
        assert {r["relation"] for r in g.layer_edges("program").read_all().to_pylist()}=={
            "contains","invokes","parent_cpi","instruction_operand"}
        assert all(r["outcome"]=="settled"
                   for r in g.layer_edges("monetary").read_all().to_pylist())
        isolated=next(n for n,d in completed.nodes(data=True)
                      if d["node_type"]=="account" and d["source_id"]=="p")
        sub=g.neighborhood([isolated],1,relation="settled_transfer")
        assert list(sub)==[isolated] and sub.number_of_edges()==0
