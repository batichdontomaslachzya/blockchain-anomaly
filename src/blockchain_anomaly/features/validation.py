"""Independent analytical references and predictor schema checks."""
import math

import networkx as nx
import pyarrow.parquet as pq

from ..graph_methods.examples import transfer_graph
from ..graphs.temporal import FORBIDDEN
from .catalog import CATALOG, GROUPS, columns
from .local import connectivity, financial, motifs, shares, spectral, structural


def numerical_examples():
    g=transfer_graph()
    for _,_,d in g.edges(data=True):
        d.update(relation="settled_transfer",asset="native",amount_atoms=d["amount"])
    s=structural(g)
    c=connectivity(g,expensive=True)
    f=financial(g)["native"]
    cycle=nx.MultiDiGraph([(0,1),(1,2),(2,0)])
    path=nx.MultiDiGraph([(0,1),(1,2)])
    cases=[
        ("degree","maximum_out",2,s["struct_max_out_degree"],"A->B twice"),
        ("density","directed_density",.2,s["struct_density"],"4/(5*4)"),
        ("reciprocity","reciprocity",.5,s["struct_reciprocity"],"2/4 reciprocated arcs"),
        ("components","weak_components",2,c["conn_weak_components"],"{A,B,C,D}, {E}"),
        ("components","strong_components",4,c["conn_strong_components"],"{A,B},{C},{D},{E}"),
        ("shortest","reachable_fraction",7/20,c["conn_reachable_fraction"],"7/20 ordered pairs"),
        ("strength","max_out",5,f["max_out_strength_atoms"],"A sends 2+3"),
        ("weighted","volume",10,f["volume_atoms"],"2+3+1+0+4"),
        ("weighted","zero_amount",0,f["min_atoms"],"B->C zero"),
        ("entropy","equal_shares",1,shares([1,1,0])[0],"p=(1/2,1/2,0)"),
        ("hhi","unequal_shares",.625,shares([3,1,0])[1],"9/16+1/16"),
        ("triads","directed_cycle",1,motifs(cycle,True)["motif_030C"],"A->B->C->A"),
        ("triads","directed_chain",1,motifs(path,True)["motif_021C"],"A->B->C"),
        ("adjacency","cycle_radius",1,spectral(cycle,True)["spectral_radius"],
         "cube roots of unity"),
        ("laplacian","path_lambda2",1,spectral(path,True)["spectral_algebraic_connectivity"],
         "undirected path eigenvalues 0,1,3"),
        ("laplacian","path_normalized_max",2,spectral(path,True)[
            "spectral_normalized_laplacian_max"],"normalized eigenvalues 0,1,2"),
    ]
    rows=[]
    for method,example,expected,actual,derivation in cases:
        if not math.isclose(expected,actual,rel_tol=1e-10,abs_tol=1e-10):
            raise ValueError(f"Analytical mismatch {example}: {expected} != {actual}")
        rows.append(dict(method_id=method,example=example,expected=expected,
                         computed=actual,derivation=derivation,passed=True))
    return rows


def validate_tables(path):
    keys=pq.read_table(path/"keys.parquet")
    assets=pq.read_table(path/"asset_keys.parquet")
    n=len(keys)
    assert keys["row_id"].to_pylist()==list(range(n))
    ids=keys["tx_id"].to_pylist()
    assert ids==sorted(set(ids))
    assert assets["row_id"].to_pylist()==list(range(len(assets)))
    asset_pairs=list(zip(assets["tx_id"].to_pylist(),assets["asset"].to_pylist()))
    assert len(set(asset_pairs))==len(asset_pairs)
    assert {x[0] for x in asset_pairs}<=set(ids)
    for group in GROUPS:
        table=pq.ParquetFile(path/(group+".parquet"))
        names=table.schema_arrow.names
        assert names==[r["name"] for r in columns(group)]
        assert table.metadata.num_rows==n
        assert not FORBIDDEN.intersection(names)
        assert not {"tx_id","row_id","asset","program_id","account_id"}.intersection(names)
    asset_table=pq.ParquetFile(path/"asset_financial.parquet")
    assert asset_table.schema_arrow.names==[r["name"] for r in columns("financial","asset")]
    assert asset_table.metadata.num_rows==len(assets)
    assert len(CATALOG)==len({r["name"] for r in CATALOG})
    return dict(aligned=True,no_identifiers=True,unique_keys=True,catalog_complete=True)


def known_redundancy():
    return [
        dict(features=["base_instruction_count","hetero_edges_contains"],
             reason="One contains edge per observed instruction."),
        dict(features=["base_account_count","hetero_max_in_participates"],
             reason="Equal if observed transaction account IDs are unique."),
        dict(features=["base_native_events","fin_native_event_count","asset_event_count"],
             reason="Same native transfer evidence; asset field matches only native layer."),
        dict(features=["base_native_known_atoms","fin_native_known_volume_atoms",
                       "asset_known_volume_atoms"],
             reason="Same known native amount sum; asset field matches only native layer."),
        dict(features=["base_native_total_atoms","fin_native_volume_atoms","asset_volume_atoms"],
             reason="Same complete native amount sum; asset field matches only native layer."),
        dict(features=["fin_native_volume_atoms","asset_volume_atoms"],
             reason="On a single native layer, aggregate incoming and outgoing volumes coincide."),
        dict(features=["struct_edges","hetero_edges_*"],
             reason="Total event count is the sum of typed relation counts."),
        dict(features=["struct_nodes","hetero_nodes_*"],
             reason="Total vertex count is the sum of typed vertex counts."),
        dict(features=["base_instruction_count","base_outer_count","base_inner_count"],
             reason="Observed instruction count is outer plus inner count."),
        dict(features=["base_instruction_count","base_op_*"],
             reason="Operation families partition observed instruction records."),
        dict(features=["struct_pairs","struct_nodes","struct_density"],
             reason="Density determined by distinct nonloop pairs and vertex count."),
        dict(features=["struct_max_neighbors","conn_max_radius1"],
             reason="On the same simple undirected projection, values are equal when computed."),
        dict(features=["fin_native_event_count","fin_native_known_count",
                       "fin_native_unknown_count"],
             reason="Observed event count partitions known and unknown amounts."),
    ]
