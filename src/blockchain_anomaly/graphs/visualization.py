"""Small reproducible diagrams of constructed graph observations."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import pyarrow.parquet as pq

from .storage import GraphStore

NODE_COLORS = {
    "account": "#77b7df", "transaction": "#f4b65f", "instruction": "#9cc48c",
    "program": "#bc9ed1", "asset": "#e6ce76", "pool": "#e78b91",
}
RELATIONS = {
    "participates": "#65748a", "contains": "#a47621", "invokes": "#75549e",
    "instruction_operand": "#579578", "parent_cpi": "#2d6d73",
    "settled_transfer": "#126b99", "authority_change": "#a93d50",
    "previous_authority": "#ad7650", "new_authority": "#cf4452", "delegate": "#c06898",
    "swap_pool": "#d97938", "swap_actor": "#8f5e36",
    "swap_input_asset": "#356b60", "swap_output_asset": "#618d48",
    "transfer_asset": "#a49345", "mint": "#548248", "burn": "#994c53",
}


def select_edges(graph, relations):
    return graph.edge_subgraph([(u, v, k) for u, v, k, d in graph.edges(keys=True, data=True)
                                if d["relation"] in relations]).copy()


def layout(graph):
    ordered = nx.Graph()
    ordered.add_nodes_from(sorted(graph.nodes))
    ordered.add_edges_from(sorted((u, v) for u, v in graph.edges()))
    if set(nx.get_node_attributes(graph, "node_type").values()) <= {"account","transaction"}:
        accounts = [n for n, d in graph.nodes(data=True) if d["node_type"]=="account"]
        if accounts and len(accounts)<len(graph):
            return nx.bipartite_layout(ordered, sorted(accounts), align="vertical", scale=1.5)
    if len(ordered)==2:
        a,b=sorted(ordered)
        import numpy as np
        return {a:np.array([-1.,0.]),b:np.array([1.,0.])}
    return nx.kamada_kawai_layout(ordered,scale=1.5)


def draw(ax, graph, title, *, pos=None, labels=None, show_weights=False,
         highlight=None, show_roles=False):
    if pos is None:
        pos = layout(graph)
    ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
    ax.axis("off")
    if not graph:
        ax.text(0.5, 0.5, "No observed vertices", transform=ax.transAxes,
                ha="center", va="center")
        return
    if labels is None:
        counts = Counter()
        labels = {}
        tx_order = {d["tx_id"]:(d["slot"] is None,d["slot"] or 0,
                                  d["tx_index"] is None,d["tx_index"] or 0)
                    for _,_,d in graph.edges(data=True)}
        order = sorted(graph.nodes,key=lambda n: (
            graph.nodes[n]["node_type"],
            tx_order.get(graph.nodes[n]["source_id"],(False,0,False,0)),n))
        prefixes = {"account":"Ac","asset":"As","transaction":"T",
                    "instruction":"I","program":"Pr","pool":"Po"}
        for n in order:
            kind = graph.nodes[n]["node_type"]
            counts[kind] += 1
            labels[n] = prefixes[kind] + str(counts[kind])
    for kind, color in NODE_COLORS.items():
        subset = sorted(n for n, data in graph.nodes(data=True) if data["node_type"]==kind)
        if subset:
            nx.draw_networkx_nodes(graph, pos, nodelist=subset, node_color=color,
                                   node_size=570 if len(graph)<12 else 320, linewidths=0.8,
                                   edgecolors="#263746", ax=ax)
    if highlight in graph:
        nx.draw_networkx_nodes(graph,pos,nodelist=[highlight],
            node_color=NODE_COLORS[graph.nodes[highlight]["node_type"]],
            node_size=710 if len(graph)<12 else 480,linewidths=2.8,
            edgecolors="#bb251c",ax=ax)
    nx.draw_networkx_labels(graph, pos, labels={n:labels[n] for n in graph},
                            font_size=8 if len(graph)<12 else 7, ax=ax)
    grouped = {}
    for u,v,k,d in sorted(graph.edges(keys=True, data=True), key=lambda x:x[2]):
        grouped.setdefault((u,v),[]).append((k,d))
    for (u,v), items in grouped.items():
        for index,(key,data) in enumerate(items):
            radius = (index-(len(items)-1)/2)*0.23
            if (v,u) in grouped and u!=v:
                radius += 0.12
            relation = data["relation"]
            status = data.get("outcome")
            style = "dashed" if status not in (None,"settled") else "solid"
            nx.draw_networkx_edges(graph,pos,edgelist=[(u,v)],ax=ax,
                edge_color=RELATIONS.get(relation,"#84919a"),width=1.4,alpha=0.82,
                arrows=True,arrowsize=12,node_size=520 if len(graph)<12 else 290,
                connectionstyle=f"arc3,rad={radius}",style=style)
            roles={"authority_change":"target", "previous_authority":"previous",
                   "new_authority":"new", "delegate":"delegate"}
            label=None
            if show_weights and u!=v:
                weight=data.get("amount_atoms")
                label="?" if weight is None else f"{int(weight):,}"
            if show_roles and relation in roles:
                label=roles[relation]+" | "+str(data.get("outcome") or "unknown")
                if data.get("authority_type"):
                    label+="\n"+str(data["authority_type"])
            if label is not None and u!=v:
                nx.draw_networkx_edge_labels(
                    graph,pos,edge_labels={(u,v,key):label},
                    ax=ax,connectionstyle=f"arc3,rad={radius}",rotate=False,
                    font_size=8,font_color="#123e5c",node_size=520,
                    bbox=dict(boxstyle="round,pad=0.15",fc="white",ec="none",alpha=0.85))
    handles = [
        Line2D([0],[0],marker="o",color="none",markerfacecolor=NODE_COLORS[k],
               markeredgecolor="#263746",label=k,markersize=7)
        for k in sorted({d["node_type"] for _,d in graph.nodes(data=True)})
    ]
    handles += [Line2D([0],[0],color=RELATIONS.get(r,"#84919a"),label=r)
                for r in sorted({d["relation"] for _,_,d in graph.edges(data=True)})]
    if any(d.get("outcome") not in (None,"settled") for _,_,d in graph.edges(data=True)):
        handles.append(Line2D([0],[0],color="#777",linestyle="--",label="not settled"))
    if highlight in graph:
        handles.append(Line2D([0],[0],marker="o",color="none",markerfacecolor="white",
                              markeredgecolor="#bb251c",markeredgewidth=2,label="central vertex"))
    ax.legend(handles=handles,loc="upper center",bbox_to_anchor=(0.5,-0.01),
              ncol=min(4,len(handles)),fontsize=7,frameon=False)
    ax.margins(0.16)


def save(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=250, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def single(graph, title, path, *, weights=False, highlight=None, roles=False):
    fig,ax=plt.subplots(figsize=(9,6.5) if len(graph)>14 else (8,5.5),
                        layout="constrained")
    draw(ax,graph,title,show_weights=weights,highlight=highlight,show_roles=roles)
    save(fig,path)


def first_tx(store, relation, *, max_edges=45):
    return store.rows("""
        SELECT tx_id FROM edges GROUP BY tx_id
        HAVING count(*)<=? AND count(*) FILTER(WHERE relation=?)>0
        ORDER BY count(*),tx_id LIMIT 1
    """,[max_edges,relation])[0]["tx_id"]


def authority_example(store):
    """Small observed authority operation with more than one decoded role."""
    rows=store.rows("""
        SELECT tx_id FROM edges GROUP BY tx_id
        HAVING count(*)<=45
            AND count(*) FILTER(WHERE relation='authority_change')>0
            AND count(*) FILTER(WHERE relation IN
                ('previous_authority','new_authority','delegate'))>0
        ORDER BY count(*),tx_id LIMIT 1
    """)
    tx_id=rows[0]["tx_id"] if rows else first_tx(store,"authority_change")
    return select_edges(store.transaction(tx_id),
        {"authority_change","previous_authority","new_authority","delegate","contains"})


def run(graph_root, reports, synthetic_root, corpus_summary, scenario_summary):
    graph_root,reports,synthetic_root=map(Path,(graph_root,reports,synthetic_root))
    with Path(corpus_summary).open(encoding="utf-8",newline="") as file:
        corpus=next(r["corpus_id"] for r in csv.DictReader(file) if r["split"]=="training")
    full=graph_root/corpus/"full"
    with GraphStore(full) as store:
        # Small observed parallel monetary pair; choose by keys, not labels.
        pair=store.rows("""
            SELECT src,dst,asset FROM edges WHERE relation='settled_transfer'
            AND src<>dst AND asset IS NOT NULL GROUP BY 1,2,3 HAVING count(*)>=2
            ORDER BY src,dst,asset LIMIT 1
        """)[0]
        rows=store.rows("""
            SELECT edge_id FROM edges WHERE relation='settled_transfer'
            AND src=? AND dst=? AND asset=? ORDER BY slot,tx_index,outer_index,edge_id LIMIT 3
        """,[pair["src"],pair["dst"],pair["asset"]])
        money=store.read_graph("edge_id IN (SELECT unnest(?))",[[r["edge_id"] for r in rows]])
        single(money,"Observed parallel transfers | atomic units of one asset",
               reports/"transfer_multigraph",weights=True)
        tx_id=first_tx(store,"participates")
        tx=store.transaction(tx_id)
        bip=select_edges(tx,{"participates"})
        single(bip,"Account–transaction incidence | observed participation",
               reports/"bipartite_graph")
        hetero=store.transaction(first_tx(store,"settled_transfer"))
        single(hetero,"Observed typed transaction graph",reports/"heterogeneous_graph")
        # A causal two-hop local ball, restricted to the anchor slot.
        row=store.rows("""
            SELECT tx_id,node_id,slot FROM transactions ORDER BY slot,tx_index LIMIT 1 OFFSET 2
        """)[0]
        where,params=store.causal_predicate(row["tx_id"],start_slot=row["slot"])
        local=store.neighborhood([row["node_id"]],2,where=where,params=params)
        single(local,"Causal radius-two induced neighborhood",reports/"local_neighborhood",
               highlight=row["node_id"])
        auth=authority_example(store)
        single(auth,"Decoded authority roles | outcome retained",reports/"authority_graph",
               roles=True)
        # A controlled descriptive selection is external to graph construction.
        with Path(scenario_summary).open(encoding="utf-8",newline="") as file:
            scenarios=[r for r in csv.DictReader(file) if r["corpus_id"]==corpus]
        membership=pq.read_table(synthetic_root/corpus/"full/ground_truth/membership.parquet",
                                 columns=["scenario_id","tx_id"]).to_pylist()
        swap_relations={"swap_pool","swap_actor","swap_input_asset","swap_output_asset",
                        "contains"}
        for family,label,name in (("sandwich","anomaly","trade_episode"),
                                  ("sandwich","control","trade_control"),
                                  ("cross_pool","control","cross_pool_control")):
            chosen=next(r for r in scenarios if r["scenario_family"]==family
                        and r["experimental_label"]==label
                        and r["execution_outcome"]=="success")
            ids=[r["tx_id"] for r in membership if r["scenario_id"]==chosen["scenario_id"]]
            g=store.read_graph("tx_id IN (SELECT unnest(?))",[ids])
            g=select_edges(g,swap_relations)
            single(g,f"Descriptive known-label selection: {family} / {label}",
                   reports/name)
        # Compare observed fields on the same small transaction. The masked
        # graph is independently built; the full view is used only in the plot.
        with GraphStore(graph_root/corpus/"fields-50") as masked:
            choice=masked.rows("""
                SELECT tx_id FROM edges GROUP BY tx_id
                HAVING count(*) FILTER (WHERE relation='settled_transfer'
                    AND amount_atoms IS NULL)>0
                ORDER BY count(*),tx_id LIMIT 1
            """)[0]["tx_id"]
            before=select_edges(store.transaction(choice),{"settled_transfer"})
            after=select_edges(masked.transaction(choice),{"settled_transfer"})
            positions=layout(before)
            counts=Counter()
            names={}
            for n in sorted(before.nodes):
                kind=before.nodes[n]["node_type"]
                counts[kind]+=1
                names[n]="Ac"+str(counts[kind])
            fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
            draw(axes[0],before,"Full observed amounts",pos=positions,labels=names,
                 show_weights=True)
            draw(axes[1],after,"Fields-50 | unknown weight shown as ?",pos=positions,
                 labels=names,show_weights=True)
            save(fig,reports/"observation_mask_comparison")

    with GraphStore(graph_root/"research"/"full") as real:
        candidates=real.rows("SELECT tx_id FROM edges WHERE relation='settled_transfer' LIMIT 20")
        for tx_id in dict.fromkeys(r["tx_id"] for r in candidates):
            g=real.transaction(tx_id)
            if 1<=g.number_of_edges()<=40:
                single(g,"Real research corpus | observed transaction",
                       reports/"real_transaction_graph")
                break
        else:
            raise ValueError("No small real transaction in bounded candidate set")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs",default="data/graphs")
    parser.add_argument("--reports",default="results/graphs")
    parser.add_argument("--synthetic",default="data/synthetic/scenarios")
    parser.add_argument("--corpus-summary",
                        default="results/simulation/anomalies/corpus_summary.csv")
    parser.add_argument("--scenario-summary",
                        default="results/simulation/anomalies/scenario_summary.csv")
    args=parser.parse_args()
    run(args.graphs,args.reports,args.synthetic,args.corpus_summary,args.scenario_summary)


if __name__=="__main__":
    main()
