"""Analytical and observed local examples; no class-based feature selection."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.stats import ecdf

from ..graph_methods.examples import transfer_graph
from ..graphs.projections import project
from ..graphs.storage import GraphStore
from ..graphs.visualization import authority_example, draw, first_tx, save, single
from .local import financial, motifs, structural

BLUE="#377ca5"
GREEN="#459577"
ORANGE="#d59a50"


def simple_example():
    g=transfer_graph()
    for _,_,d in g.edges(data=True):
        d.update(relation="settled_transfer",asset="native",amount_atoms=d["amount"])
    return g


def connectivity_plot(reports):
    g=simple_example()
    simple=project(g)
    pos={"A":(-1,0),"B":(0,0),"C":(1,0),"D":(2,0),"E":(0,-1)}
    fig,ax=plt.subplots(figsize=(8,4.7),layout="constrained")
    components=list(nx.weakly_connected_components(simple))
    nx.draw_networkx(simple,pos,ax=ax,arrows=True,node_size=830,
        node_color=[BLUE if v in components[0] else ORANGE for v in simple],
        labels={v:v for v in simple},font_color="white")
    ax.set_title("Weak and strong components | analytical transfer projection",loc="left")
    ax.text(.02,-.04,"Weak: {A,B,C,D}, {E} | Strong: {A,B}, {C}, {D}, {E}",
            transform=ax.transAxes,fontsize=10,clip_on=False)
    ax.axis("off")
    save(fig,reports/"connectivity_components")


def analytical_plots(reports):
    connectivity_plot(reports)
    g=simple_example()
    matrix=nx.to_numpy_array(g,nodelist=list("ABCDE"),weight=None,dtype=int)
    fig,ax=plt.subplots(figsize=(6,5.5),layout="constrained")
    im=ax.imshow(matrix,cmap="Blues",vmin=0,vmax=2)
    ax.set(xticks=range(5),yticks=range(5),xticklabels=list("ABCDE"),
           yticklabels=list("ABCDE"),xlabel="Destination",ylabel="Source")
    ax.set_title("Count adjacency | parallel events retained",loc="left")
    for i in range(5):
        for j in range(5):
            ax.text(j,i,str(matrix[i,j]),ha="center",va="center",
                    color="white" if matrix[i,j]==2 else "#23394c",fontsize=13)
    fig.colorbar(im,ax=ax,label="Event multiplicity",ticks=[0,1,2])
    save(fig,reports/"adjacency_matrix")
    patterns=[("021D",[(0,1),(0,2)]),("021U",[(1,0),(2,0)]),
              ("021C",[(0,1),(1,2)]),("030T",[(0,1),(1,2),(0,2)]),
              ("030C",[(0,1),(1,2),(2,0)])]
    fig,axes=plt.subplots(1,5,figsize=(12,3.5),layout="constrained")
    positions={0:(0,1),1:(-1,-1),2:(1,-1)}
    for ax,(kind,edges) in zip(axes,patterns):
        triad=nx.MultiDiGraph(edges)
        nx.draw_networkx(triad,positions,ax=ax,node_color=BLUE,font_color="white",
                         node_size=580,arrowsize=18)
        ax.set_title(f"{kind} | count = {motifs(triad,True)['motif_'+kind]}")
        ax.axis("off")
    fig.suptitle("Induced directed triad classes | counts, not motif significance")
    save(fig,reports/"directed_triads")
    path=nx.MultiDiGraph([(0,1),(1,2)])
    u=project(path,directed=False)
    eigen=np.linalg.eigvalsh(nx.laplacian_matrix(u).toarray())
    normalized=np.linalg.eigvalsh(nx.normalized_laplacian_matrix(u).toarray())
    fig,ax=plt.subplots(figsize=(7,4.5),layout="constrained")
    x=np.arange(len(eigen))
    ax.bar(x-.18,eigen,.36,label="Laplacian",color=BLUE)
    ax.bar(x+.18,normalized,.36,label="Normalized Laplacian",color=ORANGE)
    ax.set(xticks=x,xticklabels=["lambda 1","lambda 2","lambda 3"],ylabel="Eigenvalue")
    ax.set_title("Undirected 3-node path | algebraic connectivity = 1",loc="left")
    ax.legend()
    save(fig,reports/"local_spectrum")


def native_ecdf(store,reports):
    # Single-asset ECDF: bounded, deterministic sample of known native observations.
    amounts=[int(r["amount_atoms"]) for r in store.rows("""
        SELECT amount_atoms FROM edges
        WHERE relation='settled_transfer' AND asset='native' AND amount_atoms IS NOT NULL
        ORDER BY md5(edge_id),edge_id LIMIT 1000
    """)]
    result=ecdf(amounts)
    fig,ax=plt.subplots(figsize=(7.8,4.5),layout="constrained")
    result.cdf.plot(ax=ax,color=BLUE)
    ax.set_xscale("symlog",linthresh=1)
    ax.set_xlim(left=0)
    ax.set(xlabel="Native amount (atoms; symlog scale)",ylabel="Empirical CDF",ylim=(0,1.03))
    ax.set_title(f"Known native transfers | training corpus, n={len(amounts)}",loc="left")
    ax.grid(alpha=.2)
    save(fig,reports/"financial_flow_ecdf")


def observed_plots(graph_root,reports,graph_reports,corpus):
    with GraphStore(graph_root/corpus/"full") as store:
        g=store.transaction(first_tx(store,"settled_transfer",max_edges=30))
        names={}
        counts={}
        for node,d in sorted(g.nodes(data=True)):
            kind=d["node_type"]
            counts[kind]=counts.get(kind,0)+1
            name={"account":"Ac","transaction":"T","instruction":"I","program":"Pr",
                  "asset":"As","pool":"Po"}[kind]+str(counts[kind])
            names[node]=f"{name}\n{g.in_degree(node)} / {g.out_degree(node)}"
        fig,ax=plt.subplots(figsize=(9,6.8),layout="constrained")
        draw(ax,g,"Observed local graph | in-degree / out-degree counts",labels=names)
        save(fig,reports/"local_degrees")
        native_ecdf(store,reports)
        with GraphStore(graph_root/corpus/"fields-50") as masked:
            tx=masked.rows("""
                SELECT tx_id FROM edges WHERE relation='settled_transfer'
                    AND amount_atoms IS NULL AND asset IS NOT NULL
                ORDER BY tx_id LIMIT 1
            """)[0]["tx_id"]
            full,partial=store.transaction(tx),masked.transaction(tx)
            full_layers,partial_layers=financial(full),financial(partial)
            asset=next(k for k in sorted(partial_layers)
                       if partial_layers[k]["unknown_count"]>0)
            a,b=full_layers[asset],partial_layers[asset]
            fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
            x=np.arange(3)
            for vals,offset,label,color in ((structural(full),-.19,"Full",BLUE),
                                            (structural(partial),.19,"Fields-50",ORANGE)):
                axes[0].bar(x+offset,[vals[k] for k in
                    ("struct_nodes","struct_edges","struct_pairs")],.38,label=label,color=color)
            axes[0].set(xticks=x,xticklabels=["Nodes","Events","Unique pairs"],ylabel="Count")
            axes[0].set_title("Observed topology")
            axes[0].legend()
            axes[1].bar([0,1],[a["known_count"],b["known_count"]],label="Known",color=GREEN)
            axes[1].bar([0,1],[a["unknown_count"],b["unknown_count"]],
                        bottom=[a["known_count"],b["known_count"]],label="Unknown",color=ORANGE)
            axes[1].set(xticks=[0,1],xticklabels=["Full","Fields-50"],ylabel="Transfer count")
            axes[1].set_title("One asset | complete volume becomes undefined")
            axes[1].legend()
            fig.suptitle("Same observed transaction | independent masked view")
            save(fig,reports/"feature_mask_comparison")
        # Update only the two previously requested diagrams; no other output touched.
        row=store.rows("""
            SELECT tx_id,node_id,slot FROM transactions ORDER BY slot,tx_index LIMIT 1 OFFSET 2
        """)[0]
        where,params=store.causal_predicate(row["tx_id"],start_slot=row["slot"])
        local=store.neighborhood([row["node_id"]],2,where=where,params=params)
        single(local,"Causal radius-two induced neighborhood",graph_reports/"local_neighborhood",
               highlight=row["node_id"])
        auth=authority_example(store)
        single(auth,"Decoded authority roles | execution status",graph_reports/"authority_graph",
               roles=True)


def run(graph_root,reports,graph_reports,corpus_summary):
    graph_root,reports,graph_reports=map(Path,(graph_root,reports,graph_reports))
    reports.mkdir(parents=True,exist_ok=True)
    with Path(corpus_summary).open(encoding="utf-8",newline="") as file:
        corpus=next(r["corpus_id"] for r in csv.DictReader(file) if r["split"]=="training")
    analytical_plots(reports)
    observed_plots(graph_root,reports,graph_reports,corpus)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs",default="data/graphs")
    parser.add_argument("--reports",default="results/features")
    parser.add_argument("--graph-reports",default="results/graphs")
    parser.add_argument("--corpus-summary",
                        default="results/simulation/anomalies/corpus_summary.csv")
    args=parser.parse_args()
    run(args.graphs,args.reports,args.graph_reports,args.corpus_summary)


if __name__=="__main__":
    main()
