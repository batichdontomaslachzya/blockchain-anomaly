"""Small, training-only scientific figures and two requested plot corrections."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..graphs.visualization import save
from .experiment import read_view
from .statistics import numeric


def run(root, out):
    catalog=pd.read_csv(root/"results/features/feature_catalog.csv").set_index("name")
    sets=json.loads((out/"feature_sets.json").read_text(encoding="utf-8"))["sets"]
    desc=pd.read_csv(out/"descriptive_statistics.csv")
    effects=pd.read_csv(out/"feature_informativeness.csv")
    dep=pd.read_csv(out/"feature_dependence.csv")
    robust=pd.read_csv(out/"feature_robustness.csv")
    dom=pd.read_csv(out/"domain_comparison.csv")
    names=sets["combined_without_redundancy"]
    groups=list(dict.fromkeys(catalog.loc[names,"group"]))
    names=sorted(names,key=lambda x:(groups.index(catalog.loc[x,"group"]),x))
    matrix=pd.DataFrame(np.nan,index=names,columns=names)
    for x in names:
        matrix.loc[x,x]=1
    for r in dep[(dep.domain=="real_train") & (dep.method=="spearman")].itertuples():
        if r.feature in names and r.other in names:
            matrix.loc[r.feature,r.other]=matrix.loc[r.other,r.feature]=r.correlation
    fig,ax=plt.subplots(figsize=(12,10),layout="constrained")
    im=ax.imshow(matrix.to_numpy(),vmin=-1,vmax=1,cmap="coolwarm")
    ax.set(title="Real training | pairwise Spearman correlations",
           xticks=range(len(names)),yticks=range(len(names)),
           xticklabels=names,yticklabels=names)
    ax.tick_params(axis="x",labelrotation=90,labelsize=5)
    ax.tick_params(axis="y",labelsize=5)
    fig.colorbar(im,ax=ax,label="Spearman rho")
    save(fig,out/"correlation_heatmap")

    groups=list(dict.fromkeys(desc.group))
    fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
    for offset,scope,color in ((-.17,"real_train","#377ca5"),
                               (.17,"synthetic_train","#459577")):
        vals=[desc.loc[(desc.domain==scope)&(desc.group==g),"coverage"].dropna()
              for g in groups]
        box=ax.boxplot(vals,positions=np.arange(len(groups))+offset,widths=.28,
                       patch_artist=True,manage_ticks=False)
        for patch in box["boxes"]:
            patch.set_facecolor(color)
        ax.plot([],[],color=color,label=scope,linewidth=5)
    ax.set(xticks=range(len(groups)),xticklabels=groups,ylabel="Available fraction",
           ylim=(-.03,1.03),title="Training feature coverage by group")
    ax.tick_params(axis="x",labelrotation=30)
    ax.legend()
    save(fig,out/"group_coverage")

    real=effects[(effects.dataset=="real_train")&effects.feature.isin(sets["combined"])]
    top=real.dropna(subset=["cliff_delta"]).assign(
        magnitude=lambda f:f.cliff_delta.abs()).nlargest(16,"magnitude").sort_values("cliff_delta")
    fig,ax=plt.subplots(figsize=(9,6),layout="constrained")
    ax.barh(top.feature,top.cliff_delta,color=np.where(top.cliff_delta>=0,"#377ca5","#d59a50"))
    ax.axvline(0,color="black",linewidth=.7)
    ax.set(xlim=(-1,1),xlabel="Cliff's delta (phishing vs unlabeled control)",
           title="Real training | descriptive effect sizes; no confirmed significance")
    save(fig,out/"effect_sizes")

    frame,_=read_view(root/"data/features/research/full")
    split=pd.read_parquet(out/"splits.parquet").set_index("tx_id")
    train=split[split.analysis_split=="train"]
    frame=frame.loc[train.index]
    examples=[n for n in ("base_account_count","struct_density","hetero_edge_entropy")
              if n in frame]
    fig,axes=plt.subplots(1,len(examples),figsize=(12,4),layout="constrained")
    for ax,name in zip(np.atleast_1d(axes),examples):
        for label,text,color in ((1,"Phishing","#377ca5"),(0,"Unlabeled control","#d59a50")):
            values=np.sort(numeric(frame.loc[train.label.eq(label),name]).dropna())
            if len(values):
                ax.step(values,np.arange(1,len(values)+1)/len(values),where="post",
                        label=f"{text} (n={len(values)})",color=color)
        ax.set(title=name,ylabel="Empirical CDF",xlabel="Observed value")
        ax.legend(fontsize=7)
    fig.suptitle("Representative features | real training only")
    save(fig,out/"representative_distributions")

    top=dom[dom.feature.isin(sets["combined"])].dropna(subset=["ks"]).nlargest(15,"ks")
    fig,ax=plt.subplots(figsize=(9,6),layout="constrained")
    ax.barh(top.feature[::-1],top.ks[::-1],color="#459577")
    ax.set(xlim=(0,1),xlabel="Two-sample KS distance",
           title="Real vs synthetic training | descriptive distribution shift")
    save(fig,out/"domain_comparison")

    r=robust[robust.table=="transaction"].copy()
    r["group"]=r.feature.map(catalog.group)
    mode_order=["events-10","events-25","events-50","fields-10","fields-25","fields-50"]
    tab=r.groupby(["group","mode"]).unchanged_fraction.median().unstack().reindex(
        index=groups,columns=mode_order)
    fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
    im=ax.imshow(tab.to_numpy(),vmin=0,vmax=1,cmap="viridis")
    ax.set(xticks=range(len(tab.columns)),yticks=range(len(tab.index)),
           xticklabels=tab.columns,yticklabels=tab.index,
           title="Synthetic training | median paired unchanged fraction")
    for i in range(len(tab.index)):
        for j in range(len(tab.columns)):
            v=tab.iloc[i,j]
            if pd.notna(v):
                ax.text(j,i,f"{v:.2f}",ha="center",va="center",
                        color="black" if v>.65 else "white")
    fig.colorbar(im,ax=ax,label="Unchanged fraction")
    save(fig,out/"robustness_heatmap")

    # Two explicitly requested existing-plot corrections only.
    from ..features.visualization import connectivity_plot, native_ecdf
    from ..graphs.storage import GraphStore
    prior=root/"results/features"
    connectivity_plot(prior)
    corpus=pd.read_csv(root/"results/simulation/anomalies/corpus_summary.csv").query(
        "split == 'training'").iloc[0].corpus_id
    with GraphStore(root/"data/graphs"/corpus/"full") as store:
        native_ecdf(store,prior)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--output",type=Path,default=Path("results/feature_analysis"))
    args=parser.parse_args()
    run(args.root,args.output)


if __name__=="__main__":
    main()
