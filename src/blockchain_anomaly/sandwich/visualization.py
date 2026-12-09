"""Visual comparisons and ordered observed participation graphs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve


def save(fig,path):
    fig.savefig(path.with_suffix('.png'),dpi=150,bbox_inches='tight')
    fig.savefig(path.with_suffix('.svg'),bbox_inches='tight')
    plt.close(fig)


def run(root,out):
    plots=out/'plots'
    plots.mkdir(exist_ok=True)
    m=pd.read_csv(out/'synthetic_metrics.csv')
    p=pd.read_parquet(out/'predictions.parquet')
    e=pd.read_csv(out/'episode_summary.csv')
    for split in ('test','held_out'):
        rows=m[m.split.eq(split)]
        fig,axes=plt.subplots(2,3,figsize=(15,9),layout='constrained')
        for ax,metric in zip(axes.flat,('average_precision','roc_auc','precision','recall','f1','mcc')):
            grid=rows.pivot(index='feature_set',columns='model',values=metric)
            im=ax.imshow(grid,cmap='viridis',vmin=-1 if metric=='mcc' else 0,vmax=1,aspect='auto')
            for i,j in np.ndindex(grid.shape):
                v=grid.iloc[i,j]
                if np.isfinite(v):
                    ax.text(j,i,f'{v:.3f}',ha='center',va='center',fontsize=8,color='white' if v<.5 else 'black')
            ax.set(xticks=range(len(grid.columns)),xticklabels=grid.columns,yticks=range(len(grid)),yticklabels=grid.index,title=metric)
            ax.tick_params(axis='x',rotation=40,labelsize=8)
            fig.colorbar(im,ax=ax,fraction=.04)
        fig.suptitle(f'Synthetic {split}: exact labeled candidates; rule metrics conditional on observation')
        save(fig,plots/f'synthetic_{split}_metrics')
        fig,axes=plt.subplots(2,2,figsize=(12,9),layout='constrained')
        for ax,(fs,group) in zip(axes.flat,p[p.split.eq(split)&p.label.notna()].groupby('feature_set')):
            for model,part in group.groupby('model'):
                part=part.dropna(subset=['score'])
                if part.label.nunique()!=2:
                    continue
                precision,recall,_=precision_recall_curve(part.label,part.score)
                ax.step(recall,precision,where='post',label=model)
            ax.set(xlabel='Recall',ylabel='Precision',xlim=(0,1.02),ylim=(0,1.02),title=fs)
            ax.legend(fontsize=8);ax.grid(alpha=.2)
        fig.suptitle(f'Synthetic {split}: precision-recall curves')
        save(fig,plots/f'synthetic_{split}_pr')
    real=e[e.split.eq('real') & e.label.eq(1)].copy()
    real['configuration']=real.model+' / '+real.feature_set
    real=real.sort_values('configuration')
    fig,ax=plt.subplots(figsize=(11,9),layout='constrained')
    y=np.arange(len(real))
    ax.barh(y-.18,real.exact_detected/real.episodes,height=.34,label='Exact detection')
    ax.barh(y+.18,real.inclusive_detected/real.episodes,height=.34,label='Containing window detection')
    ax.axvline(real.exact_covered.iloc[0]/real.episodes.iloc[0],linestyle='--',label='Exact candidate coverage')
    ax.axvline(real.inclusive_covered.iloc[0]/real.episodes.iloc[0],linestyle=':',label='Containing candidate coverage')
    ax.set(yticks=y,yticklabels=real.configuration,xlim=(0,1),xlabel='Fraction of 72 publisher episodes',title='Real positive-only retrospective evaluation')
    ax.legend(loc='lower right',fontsize=8)
    save(fig,plots/'real_episode_recall')
    # Example selection follows evaluation; no episode information enters generation.
    candidates=pd.read_parquet(out/'candidates.parquet')
    pred=p[(p.model=='rule_outer_signer')&p.label.eq(1)&p.split.eq('test')]
    examples=[]
    for r in pred.head(2).itertuples():
        examples.append((r.corpus,int(r.candidate),'Synthetic labeled positive'))
    matches=pd.read_csv(out/'real_matches.csv')
    for r in matches.head(2).itertuples():
        examples.append(('research',int(r.positive),'Real window containing publisher episode'))
    for number,(corpus,candidate,title) in enumerate(examples):
        row=candidates[(candidates.corpus==corpus)&(candidates.candidate==candidate)].iloc[0]
        ids=list(row.tx_ids)
        edge=pd.read_parquet(root/'data/graphs'/corpus/'full/edges.parquet',columns=['tx_id','src','signer'],
                             filters=[('relation','==','participates'),('tx_id','in',ids)])
        # Show a readable induced subset of observed account nodes, not inferred transfers.
        ranks=edge.groupby('src').agg(degree=('tx_id','nunique'),signer=('signer','max')).reset_index()
        ranks=ranks.sort_values(['signer','degree','src'],ascending=[False,False,True]).head(10)
        accounts=list(ranks.src)
        fig,ax=plt.subplots(figsize=(max(8,len(ids)*1.25),5),layout='constrained')
        xs=np.linspace(0,1,len(ids)); ax.scatter(xs,np.ones(len(ids)),s=900,marker='s',zorder=3)
        for i,(x,slot,pos) in enumerate(zip(xs,row.slots,row.positions)):
            ax.text(x,1,f'T{i+1}',ha='center',va='center',color='white',fontsize=9,zorder=4)
            ax.text(x,1.15,f'{slot}:{pos}',rotation=30,ha='center',fontsize=7)
            if i:
                ax.annotate('',xy=(x-.025,1),xytext=(xs[i-1]+.025,1),arrowprops={'arrowstyle':'->','color':'black'})
        axs=np.linspace(0,1,len(accounts))
        ax.scatter(axs,np.zeros(len(accounts)),s=380,marker='o',zorder=3)
        for j,(account,x) in enumerate(zip(accounts,axs)):
            ax.text(x,-.1,f'A{j+1}',ha='center',fontsize=8)
            for r in edge[edge.src.eq(account)].itertuples():
                ax.plot([xs[ids.index(r.tx_id)],x],[1,0],alpha=.5,linestyle='-' if r.signer else '--',color='gray')
        ax.set(xlim=(-.12,1.12),ylim=(-.24,1.4),title=title+' | observed order and selected participation edges')
        ax.text(.5,-.2,'Solid: signer; dashed: other account; arrows: observed order, not value flow',ha='center',fontsize=8)
        ax.axis('off')
        save(fig,plots/f'episode_{corpus}_{candidate}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--output',type=Path,default=Path('results/sandwich'))
    a=parser.parse_args();run(a.root,a.output)


if __name__=='__main__':
    main()
