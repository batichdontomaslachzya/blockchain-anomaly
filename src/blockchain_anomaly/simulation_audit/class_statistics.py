"""Class-conditional descriptive comparisons of observed numeric quantities."""
import argparse
import json
from pathlib import Path

import pandas as pd

from ..feature_analysis.experiment import read_view
from ..models.data import file_hash
from .experiment import distribution, read


def run(root, out):
    info = json.loads((out/"validation.json").read_text(encoding="utf-8"))
    scenarios = pd.read_parquet(out/"scenario_profiles.parquet")
    profiles = pd.read_parquet(out/"transaction_profiles.parquet",columns=["corpus","tx_id","family","label","scenario_id","split"])
    frames, events = [], []
    for corpus, keys in profiles.groupby("corpus"):
        meta = keys.merge(scenarios[["corpus","scenario","variant"]],
                          left_on=["corpus","scenario_id"],right_on=["corpus","scenario"],validate="many_to_one")
        ids = meta.tx_id.tolist()
        base = root/"data/synthetic/scenarios"/corpus/"full/observed"
        frame,_ = read_view(root/"data/features"/corpus/"full")
        f = meta.set_index("tx_id").join(frame.loc[ids])
        frames.append(f)
        for table,field,strata in (
            ("transfers","amount_atoms",["asset_type","decimals","operation","outcome"]),
            ("authority_changes","allowance_atoms",["authority_type","decimals","operation","outcome"]),
            ("balance_changes","delta_atoms",["asset_type","pre_decimals","post_decimals"])):
            data=read(base/(table+".parquet"),ids)
            data=data[["tx_id",field]+strata].merge(meta[["tx_id","family","label","variant","split"]],on="tx_id",validate="many_to_one")
            # Atom counts only compared within the same unit/operation stratum.
            data["stratum"]=data[strata].astype(str).agg("|".join,axis=1)
            events.append(data[["family","label","variant","split","stratum",field]].rename(columns={field:"value"}).assign(attribute=table+"."+field))
    frame=pd.concat(frames)
    values=pd.concat(events,ignore_index=True)
    results=[]
    def add(data,column,family,scope,variant,split="pooled",stratum=""):
        a=data.loc[data.label.eq("anomaly"),column]
        b=data.loc[data.label.eq("control"),column]
        if len(a)==0 or len(b)==0:
            return
        row=distribution(a,b,column,family,"anomaly_vs_control")
        # Rename domains: both populations are synthetic.
        row={k.replace("synthetic_","anomaly_").replace("real_","control_"):v for k,v in row.items()}
        results.append(dict(scope=scope,variant=variant,split=split,stratum=stratum,**row))
    excluded={"corpus","family","label","scenario_id","split","scenario","variant"}
    for family, part in frame.groupby("family"):
        for split, group in [("pooled",part),*list(part.groupby("split"))]:
            for col in part.columns.difference(list(excluded)):
                add(group,col,family,"feature","pooled",split)
    for (family,variant), part in scenarios.groupby(["family","variant"]):
        for col in ("duration_ms","span_slots","previous_signer_transactions"):
            add(part,col,family,"temporal_context",variant)
    for (family,variant,attr,stratum),part in values.groupby(["family","variant","attribute","stratum"]):
        add(part.rename(columns={"value":attr}),attr,family,"observed_amount",variant,stratum=stratum)
    for name, old in info["input_sha256"].items():
        assert file_hash(root/name)==old,name
    pd.DataFrame(results).to_csv(out/"class_shift.csv",index=False)
    print("class shift rows",len(results),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--output",type=Path,default=Path("results/simulation_audit"))
    args=parser.parse_args()
    run(args.root,args.output)


if __name__=="__main__":
    main()
