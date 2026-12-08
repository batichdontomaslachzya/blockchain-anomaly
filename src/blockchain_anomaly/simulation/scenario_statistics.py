"""Descriptive comparisons only; no graph features, scoring or parameter fitting."""

import json
from hashlib import sha256

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from blockchain_anomaly.normalization.merge import attach

GROUPS = """
    select tx_id,experimental_label AS "label",scenario_family AS "family" from membership
    union all
    select tx_id,experimental_label AS "label",'all' AS "family" from membership
"""
QUANTILES = """
    count(*) AS n, min("value") AS minimum, quantile_cont("value",0.25) AS p25,
    median("value") AS median, quantile_cont("value",0.75) AS p75,
    quantile_cont("value",0.95) AS p95,max("value") AS maximum,avg("value") AS mean
"""
OPERATION = """
    case
        when operation in ('native_transfer','sol_transfer','sol_transfer_with_seed')
            then 'native_transfer'
        when operation in ('token_transfer','spl_transfer','spl_transfer_checked',
                           'transfer_checked_with_fee') then 'token_transfer'
        when operation in ('mint','mint_to','burn','burn_checked','mint_to_checked')
            then 'mint_burn'
        when operation in ('approve','approve_checked','revoke','set_owner','set_authority',
                           'assign','assign_with_seed') then 'authority'
        when operation in ('create_token','create_associated_token_account',
                           'initialize_account','initialize_account2','initialize_account3')
            then 'token_account_creation'
        when operation like 'swap%' or operation in ('buy','sell','buy_exact_quote_in')
            then 'swap'
        when operation is null then 'unknown'
        else 'other'
    end
"""


def rows(db,sql):
    cursor=db.execute(sql)
    names=[d[0] for d in cursor.description]
    return [dict(zip(names,row,strict=True)) for row in cursor.fetchall()]


def describe_corpus(full, report):
    """Report label-conditional distributions without exporting per-transaction predictors."""
    with duckdb.connect() as db:
        attach(db,full/"observed","s_")
        db.read_parquet(str(full/"ground_truth/membership.parquet")).create_view("membership")
        db.execute(f"create temp view sample_groups as {GROUPS}")
        treasury=sha256(f"{report['network']}:treasury:0".encode()).hexdigest()
        db.execute(f"""
            create temp view measurements as
            with activity as (
                select account_id,count(distinct tx_id) n from s_transaction_accounts
                join s_accounts using(network,account_id)
                where account_type='wallet' and account_id<>'{treasury}'
                group by account_id
            ), per_tx as (
                select tx_id,count(*) participants
                from s_transaction_accounts group by tx_id
            ), instructions as (
                select tx_id,count(*) instructions from s_instructions group by tx_id
            ), wallet_activity as (
                select tx_id,avg(n) activity from s_transaction_accounts
                join activity using(account_id) group by tx_id
            )
            select t.tx_id,p.participants,i.instructions,
                   cast(t.execution_status='success' as integer) successful,
                   coalesce(w.activity,0) account_activity
            from s_transactions t join per_tx p using(tx_id)
            join instructions i using(tx_id) left join wallet_activity w using(tx_id)
        """)
        output=[]
        for metric in ("participants","instructions","successful","account_activity"):
            output.extend(rows(db,f"""
                select g."label",g."family",'{metric}' AS metric,'' AS asset,
                       cast(null as varchar) AS category,{QUANTILES}
                from sample_groups g join (
                    select tx_id,{metric} AS "value" from measurements
                ) m using(tx_id)
                group by g."label",g."family" order by g."label",g."family"
            """))
        output.extend(rows(db,f"""
            select g."label",g."family",'settled_amount_atoms' AS metric,
                   coalesce(t.mint,'native') AS asset,cast(null as varchar) AS category,{QUANTILES}
            from sample_groups g join (
                select tx_id,mint,cast(amount_atoms as double) AS "value" from s_transfers
                where outcome='settled' and source_account is not null
                and destination_account is not null and amount_atoms is not null
            ) t using(tx_id)
            group by g."label",g."family",t.mint order by g."label",g."family",asset
        """))
        output.extend(rows(db,"""
            with counts as (
                select g."label",g."family",i.program_id AS category,count(*) AS n
                from sample_groups g join s_instructions i using(tx_id)
                group by g."label",g."family",i.program_id
            )
            select "label","family",'program_share' AS metric,'' AS asset,category,n,
                   n/sum(n) over(partition by "label","family") AS mean
            from counts order by "label","family",category
        """))
        output.extend(rows(db,f"""
            with counts as (
                select g."label",g."family",{OPERATION} AS category,count(*) AS n
                from sample_groups g join s_instructions using(tx_id)
                group by g."label",g."family",category
            )
            select "label","family",'operation_share' AS metric,'' AS asset,category,n,
                   n/sum(n) over(partition by "label","family") AS mean
            from counts order by "label","family",category
        """))
    # Scenarios can contain multiple transactions at a single timestamp.
    durations={}
    for s in report["scenarios"]:
        for family in (s["scenario_family"],"all"):
            durations.setdefault((s["experimental_label"],family),[]).append(s["duration_ms"])
    for (label,family),values in sorted(durations.items()):
        values.sort()
        n=len(values)
        output.append(dict(label=label,family=family,metric="duration_ms",asset="",
                           category=None,n=n,minimum=values[0],maximum=values[-1],
                           median=(values[(n-1)//2]+values[n//2])/2,
                           mean=sum(values)/n))
    return [dict(corpus_id=report["corpus_id"],split=report["split"],**row) for row in output]


def compare_one(db,prefix,source,split):
    result=[]
    for metric,query in (
        ("accounts_per_tx",f"""
            select count(a.account_index) AS "value" from {prefix}transactions t
            left join {prefix}transaction_accounts a using(network,tx_id) group by t.tx_id
        """),
        ("all_instructions_per_tx",f"""
            select count(i.instruction_id) AS "value" from {prefix}transactions t
            left join {prefix}instructions i using(network,tx_id) group by t.tx_id
        """),
        ("outer_instructions_per_tx",f"""
            select count(i.instruction_id) AS "value" from {prefix}transactions t
            left join {prefix}instructions i on t.network=i.network and t.tx_id=i.tx_id
              and i.inner_index is null group by t.tx_id
        """),
        ("success_rate",f"""
            select cast(execution_status='success' as integer) AS "value"
            from {prefix}transactions
        """),
        ("native_transfer_atoms",f"""
            select cast(amount_atoms as double) AS "value" from {prefix}transfers
            where outcome='settled' and asset_type='native' and decimals=9
              and operation in ('native_transfer','sol_transfer','sol_transfer_with_seed')
              and amount_atoms is not null and source_account is not null
              and destination_account is not null
        """),
    ):
        result.extend(dict(source=source,split=split,metric=metric,category=None,**r)
                      for r in rows(db,f"select {QUANTILES} from ({query})"))
    for scope,condition in (("all","true"),("outer","inner_index is null")):
        result.extend(dict(source=source,split=split,metric=f"{scope}_operation_share",**r)
                      for r in rows(db,f"""
            with counts as (
                select {OPERATION} AS category,count(*) AS n from {prefix}instructions
                where {condition} group by category
            )
            select category,n,n/sum(n) over() AS mean from counts order by category
        """))
    return result


def compare(real,roots,reports):
    output=[]
    with duckdb.connect() as db:
        attach(db,real,"real_")
        output.extend(compare_one(db,"real_","real_research","reference_only"))
        for index,(root,report) in enumerate(zip(roots,reports,strict=True)):
            prefix=f"sim_{index}_"
            attach(db,root/"full/observed",prefix)
            output.extend(compare_one(db,prefix,report["corpus_id"],report["split"]))
    return output


def render(path,summaries,distributions,scenarios,statistics,comparison,coverage):
    """Create six diagnostic figures; common colors and explicit denominators."""
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(path/name,dpi=130)
        plt.close(fig)

    labels=("background_normal","control","anomaly")
    colors=("#587B9B","#55A868","#C44E52")
    counts=[sum(r[key] for r in summaries) for key in
            ("background_transactions","control_transactions","anomaly_transactions")]
    fig,ax=plt.subplots(figsize=(7,4.5))
    ax.bar(labels,counts,color=colors)
    ax.set(title="Experimental transaction labels",ylabel="Transactions")
    ax.tick_params(axis="x",labelrotation=12)
    save(fig,"class_distribution.png")

    family=sorted({r["family"] for r in distributions})
    fig,ax=plt.subplots(figsize=(8,4.5))
    for j,label in enumerate(("control","anomaly")):
        n=[sum(r["scenarios"] for r in distributions
               if r["family"]==f and r["label"]==label) for f in family]
        ax.bar([i+(j-0.5)*0.35 for i in range(len(family))],n,0.35,
               label=label,color=colors[j+1])
    ax.set_xticks(range(len(family)),family)
    ax.set(title="Controlled fixtures by family",ylabel="Scenarios")
    ax.legend()
    save(fig,"scenario_families.png")

    fig,ax=plt.subplots(figsize=(8,4.5))
    for j,label in enumerate(("control","anomaly")):
        v=sorted(r["duration_ms"] for r in scenarios if r["experimental_label"]==label)
        ax.step(v,[(i+1)/len(v) for i in range(len(v))],where="post",label=label,
                color=colors[j+1])
    ax.set(title="Fixture duration including zero-duration windows",
           xlabel="Virtual milliseconds",ylabel="Empirical cumulative fraction")
    ax.legend()
    save(fig,"scenario_duration.png")

    measures=("participants","instructions","successful","account_activity")
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for metric,ax in zip(measures,axes.flat,strict=True):
        for j,label in enumerate(("control","anomaly")):
            vals=[r["mean"] for r in statistics if r["metric"]==metric
                  and r["label"]==label and r["family"]=="all"]
            ax.scatter([j]*len(vals),vals,color=colors[j+1],alpha=0.8)
        ax.set_xticks([0,1],["control","anomaly"])
        ax.set_title(metric+" (one point per corpus)")
    save(fig,"background_comparability.png")

    measures=("accounts_per_tx","outer_instructions_per_tx","all_instructions_per_tx",
              "success_rate","native_transfer_atoms")
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for metric,ax in zip(measures,axes.flat):
        values=[r for r in comparison if r["metric"]==metric]
        key="mean" if metric=="success_rate" else "median"
        if metric=="native_transfer_atoms":
            ax.set_yscale("symlog")
        ax.scatter(range(len(values)),[r[key] for r in values],
                   color=["#444444"]+[colors[0]]*(len(values)-1))
        ax.set_xticks(range(len(values)),["real"]+[str(i+1) for i in range(len(values)-1)])
        ax.set_title(metric+" ("+key+")")
    axes.flat[-1].set_visible(False)
    save(fig,"real_synthetic_comparison.png")

    fig,ax=plt.subplots(figsize=(8,4.5))
    for mode,color in zip(("events","fields"),colors[:2],strict=True):
        for rate in (10,25,50):
            vals=[r for r in coverage if r["mode"]==mode and r["rate"]==rate
                  and r["experimental_label"]=="all"]
            fractions=[r["observed_transactions"]/r["total_transactions"]
                       if mode=="events" else r["observed_field_fraction"] for r in vals]
            ax.scatter([rate]*len(fractions),fractions,label=mode if rate==10 else None,
                       color=color,alpha=0.7)
    ax.set(title="Observed transaction / eligible-field fraction",
           xlabel="Masked transaction clusters (%)",ylabel="Retained fraction",ylim=(0,1.05))
    ax.legend()
    save(fig,"observation_coverage.png")



def corrected_normal_plots(normal_root, path):
    """Regenerate only two diagnostic figures from preserved normal-pilot artifacts."""
    from .plots import render_population_status

    results=[]
    for seed in (11,23,37):
        root=normal_root/f"seed-{seed}"
        state=json.loads((root/"metadata/final_state.json").read_text(encoding="utf-8"))
        with duckdb.connect() as db:
            attach(db,root/"observed","n_")
            network=db.execute("select distinct network from n_transactions").fetchone()[0]
            treasury=sha256(f"{network}:treasury:0".encode()).hexdigest()
            activity=dict(db.execute(
                "select account_id,count(distinct tx_id) from n_transaction_accounts group by 1"
            ).fetchall())
            status=dict(db.execute(
                "select execution_status,count(*) from n_transactions group by 1").fetchall())
        participation=[activity.get(key,0) for key in state["accounts"] if key!=treasury]
        results.append(dict(seed=seed,status=status,account_participation=participation))
    render_population_status(results,path,activity_name="account_activity_corrected.png",
                             status_name="execution_status_corrected.png")
    return [dict(seed=r["seed"],total=len(r["account_participation"]),
                 zero=sum(v==0 for v in r["account_participation"])) for r in results]
