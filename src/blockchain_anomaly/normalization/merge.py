"""Reuse audited compatible tables and merge incremental observations in DuckDB."""

from .schema import OBSERVED, SCHEMA
from .writer import export_query


def attach(db, directory, prefix):
    for path in sorted(directory.glob("*.parquet")):
        if path.stem not in SCHEMA:
            raise ValueError(f"Unknown normalized table: {path.name}")
        db.read_parquet(str(path)).create_view(prefix + path.stem)


def view(db, name, query):
    db.execute(f"create or replace temp view {name} as {query}")


def columns(name, prefix=""):
    return ", ".join(prefix + '"' + field.name + '"' for field in SCHEMA[name].arrow)


def legacy_registry(db):
    networks = db.execute("select distinct network from old_transactions").fetchall()
    if networks != [("solana-mainnet",)]:
        raise ValueError(f"Unexpected legacy network namespace: {networks}")
    rows = db.execute("""
        select tx_id,slot,epoch_us(block_time),tx_index,execution_status,fee_atoms
        from old_transactions
    """).fetchall()
    # Reparse successful transactions with failed CPI calls: nested successful children
    # may have been rolled back by an ancestor, a known risk in the inherited decoder.
    repair = {r[0] for r in db.execute("""
        select distinct i.tx_id from old_instructions i
        join old_transactions t using(network,tx_id)
        where i.inner_index is not null and i.outcome='attempted'
          and t.execution_status='success'
    """).fetchall()}
    return {row[0]: row[1:] for row in rows}, repair


def merge_observed(db, prefix, old=False):
    for name in OBSERVED:
        if name == "assets":
            continue
        if not old:
            query = f"select {columns(name)} from {prefix}{name}"
        elif name in ("accounts", "programs"):
            query = (f"select {columns(name)} from old_{name} union all "
                     f"select {columns(name)} from {prefix}{name}")
        else:
            query = (f"select {columns(name)} from old_{name} o where not exists "
                     f"(select 1 from {prefix}transactions n where n.tx_id=o.tx_id) "
                     f"union all select {columns(name)} from {prefix}{name}")
        view(db, "combined_" + name, query)
    view(db, "final_transactions", """
        select t.* replace (
          case when r.conflict then t.slot else coalesce(t.slot,r.slot) end as slot,
          case when r.conflict then t.block_time
               else coalesce(t.block_time,r.block_time) end as block_time,
          case when r.conflict then t.tx_index else coalesce(t.tx_index,r.tx_index) end as tx_index,
          case when r.conflict then t.block_hash else coalesce(t.block_hash,r.block_hash) end
            as block_hash)
        from combined_transactions t join current_refs r using(tx_id)
    """)
    view(db, "final_accounts", """
        with grouped as (
          select network,account_id,
            list_sort(list_filter(list_distinct(flatten(list(evidence_types))),
                                  x -> x <> 'wallet')) evidence_types,
            min(first_seen_slot) first_seen_slot,max(last_seen_slot) last_seen_slot,
            min(first_seen_at) first_seen_at,max(last_seen_at) last_seen_at
          from combined_accounts group by network,account_id
        )
        select network,account_id,
          case len(evidence_types) when 0 then 'unknown'
             when 1 then evidence_types[1] else 'conflicting' end account_type,
          evidence_types,first_seen_slot,last_seen_slot,first_seen_at,last_seen_at from grouped
    """)
    view(db, "final_programs", """
        select network,program_id,min(program_name) program_name,
          bool_or(decoder_supported) decoder_supported,
          min(first_seen_slot) first_seen_slot,max(last_seen_slot) last_seen_slot,
          min(first_seen_at) first_seen_at,max(last_seen_at) last_seen_at
        from combined_programs group by network,program_id
    """)
    for name in OBSERVED:
        if name not in ("transactions", "accounts", "programs", "assets"):
            view(db, "final_" + name, "select * from combined_" + name)
    view(db, "final_assets", """
        with evidence as (
          select network,asset_type,mint,decimals from final_transfers
          union all select network,asset_type,mint,pre_decimals from final_balance_changes
          union all select network,asset_type,mint,post_decimals from final_balance_changes
          union all select network,'token',mint_in,null from final_swaps
          union all select network,'token',mint_out,null from final_swaps
        )
        select network,case when asset_type='native' then 'native' else mint end asset_id,
          asset_type,mint,
          case when asset_type='native' then 9
               when count(distinct decimals)=1 then min(decimals) else null end decimals
        from evidence where asset_type='native' or (asset_type='token' and mint is not null)
        group by network,asset_type,mint
    """)
    view(db, "final_observation_coverage", f"select * from {prefix}observation_coverage")
    if old:
        # Keep original source annotations, history, and non-transaction provenance.
        # Transaction occurrence provenance is rebuilt exactly from the local caches.
        view(db, "final_provenance", f"""
            select {columns("provenance")} from old_provenance
            where source_kind not in ('rpc_block_tx','rpc_direct_tx')
            union all select {columns("provenance")} from {prefix}provenance
        """)
        view(db, "final_labels", """
            select l.* replace(t.tx_id as observed_tx_id)
            from old_labels l left join final_transactions t
              on l.network=t.network and l.subject_tx_id=t.tx_id
        """)
        view(db, "final_history_coverage", """
            select h.* replace(a.tx_id as observed_anchor_tx_id,t.tx_id as observed_tx_id)
            from old_history_coverage h
            left join final_transactions a on h.network=a.network and h.anchor_tx_id=a.tx_id
            left join final_transactions t on h.network=t.network and h.subject_tx_id=t.tx_id
        """)
        merge_episodes(db, "old_", "final_")
        merge_episodes(db, "rejected_", "quarantine_")
        view(db, "quarantine_provenance", "select * from rejected_provenance")
    else:
        view(db, "final_provenance", f"select * from {prefix}provenance")


def merge_episodes(db, source, target):
    view(db, target + "episode_transactions", f"""
        select l.* replace(t.tx_id as observed_tx_id,
            t.slot=l.source_slot as slot_agrees,
            t.tx_index=l.source_tx_index as position_agrees)
        from {source}episode_transactions l left join final_transactions t
          on l.network=t.network and l.subject_tx_id=t.tx_id
    """)
    # Explicit field selection drops the legacy collection selection flag.
    fields = columns("episodes", "e.")
    view(db, target + "episodes", f"""
        with counts as (
          select network,episode_id,count(*) expected,count(observed_tx_id) observed
          from {target}episode_transactions group by network,episode_id
        )
        select e.* exclude (legs_observed,coverage_status),
          cast(c.observed as bigint) legs_observed,
          case when c.observed=c.expected then 'complete'
               when c.observed>0 then 'partial' else 'unobserved' end coverage_status
        from (select {fields} from {source}episodes e) e
        join counts c using(network,episode_id)
    """)


def export_group(db, path, tables, prefix="final_"):
    path.mkdir(parents=True, exist_ok=True)
    for name in tables:
        keys = ", ".join(SCHEMA[name].primary_key)
        export_query(db, f"select {columns(name)} from {prefix}{name} order by {keys}",
                     path, name)
        print(f"Written {path.name}/{name}", flush=True)
