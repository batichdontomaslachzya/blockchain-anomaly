"""Validate persisted typed tables and bounded DEX execution evidence."""

import pyarrow.parquet as pq

from .merge import attach
from .schema import REFERENCES, SCHEMA


def scalar(db, query):
    return db.execute(query).fetchone()[0]


def rows(db, query):
    cursor = db.execute(query)
    fields = [item[0] for item in cursor.description]
    return [dict(zip(fields, row, strict=True)) for row in cursor.fetchall()]


def validate(db, directory, scope, prefix, research_prefix=None):
    attach(db, directory, prefix)
    statistics = []
    errors = {}
    for path in sorted(directory.glob("*.parquet")):
        name = path.stem
        table = SCHEMA[name]
        ref = prefix + name
        key = ",".join(table.primary_key)
        required = " or ".join(f'"{f.name}" is null' for f in table.arrow if not f.nullable)
        n = scalar(db, f"select count(*) from {ref}")
        duplicates = scalar(db, f"""
            select coalesce(sum(n-1),0) from
            (select count(*) n from {ref} group by {key} having count(*)>1)
        """)
        nulls = scalar(db, f"select count(*) from {ref} where {required}")
        type_error = int(not pq.ParquetFile(path).schema_arrow.equals(table.arrow))
        foreign = 0
        for local, target, remote in REFERENCES.get(name, ()):
            target_prefix = (research_prefix if research_prefix and target == "transactions"
                             else prefix)
            predicate = " and ".join(f"a.{a}=b.{b}" for a,b in zip(local,remote,strict=True))
            present = " and ".join(f"a.{c} is not null" for c in local)
            missing = scalar(db, f"""
                select count(*) from {ref} a where {present} and not exists
                (select 1 from {target_prefix}{target} b
                 where a.network=b.network and {predicate})
            """)
            foreign += missing
            if missing:
                errors[f"{name}.{','.join(local)}->{target}"] = missing
        statistics.append(dict(scope=scope, table=name, rows=n, duplicate_keys=duplicates,
                               missing_required=nulls, foreign_key_violations=foreign,
                               schema_mismatch=type_error))
        if duplicates or nulls or type_error:
            errors[name] = dict(duplicates=duplicates, missing_required=nulls,
                                schema_mismatch=type_error)
    tables = {r["table"] for r in statistics}
    checks = {}
    if "transactions" in tables:
        t = prefix
        checks["transaction_status"] = f"""
            select count(*) from {t}transactions
            where execution_status not in ('success','failed','unknown')
               or fee_atoms<0 or tx_index<0
        """
        checks["ledger_position_duplicates"] = f"""
            select coalesce(sum(n-1),0) from (
                select count(*) n from {t}transactions a
                join {t}observation_coverage c using(network,tx_id)
                where a.slot is not null and a.tx_index is not null and c.status='consistent'
                group by a.network,a.slot,a.tx_index having count(*)>1)
        """
        outcomes = ("'settled','attempted','rolled_back','not_reached','unknown_cpi',"
                    "'unknown_failed','unknown'")
        checks["instruction_status_order"] = f"""
            select count(*) from {t}instructions i
            join {t}transactions x using(network,tx_id)
            where i.outcome not in ({outcomes})
              or (i.outcome='settled' and x.execution_status<>'success')
              or i.outer_index<0 or i.inner_index<0
              or i.instruction_id<>cast(i.outer_index as varchar)||':'||
                coalesce(cast(i.inner_index as varchar),'-')
        """
        checks["parent_order"] = f"""
            select count(*) from {t}instructions i join {t}instructions p
              on i.network=p.network and i.tx_id=p.tx_id
              and i.parent_instruction_id=p.instruction_id
            where p.outer_index<>i.outer_index or i.inner_index is null
              or (p.inner_index is not null and p.inner_index>=i.inner_index)
              or (i.outcome='settled' and p.outcome in ('attempted','rolled_back','not_reached'))
        """
        checks["account_operand_identity"] = f"""
            select count(*) from {t}instruction_accounts i
            join {t}transaction_accounts a on i.network=a.network and i.tx_id=a.tx_id
              and i.transaction_account_index=a.account_index
            where i.account_id is distinct from a.account_id
        """
        for name in ("transfers", "authority_changes", "swaps"):
            checks[name + "_outcomes"] = f"""
                select count(*) from {t}{name} e join {t}instructions i
                  using(network,tx_id,instruction_id)
                where e.outcome<>i.outcome or e.outcome not in ({outcomes})
            """
        checks["transfer_amounts"] = f"""
            select count(*) from {t}transfers
            where amount_atoms<0 or expected_fee_atoms<0 or decimals<0 or decimals>255
              or (outcome='settled' and amount_atoms is null)
        """
        checks["authority_amounts"] = f"""
            select count(*) from {t}authority_changes where allowance_atoms<0
        """
        checks["balance_amounts"] = f"""
            select count(*) from {t}balance_changes
            where pre_atoms<0 or post_atoms<0
              or delta_atoms is distinct from
                 case when pre_atoms is not null and post_atoms is not null
                      then post_atoms-pre_atoms else null end
        """
        checks["unverified_actual_swaps"] = f"""
            select count(*) from {t}swaps
            where actual_in_atoms is not null or actual_out_atoms is not null
               or specified_in_atoms<0 or specified_out_atoms<0 or minimum_out_atoms<0
               or maximum_in_atoms<0 or fee_atoms<0
        """
        if scope == "synthetic":
            # The simulator supplies execution evidence, unlike the observed RPC corpora.
            del checks["unverified_actual_swaps"]
            checks["synthetic_actual_swaps"] = f"""
                select count(*) from {t}swaps s
                where s.network not like 'synthetic-%'
                   or s.specified_in_atoms<0 or s.specified_out_atoms<0
                   or s.minimum_out_atoms<0 or s.maximum_in_atoms<0
                   or (s.outcome='settled' and (
                    s.amount_evidence<>'synthetic_execution'
                    or s.actual_in_atoms is null or s.actual_out_atoms is null
                    or s.actual_in_atoms<=0 or s.actual_out_atoms<=0
                    or s.actual_in_atoms is distinct from s.specified_in_atoms
                    or s.minimum_out_atoms is null or s.actual_out_atoms<s.minimum_out_atoms
                    or s.fee_atoms is null or s.fee_atoms<0 or s.fee_atoms>=s.actual_in_atoms
                    or (select count(*) from {t}transfers tr
                        where tr.network=s.network and tr.tx_id=s.tx_id
                          and tr.instruction_id=s.instruction_id
                          and tr.outcome='settled' and tr.asset_type='token')<>2
                    or not exists(select 1 from {t}transfers tr
                        where tr.network=s.network and tr.tx_id=s.tx_id
                          and tr.instruction_id=s.instruction_id and tr.outcome='settled'
                          and tr.mint=s.mint_in and tr.amount_atoms=s.actual_in_atoms
                          and tr.authority=s.actor)
                    or not exists(select 1 from {t}transfers tr
                        where tr.network=s.network and tr.tx_id=s.tx_id
                          and tr.instruction_id=s.instruction_id and tr.outcome='settled'
                          and tr.mint=s.mint_out and tr.amount_atoms=s.actual_out_atoms
                          and tr.authority=s.pool)))
                   or (s.outcome<>'settled' and (s.actual_in_atoms is not null
                       or s.actual_out_atoms is not null or s.fee_atoms is not null))
            """
        checks["coverage"] = f"""
            select count(*) from {t}observation_coverage
            where observations<1 or status not in ('consistent','conflict')
               or (status='consistent' and len(conflict_fields)>0)
               or (status='conflict' and len(conflict_fields)=0)
        """
        checks["missing_coverage"] = f"""
            select count(*) from {t}transactions x where not exists(
                select 1 from {t}observation_coverage c
                where x.network=c.network and x.tx_id=c.tx_id)
        """
    if "episodes" in tables:
        t = prefix
        checks["episode_counts"] = f"""
            with c as (
              select network,episode_id,count(*) n,count(observed_tx_id) observed,
                count_if(role='front') f,count_if(role='victims') v,count_if(role='back') b
              from {t}episode_transactions group by network,episode_id
            )
            select count(*) from {t}episodes e left join c using(network,episode_id)
            where c.n is distinct from e.legs_expected or c.observed<>e.legs_observed
               or c.f=0 or c.v=0 or c.b=0
               or e.coverage_status<>case when c.observed=c.n then 'complete'
                     when c.observed>0 then 'partial' else 'unobserved' end
        """
        checks["episode_order_status"] = f"""
            select count(*) from {t}episodes where quality_status<>
            '{"quarantined_order" if scope=="quarantine" else "valid_order"}'
        """
        if scope != "quarantine":
            checks["publisher_order"] = f"""
                with r as (
                  select network,episode_id,
                    max((source_slot,source_tx_index)) filter(where role='front') f,
                    min((source_slot,source_tx_index)) filter(where role='victims') v1,
                    max((source_slot,source_tx_index)) filter(where role='victims') v2,
                    min((source_slot,source_tx_index)) filter(where role='back') b,
                    count(*) n,count(distinct (source_slot,source_tx_index)) distinct_n
                  from {t}episode_transactions group by network,episode_id
                )
                select count(*) from r where not (f<v1 and v2<b and n=distinct_n)
            """
    if "labels" in tables:
        t = prefix
        checks["label_links"] = f"""
            select count(*) from {t}labels
            where observed_tx_id is not null and observed_tx_id<>subject_tx_id
        """
        checks["control_confidence"] = f"""
            select count(*) from {t}labels
            where label_kind in ('phishing_control','sandwich_control')
              and confidence<>'matched_on_chain_unverified'
        """
    values = {name: scalar(db, query) for name, query in checks.items()}
    errors.update({name: value for name,value in values.items() if value})
    print(f"Validated {scope}: {len(statistics)} tables, {len(values)} semantic checks", flush=True)
    return statistics, {"errors": errors, "checks": values}


def dex_coverage(db, prefix):
    """Bounded examination of the 72 previously fully observed publisher episodes."""
    t = prefix
    return rows(db, f"""
        with legs as (
          select l.episode_id,l.observed_tx_id tx_id,l.role,l.role_index
          from {t}episode_transactions l join old_episodes e using(network,episode_id)
          where e.coverage_status='complete'
        ), subjects as (select distinct tx_id from legs where tx_id is not null),
        candidate_swaps as (
          select s.* from {t}swaps s join subjects using(tx_id)
        ), child_flows as (
          select s.tx_id,s.swap_id,count(*) n,count(distinct tr.mint) distinct_mints
          from candidate_swaps s join {t}instructions i
            on s.network=i.network and s.tx_id=i.tx_id
            and s.instruction_id=i.parent_instruction_id
          join {t}transfers tr on i.network=tr.network and i.tx_id=tr.tx_id
            and i.instruction_id=tr.instruction_id
          where s.outcome='settled' and tr.outcome='settled' and tr.asset_type='token'
            and tr.operation in ('spl_transfer','spl_transfer_checked')
            and tr.source_account is not null and tr.destination_account is not null
            and tr.mint is not null and tr.amount_atoms is not null
          group by s.tx_id,s.swap_id
        ), per_tx as (
          select s.tx_id,count(*) swap_instructions,
            count_if(s.outcome='settled') settled_swaps,
            count_if(s.outcome='settled' and s.pool is not null) decoded_pool,
            count_if(s.outcome='settled' and s.mint_in is not null
                and s.mint_out is not null) decoded_mints,
            count_if(s.outcome='settled' and s.actor is not null) observed_actor,
            count_if(s.outcome='settled' and c.n=2 and c.distinct_mints=2)
                two_direct_token_transfers,
            count_if(s.outcome='settled' and s.actual_in_atoms is not null
                and s.actual_out_atoms is not null) verified_actual
          from candidate_swaps s left join child_flows c using(tx_id,swap_id)
          group by s.tx_id
        )
        select l.episode_id,count(*) legs,count(l.tx_id) observed_legs,
          count_if(coalesce(p.swap_instructions,0)>0) legs_with_decoded_swap,
          count_if(coalesce(p.settled_swaps,0)>0) legs_with_settled_swap,
          coalesce(sum(p.settled_swaps),0) settled_swap_instructions,
          coalesce(sum(p.decoded_pool),0) decoded_pool_instructions,
          coalesce(sum(p.decoded_mints),0) decoded_mint_pairs,
          coalesce(sum(p.observed_actor),0) observed_actor_instructions,
          coalesce(sum(p.two_direct_token_transfers),0) two_transfer_candidates,
          count_if(coalesce(p.verified_actual,0)>0) legs_with_verified_actual,
          'No verified vault/trader-to-swap attribution; parameters are not actual amounts'
            as limitation
        from legs l left join per_tx p using(tx_id) group by l.episode_id order by l.episode_id
    """)
