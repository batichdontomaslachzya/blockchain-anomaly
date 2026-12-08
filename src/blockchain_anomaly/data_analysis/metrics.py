"""Coverage metrics with explicit units and evidence boundaries."""

import csv


def query(db, sql):
    cur = db.execute(sql)
    names = [col[0] for col in cur.description]
    return [dict(zip(names, row, strict=True)) for row in cur.fetchall()]


def scalar(db, sql):
    return db.execute(sql).fetchone()[0]


def save_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path.name}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def prepare(db):
    db.execute("""
        create table rpc_tx as
        select scope, signature, count(*) as observations,
               count(distinct slot) as slots, max(slot) as slot,
               count(distinct position) as positions, max(position) as position,
               count(distinct block_time) as times, max(block_time) as block_time,
               count(distinct success) as success_values,
               bool_or(has_accounts) as accounts, bool_or(has_instructions) as instructions,
               bool_or(has_meta) as metadata, bool_or(has_balances) as balances,
               bool_or(has_inner) as inner_instructions,
               bool_or(has_token_balances) as token_balances, bool_or(has_logs) as logs,
               bool_or(has_accounts and has_instructions and has_meta and has_balances)
                   as structural_body,
               bool_or(success) as success
        from rpc group by scope, signature
    """)
    db.execute("""
        create view normalized_episodes as
        select * from main_episodes union all select * from quarantine_episodes;
        create view normalized_legs as
        select * from main_episode_transactions
        union all select * from quarantine_episode_transactions;
        create table episode_observation as
        select l.episode_id, count(*) as legs,
               count(r.signature) as observed,
               count_if(r.slots=1 and r.slot=l.slot and r.positions=1
                        and r.position=l.position) as ordered,
               count_if(r.structural_body and r.slots=1 and r.times=1
                        and r.success_values<=1) as structural,
               count_if(r.success and r.success_values=1) as successful,
               count_if(r.slots>1 or r.positions>1 or r.times>1
                        or r.success_values>1) as rpc_conflicts
        from raw_legs l left join rpc_tx r
          on l.signature=r.signature and r.scope='research'
        group by l.episode_id
    """)
    db.execute("""
        create table tx_availability as
        with a as (
          select tx_id, count(*) as accounts,
                 count_if(account_id is not null) as identified_accounts
          from main_transaction_accounts group by tx_id
        ), i as (
          select tx_id, count(*) as instructions,
                 count_if(program_id is not null) as identified_programs,
                 count_if(parse_status in ('decoded','decoded_with_suffix')) as decoded,
                 count_if(parent_instruction_id is not null) as child_calls
          from main_instructions group by tx_id
        ), b as (
          select tx_id, count(*) as balances,
                 count_if(pre_atoms is not null and post_atoms is not null) as balance_pairs
          from main_balance_changes group by tx_id
        ), t as (
          select tx_id, count(*) as transfers,
                 count_if(outcome='settled' and source_account is not null
                     and destination_account is not null and amount_atoms is not null)
                     as settled_transfer_edges
          from main_transfers group by tx_id
        ), h as (
          select tx_id, count(*) as authority_changes,
                 count_if(outcome='settled' and target_account is not null
                     and (old_authority is not null or new_authority is not null))
                     as settled_authority_edges
          from main_authority_changes group by tx_id
        ), s as (
          select tx_id, count(*) as swaps,
                 count_if(pool is not null and actor is not null and outcome='settled')
                     as settled_pool_edges,
                 count_if(actual_in_atoms is not null and actual_out_atoms is not null
                     and outcome='settled') as actual_swaps
          from main_swaps group by tx_id
        )
        select x.tx_id, x.slot, x.block_time, x.tx_index, x.execution_status, x.alt_status,
               x.fee_atoms, x.compute_units,
               coalesce(a.accounts,0) as accounts,
               coalesce(a.identified_accounts,0) as identified_accounts,
               coalesce(i.instructions,0) as instructions,
               coalesce(i.identified_programs,0) as identified_programs,
               coalesce(i.decoded,0) as decoded,
               coalesce(i.child_calls,0) as child_calls,
               coalesce(b.balance_pairs,0) as balance_pairs,
               coalesce(t.transfers,0) as transfers,
               coalesce(t.settled_transfer_edges,0) as settled_transfer_edges,
               coalesce(h.authority_changes,0) as authority_changes,
               coalesce(h.settled_authority_edges,0) as settled_authority_edges,
               coalesce(s.swaps,0) as swaps,
               coalesce(s.settled_pool_edges,0) as settled_pool_edges,
               coalesce(s.actual_swaps,0) as actual_swaps
        from main_transactions x
        left join a using(tx_id) left join i using(tx_id) left join b using(tx_id)
        left join t using(tx_id) left join h using(tx_id) left join s using(tx_id)
    """)
    db.execute("""
        create table episode_normalized_graph as
        select l.episode_id,
               count_if(t.identified_accounts>0 and t.identified_programs>0
                   and t.block_time is not null and l.slot_agrees and l.position_agrees)
                   as structural,
               count_if(t.actual_swaps>0 and l.slot_agrees and l.position_agrees)
                   as actual_swaps
        from normalized_legs l left join tx_availability t on l.observed_tx_id=t.tx_id
        group by l.episode_id;
        create table cohorts as
        select distinct 'phishing' as cohort, signature as tx_id from phish
        union all select distinct family, signature from controls
        union all select distinct 'sandwich_leg', subject_tx_id from normalized_legs
    """)
    db.execute("""
        create table phish_status as
        select p.signature, count(*) as labels, count(distinct p.label) as label_types,
               any_value(p.signature_bytes) as signature_bytes
        from phish p group by p.signature
    """)


def dataset_summary(db):
    return query(db, """
        select 'SolPhishHunter' as dataset, 'publisher CSV' as source, 'transaction' as unit,
               count(*) as records, count(distinct signature) as unique_units,
               min(event_time)::varchar as earliest, max(event_time)::varchar as latest
        from phish
        union all
        select 'Lioba',part,'episode record',count(*),count(distinct role_key),
               min(event_date)::varchar,max(event_date)::varchar
        from raw_episodes group by part
        union all
        select 'Lioba','all local parts','episode record',count(*),
               count(distinct role_key),min(event_date)::varchar,max(event_date)::varchar
        from raw_episodes
        union all
        select family,'RPC matched JSONL','transaction',count(*),count(distinct signature),
               min(to_timestamp(block_time))::varchar,max(to_timestamp(block_time))::varchar
        from controls group by family
        union all
        select 'Meteora','normalized CSV sample','transaction',count(*),count(distinct tx_id),
               min(block_time)::varchar,max(block_time)::varchar from meteora_transactions
        union all
        select 'SolArchive','normalized archive','transaction',count(*),count(distinct tx_id),
               min(block_time)::varchar,max(block_time)::varchar from solarchive_transactions
        union all
        select 'normalized main','RPC normalized','transaction',count(*),count(distinct tx_id),
               min(block_time)::varchar,max(block_time)::varchar from main_transactions
        order by dataset,source
    """)


def label_distribution(db):
    return query(db, """
        select 'phishing' as dataset,'publisher_type' as dimension,label as value,count(*) as n
        from phish group by label
        union all select 'phishing','month',strftime(event_time,'%Y-%m'),count(*)
        from phish group by 3
        union all select 'sandwich','category',category,count(*) from raw_episodes group by 3
        union all select 'sandwich','program',program,count(*) from raw_episodes group by 3
        union all select 'sandwich','month',strftime(event_date,'%Y-%m'),count(*)
        from raw_episodes group by 3
        union all select family,'program',program,count(*) from controls group by 1,3
        union all select family,'opcode',opcode,count(*) from controls group by 1,3
        union all select family,'collection_match',match_type,count(*) from controls group by 1,3
        union all select family,'month',strftime(to_timestamp(block_time),'%Y-%m'),count(*)
        from controls group by 1,3
        union all select 'meteora','month',strftime(block_time,'%Y-%m'),count(*)
        from meteora_transactions group by 3
        union all select 'solarchive','month',strftime(block_time,'%Y-%m'),count(*)
        from solarchive_transactions group by 3
        union all select c.cohort,'observed_instruction_program',i.program_id,
                         count(distinct c.tx_id)
        from cohorts c join main_instructions i using(tx_id)
        where c.cohort<>'sandwich_leg' group by 1,3
        union all select c.cohort,'observed_month',strftime(t.block_time,'%Y-%m'),count(*)
        from cohorts c join main_transactions t using(tx_id) group by 1,3
        union all select c.cohort,'observed_operation',i.operation,count(distinct c.tx_id)
        from cohorts c join main_instructions i using(tx_id)
        where c.cohort<>'sandwich_leg' group by 1,3
        union all select 'meteora','observed_instruction_program',program_id,count(distinct tx_id)
        from meteora_instructions group by 3
        union all select 'meteora','observed_operation',operation,count(distinct tx_id)
        from meteora_instructions group by 3
        order by dataset,dimension,value
    """)


def coverage_row(dataset, table, field, total, present):
    return {"dataset": dataset, "table": table, "field": field, "rows": total,
            "present": present, "missing": total - present,
            "present_pct": round(100 * present / total, 6) if total else None}


def field_coverage(db):
    rows = []
    views = [r[0] for r in db.execute(
        "select table_name from information_schema.tables "
        "where table_name like 'main_%' or table_name like 'meteora_%' "
        "or table_name like 'solarchive_%' or table_name like 'quarantine_%' "
        "order by table_name"
    ).fetchall()]
    for table in ["phish", "controls", "raw_episodes", *views]:
        fields = db.execute(f"describe {table}").fetchall()
        counts = []
        for field, kind, *_ in fields:
            expr = f'"{field}" is not null'
            if kind == "VARCHAR":
                expr += f' and trim("{field}") <> \'\''
            counts.append(f"count_if({expr})")
        total, *present = db.execute(
            f"select count(*),{','.join(counts)} from {table}"
        ).fetchone()
        dataset = table.split("_", 1)[0] if table in views else table
        for (field, *_), count in zip(fields, present, strict=True):
            rows.append(coverage_row(dataset, table, field, total, count or 0))
    indicators = {
        "rpc_normalized": "t.tx_id is not null",
        "block_time": "t.block_time is not null",
        "transaction_index": "t.tx_index is not null",
        "fee": "t.fee_atoms is not null",
        "compute_units": "t.compute_units is not null",
        "account_participation": "t.identified_accounts>0",
        "all_accounts_identified": "t.accounts>0 and t.accounts=t.identified_accounts",
        "program_call": "t.identified_programs>0",
        "all_programs_identified": "t.instructions>0 and t.instructions=t.identified_programs",
        "decoded_instruction": "t.decoded>0",
        "inner_call_parent": "t.child_calls>0",
        "paired_balances": "t.balance_pairs>0",
        "settled_transfer_edge": "t.settled_transfer_edges>0",
        "settled_authority_edge": "t.settled_authority_edges>0",
        "settled_pool_edge": "t.settled_pool_edges>0",
        "actual_swap_amounts": "t.actual_swaps>0",
    }
    expr = ",".join(f"count_if({condition})" for condition in indicators.values())
    for conditional in (False, True):
        table = "observed_transactions" if conditional else "all_labeled_or_control_subjects"
        where = "where t.tx_id is not null" if conditional else ""
        data = db.execute(f"""
            select c.cohort,count(*),{expr}
            from cohorts c left join tx_availability t using(tx_id)
            {where} group by c.cohort order by c.cohort
        """).fetchall()
        for cohort, total, *counts in data:
            for field, count in zip(indicators, counts, strict=True):
                rows.append(coverage_row(cohort, table, field, total, count or 0))
    raw_indicators = {
        "rpc_body": "r.signature is not null", "account_keys": "r.accounts",
        "instruction_list": "r.instructions", "metadata": "r.metadata",
        "native_balance_arrays": "r.balances",
        "inner_instructions_recorded": "r.inner_instructions",
        "token_balance_arrays": "r.token_balances", "logs_recorded": "r.logs",
        "consistent_time": "r.times=1", "consistent_position": "r.positions=1",
        "structural_body": "r.structural_body and r.slots=1 and r.times=1 and r.success_values<=1",
    }
    for dataset, table, condition, key in (
        ("phishing", "phish", "true", "signature_bytes"),
        ("phishing_control", "controls", "family='phishing_control'", "signature_bytes"),
        ("sandwich_control", "controls", "family='sandwich_control'", "signature_bytes"),
        ("sandwich_leg", "raw_legs", "true", "signature"),
    ):
        expr = ",".join(f"count_if({condition})" for condition in raw_indicators.values())
        for conditional in (False, True):
            where = "where r.signature is not null" if conditional else ""
            total, *counts = db.execute(f"""
                select count(*),{expr}
                from (select distinct {key} as sig from {table}
                      where {condition} and {key} is not null) x
                left join rpc_tx r on x.sig=r.signature and r.scope='research' {where}
            """).fetchone()
            scope = "raw_rpc_observed_subjects" if conditional else "raw_rpc_all_subjects"
            for field, count in zip(raw_indicators, counts, strict=True):
                rows.append(coverage_row(dataset, scope, field, total, count or 0))
    return rows


def rpc_coverage(db):
    rows = []
    for scope in ("research", "independent"):
        for dataset, table, condition, key in (
            ("phishing", "phish", "true", "signature_bytes"),
            ("phishing_control", "controls", "family='phishing_control'", "signature_bytes"),
            ("sandwich_control", "controls", "family='sandwich_control'", "signature_bytes"),
            ("sandwich_leg", "raw_legs", "true", "signature"),
        ):
            n, observed, structural, success, conflicts = db.execute(f"""
                select count(*),count(r.signature),count_if(r.structural_body and r.slots=1
                    and r.times=1 and r.success_values<=1),
                    count_if(r.success and r.success_values=1),
                    count_if(r.slots>1 or r.positions>1 or r.times>1 or r.success_values>1)
                from (select distinct {key} as sig from {table} where {condition}
                      and {key} is not null) x
                left join rpc_tx r on x.sig=r.signature and r.scope=?
            """, [scope]).fetchone()
            rows.append({"dataset": dataset, "scope": scope, "unit": "unique signature",
                         "total": n, "observed": observed, "structural_body": structural or 0,
                         "successful": success or 0, "conflicting_rpc": conflicts or 0})
    return rows


def episode_completeness(db):
    criteria = [
        ("publisher_records", "true"),
        ("unique_role_identity", "true"),
        ("all_roles_present", "e.roles_complete"),
        ("distinct_leg_signatures", "e.unique_legs"),
        ("strict_publisher_order", "e.valid_order"),
        ("finite_reported_amounts", "e.amounts_finite"),
        ("nonnegative_reported_leg_amounts", "e.amounts_nonnegative"),
        ("at_least_one_rpc_leg", "o.observed>0"),
        ("all_rpc_legs", "o.observed=e.legs"),
        ("all_rpc_slots_positions_agree", "o.ordered=e.legs"),
        ("all_structural_rpc_bodies", "o.structural=e.legs"),
        ("structural_graph_ready",
         "e.roles_complete and e.unique_legs and e.valid_order and "
         "o.observed=e.legs and o.ordered=e.legs and o.structural=e.legs and o.rpc_conflicts=0"),
        ("structural_graph_ready_all_successful",
         "e.roles_complete and e.unique_legs and e.valid_order and "
         "o.observed=e.legs and o.ordered=e.legs and o.structural=e.legs "
         "and o.rpc_conflicts=0 and o.successful=e.legs"),
    ]
    criteria.extend([
        ("all_legs_normalized_graph_ready",
         "e.valid_order and e.unique_legs and e.roles_complete and g.structural=e.legs"),
        ("all_legs_normalized_actual_swap_amounts",
         "e.valid_order and e.unique_legs and e.roles_complete and g.actual_swaps=e.legs"),
    ])
    n = scalar(db, "select count(*) from raw_episodes")
    rows = []
    for metric, condition in criteria:
        count_expr = (
            "count(distinct e.role_key)" if metric == "unique_role_identity" else "count(*)"
        )
        count = scalar(db, f"""
            select {count_expr} from raw_episodes e
            left join episode_observation o using(episode_id)
            left join episode_normalized_graph g using(episode_id) where {condition}
        """)
        rows.append({"criterion": metric, "episodes": count, "total_records": n,
                     "pct": round(100 * count / n, 6)})
    for row in query(db, """
        select coverage_status as criterion,count(*) as episodes
        from normalized_episodes group by coverage_status order by coverage_status
    """):
        rows.append({"criterion": "normalized_" + row["criterion"],
                     "episodes": row["episodes"], "total_records": n,
                     "pct": round(100 * row["episodes"] / n, 6)})
    return rows


def graph_readiness(db):
    specs = [
        ("monetary_transfers", "accounts, assets, transactions", "settled source -> destination",
         "amount atoms, mint, decimals, program", "settled_transfer_edges",
         "Only decoded settled transfer with endpoints and amount; balances are not transfers."),
        ("account_participation", "accounts, transactions", "account -> transaction",
         "signer, writable, key source, ordinal", "identified_accounts",
         "Address identity is not human identity; missing lookup keys limit coverage."),
        ("program_calls", "transactions, instructions, programs",
         "instruction -> program; parent -> child",
         "outer/inner order, operation, outcome", "identified_programs",
         "Unsupported opcode/program and missing parent information limit semantic claims."),
        ("authority_changes", "target accounts, authorities, transactions",
         "target -> old/new authority",
         "operation, authority type, allowance, outcome", "settled_authority_edges",
         "Only settled changes with known target and at least one authority."),
        ("dex_pool_interactions", "actors, pools, assets, transactions", "actor -> pool",
         "program, mint, operation; actual amounts separately", "settled_pool_edges",
         "Instruction parameters do not establish realized exchange amounts."),
        ("temporal_heterogeneous", "accounts, transactions, programs, assets, pools",
         "typed participation, calls, transfers, authority and swap observations",
         "slot, UTC time, transaction index, instruction ordering", "identified_accounts",
         "Minimum: accounts and programs identified, slot/time known; edge types remain sparse."),
    ]
    rows = []
    for name, nodes, edges, attrs, field, note in specs:
        predicate = f"t.{field}>0"
        if name == "temporal_heterogeneous":
            predicate += (
                " and t.identified_programs>0 and t.slot is not null and t.block_time is not null"
            )
        for cohort, total, eligible in db.execute(f"""
            select c.cohort,count(*),count_if({predicate})
            from cohorts c left join tx_availability t using(tx_id)
            group by c.cohort order by c.cohort
        """).fetchall():
            rows.append({"graph": name, "cohort": cohort, "nodes": nodes, "edges": edges,
                         "attributes": attrs,
                         "temporal_evidence": "slot/block_time/tx_index from RPC",
                         "total_subjects": total, "subjects_with_evidence": eligible or 0,
                         "limitations": note})
    auxiliary = {
        "monetary_transfers": ("transfers", "outcome='settled' and source_account is not null "
                               "and destination_account is not null and amount_atoms is not null"),
        "account_participation": ("transaction_accounts", "account_id is not null"),
        "program_calls": ("instructions", "program_id is not null"),
        "authority_changes": ("authority_changes",
                              "outcome='settled' and target_account is not null "
                              "and (old_authority is not null or new_authority is not null)"),
        "dex_pool_interactions": ("swaps", "pool is not null and actor is not null "
                                  "and outcome='settled'"),
    }
    for group in ("meteora", "solarchive"):
        total = scalar(db, f"select count(distinct tx_id) from {group}_transactions")
        for name, nodes, edges, attrs, _, note in specs:
            if name == "temporal_heterogeneous":
                eligible = scalar(db, f"""
                    select count(distinct t.tx_id) from {group}_transactions t
                    where t.slot is not null and t.block_time is not null
                    and t.tx_id in (select tx_id from {group}_transaction_accounts
                                    where account_id is not null)
                    and t.tx_id in (select tx_id from {group}_instructions
                                    where program_id is not null)
                """)
            else:
                table, condition = auxiliary[name]
                eligible = scalar(db, f"""
                    select count(distinct tx_id) from {group}_{table} where {condition}
                """)
            rows.append({"graph": name, "cohort": group, "nodes": nodes, "edges": edges,
                         "attributes": attrs, "temporal_evidence": "source observation timestamps",
                         "total_subjects": total, "subjects_with_evidence": eligible,
                         "limitations": note + " Source has a distinct collection method."})
    n, valid = db.execute("""
        select count(*),count_if(valid_order and roles_complete and unique_legs)
        from raw_episodes
    """).fetchone()
    rows.append({"graph": "publisher_dex_episode_relation", "cohort": "sandwich_episode",
                 "nodes": "reported bot, pool, assets, transaction signatures",
                 "edges": "publisher-assigned bot/pool/assets and role membership",
                 "attributes": "reported leg amounts and profit; not independently realized",
                 "temporal_evidence": "publisher day, slot and position",
                 "total_subjects": n, "subjects_with_evidence": valid,
                 "limitations": "Publisher-derived relation, not RPC-verified exchange edges."})
    return rows


def quality(db):
    statements = {
        "phishing": """
            select count(*) as records,count(distinct signature) as unique_signatures,
                count_if(signature_bytes is null) as invalid_signatures,
                count_if(event_time is null) as invalid_time,
                count_if(label not in ('AAT','ISA','STMT') or label is null) as unknown_labels,
                count(distinct source_index) as unique_source_indices,
                count_if(not loss_parseable) as unparseable_loss_fields,
                count_if(loss_parseable and loss_entries=0) as empty_loss_lists,
                count_if(invalid_loss_entries>0) as malformed_loss_records
            from phish
        """,
        "phishing_duplicate_groups": """
            select count_if(labels>1) as duplicate_signature_groups,
                   count_if(label_types>1) as conflicting_type_groups from phish_status
        """,
        "phishing_addresses": """
            select role,count(*) as appearances,count(distinct address) as unique_addresses,
                count(distinct signature) as transactions
            from phish_addresses group by role order by role
        """,
        "phishing_address_quality": """
            select role,count(*) as distinct_role_addresses,
                   count_if(not valid_address(address)) as invalid_base58_addresses
            from (select distinct role,address from phish_addresses)
            group by role order by role
        """,
        "phishing_type_rpc_coverage": """
            select p.label,count(distinct p.signature) as signatures,
                   count(distinct r.signature) as raw_rpc_signatures,
                   count(distinct t.tx_id) as normalized_signatures
            from phish p left join rpc_tx r
              on p.signature_bytes=r.signature and r.scope='research'
            left join main_transactions t on p.signature=t.tx_id
            group by p.label order by p.label
        """,
        "phishing_address_reuse": """
            select role,count_if(txs>1) as repeating_addresses,max(txs) as max_transactions
            from (select role,address,count(distinct signature) as txs
                  from phish_addresses group by role,address) group by role order by role
        """,
        "phishing_union_addresses": """
            select count(distinct address) as distinct_addresses,
                   count_if(roles>1) as multi_role_addresses
            from (select address,count(distinct role) as roles
                  from phish_addresses group by address)
        """,
        "phishing_graph_ready": """
            select count(*) as unique_phishing,
                count_if(r.signature is not null) as raw_rpc_observed,
                count_if(p.label_types=1 and r.structural_body and r.slots=1 and r.times=1
                    and r.success_values<=1) as raw_structural_ready,
                count_if(p.label_types=1 and r.structural_body and r.slots=1 and r.times=1
                    and r.success_values<=1 and r.success) as raw_structural_successful,
                count_if(p.label_types=1 and r.structural_body and r.slots=1 and r.times=1
                    and r.success_values<=1 and t.identified_accounts>0
                    and t.identified_programs>0 and t.block_time is not null)
                    as normalized_structural_ready,
                count_if(t.settled_transfer_edges>0) as settled_transfer_ready,
                count_if(t.settled_authority_edges>0) as authority_ready
            from phish_status p left join rpc_tx r
                on r.signature=p.signature_bytes and r.scope='research'
            left join tx_availability t on p.signature=t.tx_id
        """,
        "sandwich": """
            select count(*) as records,count(distinct episode_id) as locators,
                count(distinct role_key) as unique_role_identities,
                count(distinct record_hash) as unique_binary_records,
                count_if(not valid_order) as invalid_publisher_order,
                count_if(not roles_complete) as missing_roles,
                count_if(not unique_legs) as repeated_signatures_within_episode,
                count_if(not amounts_finite) as nonfinite_amounts,
                count_if(not amounts_nonnegative) as negative_leg_amounts,
                count(distinct bot) as front_bots,count(distinct bot_back) as back_bots,
                count(distinct pool) as pools,count(distinct mint_in) as input_mints,
                count(distinct mint_out) as output_mints
            from raw_episodes
        """,
        "sandwich_reused_addresses": """
            select role,count(*) as unique_addresses,count_if(episodes>1) as repeating_addresses,
                max(episodes) as max_episodes
            from (
                select role,address,count(distinct episode_id) as episodes
                from (
                    select episode_id,'front_bot' as role,bot as address from raw_episodes
                    union all select episode_id,'back_bot',bot_back from raw_episodes
                    union all select episode_id,'pool',pool from raw_episodes
                    union all select episode_id,'mint',mint_in from raw_episodes
                    union all select episode_id,'mint',mint_out from raw_episodes
                ) group by role,address
            ) group by role order by role
        """,
        "sandwich_roles": """
            select role,count(*) as leg_records,count(distinct signature) as unique_signatures
            from raw_legs group by role order by role
        """,
        "sandwich_reused_signatures": """
            select count(*) as unique_signatures,count_if(episodes>1) as reused_across_episodes,
                   count_if(roles>1) as multiple_roles,max(episodes) as max_episodes
            from (select signature,count(distinct episode_id) as episodes,
                    count(distinct role) as roles from raw_legs group by signature)
        """,
        "normalization_reconciliation": """
            select count(*) as joined,
                count_if(r.episode_id is null) as only_normalized,
                count_if(n.episode_id is null) as only_raw,
                count_if(r.legs<>n.legs_expected) as different_leg_counts,
                count_if(r.length_bytes<>n.length_bytes) as different_record_lengths,
                count_if(r.valid_order<>(n.quality_status='valid_order')) as different_order_rule
            from raw_episodes r full join normalized_episodes n using(episode_id)
        """,
        "normalized_role_reconciliation": """
            select count(*) as joined,count_if(r.episode_id is null) as only_normalized,
                count_if(n.episode_id is null) as only_raw,
                count_if(r.slot<>n.source_slot or r.position<>n.source_tx_index)
                    as mismatching_position
            from raw_legs r full join normalized_legs n
                using(episode_id,role,role_index)
        """,
        "normalized_observed_signature_reconciliation": """
            select count(*) as observed_roles,
                   count_if(decode_signature(n.subject_tx_id) is distinct from r.signature)
                       as subject_signature_mismatches,
                   count_if(decode_signature(n.observed_tx_id) is distinct from r.signature)
                       as rpc_signature_mismatches
            from normalized_legs n join raw_legs r using(episode_id,role,role_index)
            where n.observed_tx_id is not null
        """,
        "normalized_phishing_labels": """
            select count(*) as joined,
                count_if(p.signature is null) as only_normalized,
                count_if(l.subject_tx_id is null) as only_publisher,
                count_if(p.label<>l.label_value) as type_mismatch
            from phish p full join
              (select * from main_labels where label_kind='phishing') l
              on p.signature=l.subject_tx_id
        """,
        "normalized_episode_order": """
            select role,count(*) as observed_leg_records,
                count_if(slot_agrees=false) as slot_conflicts,
                count_if(position_agrees=false) as position_conflicts,
                count_if(position_agrees is null) as unknown_position
            from normalized_legs where observed_tx_id is not null group by role order by role
        """,
        "controls": """
            select family,count(*) as rows,count(distinct signature) as distinct_signatures,
                count_if(signature_bytes is null) as invalid_signatures,
                count_if(matched_pool is not null) as matched_pool_rows,
                count_if(block_time is null) as missing_time,
                count_if(signature in (select signature from phish)) as overlaps_phishing,
                count_if(signature_bytes in (select signature from raw_legs))
                    as overlaps_sandwich
            from controls group by family order by family
        """,
        "phishing_control_matching": """
            select count(*) as controls,
                count_if(p.signature is not null) as target_in_publisher,
                count_if(t.tx_id is not null) as target_in_normalized_rpc,
                count_if(c.slot=t.slot) as same_slot,
                count_if(to_timestamp(c.block_time)=t.block_time) as same_utc_timestamp
            from controls c left join phish_status p on c.matched_to=p.signature
            left join main_transactions t on c.matched_to=t.tx_id
            where c.family='phishing_control'
        """,
        "sandwich_control_matching": """
            select count(*) as controls,
                count_if(e.episode_id is not null) as target_in_publisher,
                count_if(s.episode_id is not null) as same_as_any_leg_slot,
                count_if(cast(to_timestamp(c.block_time) as date)=e.event_date) as same_utc_date
            from controls c left join raw_episodes e on c.matched_to=e.episode_id
            left join (select distinct episode_id,slot from raw_legs) s
              on c.matched_to=s.episode_id and c.slot=s.slot
            where c.family='sandwich_control'
        """,
        "control_cross_family_overlap": """
            select count(*) as shared_signatures
            from (select signature from controls group by signature having count(distinct family)>1)
        """,
        "positive_cross_source_overlap": """
            select count(distinct p.signature) as shared_signatures
            from phish p join raw_legs l on p.signature_bytes=l.signature
        """,
        "archive_overlap": """
            select 'meteora' as dataset,count(*) as overlapping_main_transactions
            from meteora_transactions where tx_id in (select tx_id from main_transactions)
            union all select 'solarchive',count(*) from solarchive_transactions
            where tx_id in (select tx_id from main_transactions)
            order by dataset
        """,
        "archive_positive_overlap": """
            select 'meteora' as dataset,
                   count_if(tx_id in (select signature from phish)) as phishing,
                   count_if(tx_id in (select subject_tx_id from normalized_legs)) as sandwich
            from meteora_transactions
            union all select 'solarchive',
                   count_if(tx_id in (select signature from phish)),
                   count_if(tx_id in (select subject_tx_id from normalized_legs))
            from solarchive_transactions order by dataset
        """,
        "history": """
            select family,record_kind,status,count(*) as rows,count(distinct address) as addresses,
                   count_if(lower_bound_reached) as reached_lower_bound
            from main_history_coverage group by all order by family,record_kind,status
        """,
        "raw_history": """
            select scope,count(*) as responses,count(distinct address) as addresses,
                   sum(listed) as listing_rows from rpc_history group by scope order by scope
        """,
        "phishing_history_participants": """
            select count(distinct p.address) as participants_with_listing
            from phish_addresses p join rpc_history h using(address)
            where h.scope='research'
        """,
        "meteora_actual_swaps": """
            select outcome,amount_evidence,count(*) as rows,count(actual_in_atoms) as actual_input,
                count(actual_out_atoms) as actual_output
            from meteora_swaps group by all order by outcome,amount_evidence
        """,
        "actual_swaps": """
            select amount_evidence,outcome,count(*) as rows,
                   count(actual_in_atoms) as actual_input,count(actual_out_atoms) as actual_output
            from main_swaps group by all order by amount_evidence,outcome
        """,
        "instruction_parse_status": """
            select parse_status,count(*) as rows from main_instructions group by all order by 1
        """,
        "transfer_outcomes": """
            select outcome,count(*) as rows from main_transfers group by all order by 1
        """,
        "raw_rpc_duplicates": """
            select scope,count(*) as signatures,sum(observations) as observations,
                count_if(observations>1) as repeated_signatures,
                count_if(slots>1 or positions>1 or times>1 or success_values>1)
                    as conflicting_observations
            from rpc_tx group by scope order by scope
        """,
        "normalized_duplicates": """
            select 'transactions' as table_name,count(*)-count(distinct tx_id) as duplicate_keys
            from main_transactions
            union all select 'instructions',count(*)-count(distinct (tx_id,instruction_id))
            from main_instructions
            union all select 'transaction_accounts',count(*)-count(distinct (tx_id,account_index))
            from main_transaction_accounts
            union all select 'episodes',count(*)-count(distinct episode_id) from normalized_episodes
            order by table_name
        """,
    }
    results = {name: query(db, sql) for name, sql in statements.items()}
    results["interpretation"] = {
        "phishing_label": (
            "Publisher-detected phishing transaction type, not independently proven maliciousness."
        ),
        "sandwich_label": (
            "Publisher-inferred episode; local parts are not a representative full corpus."
        ),
        "controls": (
            "Unlabeled, selected with matching rules and positive exclusions; not verified benign."
        ),
        "selection_bias": (
            "RPC availability, decoding and field presence can reveal collection policy; never "
            "use source paths, labels, selection flags, RPC status or provenance "
            "as predictive inputs."
        ),
        "time": (
            "Phishing publisher timestamps have no explicit timezone; RPC timestamps are UTC. "
            "SolArchive is historical out-of-period and Meteora a short sample."
        ),
        "eligibility": (
            "Structural graph readiness is an explicit minimum evidence rule, not proof of labels, "
            "complete semantics, realized amounts or independent train/test splits."
        ),
        "history": "Listing rows and lower-bound reach do not establish complete account history.",
        "independent": "Independent RPC caches audited separately; excluded from eligibility.",
        "normalization": (
            "Existing observation tables reused read-only; no old graph, feature, model or "
            "evaluation artifacts loaded. All episode locators and role positions reconciled; "
            "signature bytes independently checked for observed normalized roles, "
            "not unobserved ones."
        ),
        "missingness": (
            "Field coverage counts non-null values and nonblank strings, not semantic validity. "
            "Separate flags distinguish recorded empty arrays from unavailable observations. "
            "Zero decoded edge evidence does not establish absence of the real operation."
        ),
    }
    return results
