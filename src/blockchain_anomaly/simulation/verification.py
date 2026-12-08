"""Independent reconciliation of exported observations against ledger snapshots."""
import pyarrow as pa

def reconcile(db, initial, final, treasury):
    for name, state in (("initial", initial), ("final", final)):
        rows = [(key, a["balance"]) for key, a in state["accounts"].items()
                if a["kind"] in ("wallet", "token_account")]
        db.register(name+"_state", pa.table({
            "account_id": pa.array([k for k, _ in rows], type=pa.string()),
            "balance": pa.array([n for _, n in rows], type=pa.decimal128(38, 0)),
        }))
    checks = {
        "exported_balance_deltas": """
            with flows as (
                select tx_id, source_account account_id, -amount_atoms delta
                from sim_transfers where outcome='settled' and source_account is not null
                union all
                select tx_id, destination_account, amount_atoms
                from sim_transfers where outcome='settled' and destination_account is not null
                union all
                select x.tx_id,a.account_id,-x.fee_atoms from sim_transactions x
                join sim_transaction_accounts a using(network,tx_id) where a.account_index=0
                union all
                select tx_id, ? account_id, fee_atoms from sim_transactions
            ), expected as (
                select tx_id,account_id,sum(delta) delta from flows group by 1,2
            )
            select count(*) from expected e full outer join sim_balance_changes b
              using(tx_id,account_id) where coalesce(e.delta,0)<>coalesce(b.delta_atoms,0)
        """,
        "balance_continuity": """
            with ordered as (
                select b.*, lag(post_atoms) over w previous, row_number() over w n
                from sim_balance_changes b join sim_transactions x using(network,tx_id)
                window w as (partition by b.account_id order by x.slot,x.tx_index)
            )
            select count(*) from ordered o left join initial_state i using(account_id)
            where pre_atoms<>case when n=1 then coalesce(i.balance,0) else previous end
        """,
        "final_balance_reconciliation": """
            with last_balance as (
                select b.account_id, b.post_atoms from sim_balance_changes b
                join sim_transactions x using(network,tx_id)
                qualify row_number() over(partition by b.account_id
                                          order by x.slot desc,x.tx_index desc)=1
            )
            select count(*) from final_state f full outer join initial_state i using(account_id)
            full outer join last_balance l using(account_id)
            where coalesce(f.balance,0)<>coalesce(l.post_atoms,i.balance,0)
        """,
        "causal_time": """
            select count(*) from (
                select block_time,lag(block_time) over(order by slot,tx_index) previous
                from sim_transactions
            ) where block_time<previous
        """,
        "balance_operand_identity": """
            select count(*) from sim_balance_changes b
            left join sim_transaction_accounts a using(network,tx_id,account_index)
            where b.account_id is distinct from a.account_id
        """,
        "fee_only_failed": """
            select count(*) from sim_balance_changes b
            join sim_transactions x using(network,tx_id)
            join sim_transaction_accounts a using(network,tx_id,account_index)
            where x.execution_status='failed'
              and (b.delta_atoms<>case when a.account_index=0 then -x.fee_atoms
                                      when b.account_id=? then x.fee_atoms else 0 end
                   or b.pre_owner is distinct from b.post_owner)
        """,
    }
    results = {}
    for name, sql in checks.items():
        # Fee payer and treasury are distinct for generated traffic.
        params = [treasury] if "?" in sql else []
        results[name] = db.execute(sql, params).fetchone()[0]
    results["amm_execution_replay"] = replay_amm(db, initial, final)
    if any(results.values()):
        raise AssertionError(results)
    return results


def replay_amm(db, initial, final):
    """Independently verify persisted swaps, fees, direction, flows and final vaults."""
    pools = initial["pools"]
    reserves = {vault: initial["accounts"][vault]["balance"]
                for pool in pools.values() for vault in (pool["vault_a"], pool["vault_b"])}
    swaps = db.execute("""
        select s.pool,s.mint_in,s.mint_out,s.actual_in_atoms,s.actual_out_atoms,s.fee_atoms,
               s.minimum_out_atoms,a.destination_account,b.source_account
        from sim_swaps s join sim_transactions t using(network,tx_id)
        join sim_instructions i using(network,tx_id,instruction_id)
        join sim_transfers a on a.network=s.network and a.tx_id=s.tx_id
          and a.instruction_id=s.instruction_id and a.mint=s.mint_in
          and a.authority=s.actor and a.outcome='settled'
        join sim_transfers b on b.network=s.network and b.tx_id=s.tx_id
          and b.instruction_id=s.instruction_id and b.mint=s.mint_out
          and b.authority=s.pool and b.outcome='settled'
        where s.outcome='settled'
        order by t.slot,t.tx_index,i.outer_index
    """).fetchall()
    violations = 0
    count = db.execute("select count(*) from sim_swaps where outcome='settled'").fetchone()[0]
    if len(swaps) != count:
        violations += 1
    for pool_id, mint_in, mint_out, amount, output, fee, minimum, vin, vout in swaps:
        pool = pools.get(pool_id)
        if pool is None or vin not in reserves or vout not in reserves:
            violations += 1
            continue
        if mint_in == pool["mint_a"] and mint_out == pool["mint_b"]:
            expected_vaults = pool["vault_a"], pool["vault_b"]
        elif mint_in == pool["mint_b"] and mint_out == pool["mint_a"]:
            expected_vaults = pool["vault_b"], pool["vault_a"]
        else:
            violations += 1
            continue
        if (vin, vout) != expected_vaults:
            violations += 1
            continue
        amount, output, fee, minimum = map(int, (amount, output, fee, minimum))
        x, y = reserves[vin], reserves[vout]
        fee_floor, remainder = divmod(amount * pool["fee_bps"], 10000)
        expected_fee = fee_floor + int(remainder != 0)
        effective = amount - expected_fee
        # The smallest remaining reserve consistent with k, not the quote implementation.
        remaining, remainder = divmod(x*y, x+effective)
        expected_output = y - remaining - int(remainder != 0)
        if (fee != expected_fee or output != expected_output or output < minimum
                or not 0 < output < y or (x+amount)*(y-output) < x*y):
            violations += 1
        reserves[vin] += amount
        reserves[vout] -= output
    violations += sum(balance != final["accounts"][vault]["balance"]
                      for vault, balance in reserves.items())
    return violations
