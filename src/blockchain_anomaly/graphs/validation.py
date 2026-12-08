"""Independent checks against normalized source observations."""
from pathlib import Path

from .construction import TRANSFER_OPS, quote, source_views
from .temporal import FORBIDDEN
from .schema import RELATION_TYPES


def scalar(db, sql, params=()):
    return db.execute(sql, params).fetchone()[0]


def validate_relation_types(store):
    clauses = " ".join(
        f"WHEN {quote(name)} THEN json_extract_string(src,'$[1]')={quote(src)} "
        f"AND json_extract_string(dst,'$[1]')={quote(dst)}"
        for name, (src, dst) in RELATION_TYPES.items()
    )
    return scalar(store.db, f"""
        SELECT count(*) FROM edges WHERE NOT coalesce(
            CASE relation {clauses} ELSE false END, false)
    """) == 0


def validate_remaining_counts(store, source):
    """Check all additional authority and swap-role relations against decoded rows."""
    from .construction import connect
    with connect() as ref:
        source_views(ref, source)
        expected = dict(ref.execute("""
            SELECT 'previous_authority',count(*) FROM authority_changes
                WHERE old_authority IS NOT NULL
            UNION ALL SELECT 'new_authority',count(*) FROM authority_changes
                WHERE new_authority IS NOT NULL AND authority_type<>'delegate'
            UNION ALL SELECT 'delegate',count(*) FROM authority_changes
                WHERE new_authority IS NOT NULL AND authority_type='delegate'
            UNION ALL SELECT 'swap_input_asset',count(*) FROM swaps WHERE mint_in IS NOT NULL
            UNION ALL SELECT 'swap_output_asset',count(*) FROM swaps WHERE mint_out IS NOT NULL
        """).fetchall())
    actual = dict(store.db.execute(
        "SELECT relation,count(*) FROM edges WHERE relation IN (SELECT unnest(?)) GROUP BY 1",
        [list(expected)]).fetchall())
    return all(actual.get(k,0)==v for k,v in expected.items())


def validate_instruction_order(store, source):
    path = quote(Path(source) / "instructions.parquet")
    return scalar(store.db, f"""
        SELECT count(*) FROM (SELECT * FROM edges WHERE instruction_id IS NOT NULL) e
        LEFT JOIN read_parquet({path}) i USING(network,tx_id,instruction_id)
        WHERE i.instruction_id IS NULL
            OR e.outer_index IS DISTINCT FROM i.outer_index
            OR e.inner_index IS DISTINCT FROM i.inner_index
    """) == 0


def validate(store, source):
    db = store.db
    # Source views use a separate connection to avoid colliding with stored views.
    from .construction import connect
    with connect() as ref:
        source_views(ref, source)
        source_counts = dict(ref.execute(
            "SELECT 'transactions',count(*) FROM transactions "
            "UNION ALL SELECT 'participates',count(*) FROM transaction_accounts "
            "WHERE account_id IS NOT NULL "
            "UNION ALL SELECT 'contains',count(*) FROM instructions "
            "UNION ALL SELECT 'invokes',count(*) FROM instructions WHERE program_id IS NOT NULL "
            "UNION ALL SELECT 'parent_cpi',count(*) FROM instructions "
            "WHERE parent_instruction_id IS NOT NULL "
            "UNION ALL SELECT 'instruction_operand',count(*) FROM instruction_accounts "
            "WHERE account_id IS NOT NULL").fetchall())
        ops = ",".join(map(quote, TRANSFER_OPS))
        source_counts["settled_transfer"] = scalar(ref, f"""
            SELECT count(*) FROM transfers WHERE outcome='settled'
            AND operation IN ({ops}) AND source_account IS NOT NULL
            AND destination_account IS NOT NULL
        """)
        # Transfer relation comparison, including exact normalized keys and weights.
        ref.execute(f"CREATE VIEW graph_edges AS SELECT * FROM "
                    f"read_parquet({quote(store.path / 'edges.parquet')})")
        differences = scalar(ref, f"""
            WITH expected AS (
                SELECT network,tx_id,instruction_id,
                    ekey('transfer',tx_id,instruction_id,CAST(event_index AS VARCHAR)) event_id,
                    node_key(network,'account',source_account) src,
                    node_key(network,'account',destination_account) dst,
                    CASE WHEN asset_type='native' THEN 'native' ELSE mint END asset,
                    amount_atoms
                FROM transfers WHERE outcome='settled' AND operation IN ({ops})
                    AND source_account IS NOT NULL AND destination_account IS NOT NULL
            ), actual AS (
                SELECT network,tx_id,instruction_id,event_id,src,dst,asset,amount_atoms
                FROM graph_edges WHERE relation='settled_transfer'
            )
            SELECT count(*) FROM ((SELECT * FROM expected EXCEPT ALL SELECT * FROM actual)
               UNION ALL (SELECT * FROM actual EXCEPT ALL SELECT * FROM expected))
        """)
        source_counts["authority_change"] = scalar(ref, "SELECT count(*) FROM authority_changes "
                                                  "WHERE target_account IS NOT NULL")
        source_counts["swap_pool"] = scalar(
            ref, "SELECT count(*) FROM swaps WHERE pool IS NOT NULL")
        source_counts["swap_actor"] = scalar(
            ref, "SELECT count(*) FROM swaps WHERE actor IS NOT NULL")
        source_counts["transfer_asset"] = scalar(ref, "SELECT count(*) FROM transfers "
                                                 "WHERE asset_type='native' OR mint IS NOT NULL")
        source_counts["mint"] = scalar(
            ref, "SELECT count(*) FROM transfers WHERE outcome='settled' "
                                      "AND operation IN ('mint','mint_to') "
                                      "AND destination_account IS NOT NULL AND mint IS NOT NULL")
        source_counts["burn"] = scalar(
            ref, "SELECT count(*) FROM transfers WHERE outcome='settled' "
                                      "AND operation='burn' AND source_account IS NOT NULL "
                                      "AND mint IS NOT NULL")
    relations = dict(db.execute("SELECT relation,count(*) FROM edges GROUP BY 1").fetchall())
    checks = {
        "event_counts": all((scalar(db, "SELECT count(*) FROM transactions")
                             if k == "transactions" else relations.get(k, 0)) == v
                            for k, v in source_counts.items()),
        "exact_transfer_events": differences == 0,
        "unique_edges": scalar(db, "SELECT count(*)-count(DISTINCT edge_id) FROM edges") == 0,
        "unique_nodes": scalar(db, "SELECT count(*)-count(DISTINCT node_id) FROM nodes") == 0,
        "valid_endpoints": scalar(db, """
            SELECT count(*) FROM edges e LEFT JOIN nodes u ON e.src=u.node_id
            LEFT JOIN nodes v ON e.dst=v.node_id
            WHERE u.node_id IS NULL OR v.node_id IS NULL OR u.network<>e.network
                OR v.network<>e.network
        """) == 0,
        "valid_transaction_refs": scalar(db, """
            SELECT count(*) FROM edges e LEFT JOIN transactions t USING(network,tx_id)
            WHERE t.tx_id IS NULL OR e.slot IS DISTINCT FROM t.slot
                OR e.tx_index IS DISTINCT FROM t.tx_index
                OR e.block_time IS DISTINCT FROM t.block_time
        """) == 0,
        "settled_only": scalar(db, """
            SELECT count(*) FROM edges WHERE relation IN ('settled_transfer','mint','burn')
                AND (outcome IS DISTINCT FROM 'settled'
                     OR execution_status IS DISTINCT FROM 'success' OR amount_atoms<0)
        """) == 0,
        "bipartite": scalar(db, """
            SELECT count(*) FROM edges WHERE relation='participates' AND
            (json_extract_string(src,'$[1]')<>'account'
             OR json_extract_string(dst,'$[1]')<>'transaction')
        """) == 0,
        "typed_relations": validate_relation_types(store),
        "remaining_role_counts": validate_remaining_counts(store, source),
        "instruction_order": validate_instruction_order(store, source),
        "one_network": scalar(db, "SELECT count(DISTINCT network) FROM nodes") == 1,
        "no_predictive_labels": all(not FORBIDDEN.intersection(
            row[0] for row in db.execute(f"DESCRIBE {table}").fetchall())
            for table in ("nodes", "edges", "transactions")),
        "actual_amount_evidence": scalar(db, """
            SELECT count(*) FROM edges WHERE
                (actual_in_atoms IS NOT NULL OR actual_out_atoms IS NOT NULL)
                AND (outcome IS DISTINCT FROM 'settled'
                     OR amount_evidence IS DISTINCT FROM 'synthetic_execution')
        """) == 0,
    }
    if not all(checks.values()):
        raise ValueError(f"Graph validation failed: {checks}; counts={source_counts}, {relations}")
    return checks



def validate_mask_pair(full_path, masked_path, mode):
    """Compare independently constructed observations; never use full to build masked."""
    from .construction import connect
    with connect() as db:
        for name, path in (("full", full_path), ("masked", masked_path)):
            db.execute(f"CREATE VIEW {name}_edges AS SELECT * FROM "
                       f"read_parquet({quote(path / 'edges.parquet')})")
            db.execute(f"CREATE VIEW {name}_tx AS SELECT * FROM "
                       f"read_parquet({quote(path / 'transactions.parquet')})")
        if mode.startswith("events-"):
            # Every surviving transaction retains all its exact edge rows.
            extra = scalar(db, """
                SELECT count(*) FROM (SELECT * FROM masked_edges EXCEPT ALL
                    SELECT * FROM full_edges)
            """)
            missing = scalar(db, """
                SELECT count(*) FROM (
                    SELECT f.* FROM full_edges f JOIN masked_tx t USING(network,tx_id)
                    EXCEPT ALL SELECT * FROM masked_edges
                )
            """)
            extra_tx = scalar(db, """
                SELECT count(*) FROM (SELECT * FROM masked_tx EXCEPT ALL
                    SELECT * FROM full_tx)
            """)
            return dict(no_extra_edges=extra==0, complete_surviving_events=missing==0,
                        exact_surviving_transactions=extra_tx==0)
        if not mode.startswith("fields-"):
            raise ValueError(mode)
        cols = [row[0] for row in db.execute("DESCRIBE full_edges").fetchall()]
        nullable = {"signer","writable","block_time","operation","amount_atoms",
                    "allowance_atoms","actual_in_atoms","actual_out_atoms"}
        structural = [c for c in cols if c not in nullable and c!="edge_id"]
        # Null can remove a measurement, but never invent or change a known one.
        different = " OR ".join(f"m.{c} IS DISTINCT FROM f.{c}" for c in structural)
        altered = " OR ".join(f"(m.{c} IS NOT NULL AND m.{c} IS DISTINCT FROM f.{c})"
                              for c in sorted(nullable))
        wrong = scalar(db, f"""
            SELECT count(*) FROM masked_edges m FULL JOIN full_edges f USING(edge_id)
            WHERE m.edge_id IS NULL OR f.edge_id IS NULL OR ({different}) OR ({altered})
        """)
        bad_tx = scalar(db, """
            SELECT count(*) FROM masked_tx m FULL JOIN full_tx f USING(network,tx_id)
            WHERE m.tx_id IS NULL OR f.tx_id IS NULL OR m.node_id<>f.node_id
            OR m.slot IS DISTINCT FROM f.slot OR m.tx_index IS DISTINCT FROM f.tx_index
            OR m.execution_status IS DISTINCT FROM f.execution_status
            OR (m.block_time IS NOT NULL AND m.block_time IS DISTINCT FROM f.block_time)
        """)
        return dict(structure_and_nonnull_values_preserved=wrong==0,
                    transaction_keys_preserved=bad_tx==0)
