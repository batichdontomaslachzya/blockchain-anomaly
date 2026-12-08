"""SQL-backed construction using only the normalized observed event tables."""
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

INPUTS = ("transactions", "transaction_accounts", "instructions", "instruction_accounts",
          "transfers", "authority_changes", "swaps")
TRANSFER_OPS = (
    "sol_transfer", "spl_transfer", "spl_transfer_checked", "transfer_checked_with_fee",
    "create_account_funding", "create_account_with_seed_funding", "nonce_withdraw",
    "native_transfer", "token_transfer",
)


def quote(value):
    return "'" + str(value).replace("\\", "/").replace("'", "''") + "'"


def relation(table, name, source_type, source, target_type, target, key, *,
             instruction="instruction_id", outcome="NULL", operation="NULL",
             asset="NULL", amount="NULL", signer="NULL", writable="NULL",
             authority="NULL", allowance="NULL", amount_in="NULL", amount_out="NULL",
             mint_in="NULL", mint_out="NULL", evidence="NULL", where="TRUE"):
    """Generate an explicitly typed relation; missing endpoints create no edge."""
    return f"""
        SELECT network, tx_id, CAST({instruction} AS VARCHAR) AS instruction_id,
            {key} AS event_id, {quote(name)} AS relation,
            node_key(network, {quote(source_type)}, {source}) AS src,
            node_key(network, {quote(target_type)}, {target}) AS dst,
            CAST({outcome} AS VARCHAR) AS outcome,
            CAST({operation} AS VARCHAR) AS operation,
            CAST({asset} AS VARCHAR) AS asset,
            CAST({amount} AS DECIMAL(38,0)) AS amount_atoms,
            CAST({signer} AS BOOLEAN) AS signer,
            CAST({writable} AS BOOLEAN) AS writable,
            CAST({authority} AS VARCHAR) AS authority_type,
            CAST({allowance} AS DECIMAL(38,0)) AS allowance_atoms,
            CAST({amount_in} AS DECIMAL(38,0)) AS actual_in_atoms,
            CAST({amount_out} AS DECIMAL(38,0)) AS actual_out_atoms,
            CAST({mint_in} AS VARCHAR) AS mint_in,
            CAST({mint_out} AS VARCHAR) AS mint_out,
            CAST({evidence} AS VARCHAR) AS amount_evidence
        FROM {table} WHERE ({where}) AND ({source}) IS NOT NULL AND ({target}) IS NOT NULL
    """


def edge_queries():
    i = "ikey(tx_id, instruction_id)"
    ik = "ekey('instruction', tx_id, instruction_id, NULL)"
    tk = "ekey('participation', tx_id, NULL, CAST(account_index AS VARCHAR))"
    operand = "ekey('operand', tx_id, instruction_id, CAST(ordinal AS VARCHAR))"
    transfer = "ekey('transfer', tx_id, instruction_id, CAST(event_index AS VARCHAR))"
    auth = "ekey('authority', tx_id, instruction_id, CAST(event_index AS VARCHAR))"
    swap = "ekey('swap', tx_id, instruction_id, swap_id)"
    asset = "CASE WHEN asset_type='native' THEN 'native' ELSE mint END"
    rules = [
        relation("transaction_accounts", "participates", "account", "account_id",
                 "transaction", "tx_id", tk, instruction="NULL",
                 signer="signer", writable="writable"),
        relation("instructions", "contains", "transaction", "tx_id", "instruction", i,
                 ik, outcome="outcome", operation="operation"),
        relation("instructions", "invokes", "instruction", i, "program", "program_id",
                 ik, outcome="outcome", operation="operation"),
        relation("instructions", "parent_cpi", "instruction",
                 "ikey(tx_id,parent_instruction_id)", "instruction", i, ik,
                 outcome="outcome", operation="operation"),
        relation("instruction_accounts", "instruction_operand", "instruction", i,
                 "account", "account_id", operand),
        relation("transfers", "settled_transfer", "account", "source_account",
                 "account", "destination_account", transfer, outcome="outcome",
                 operation="operation", asset=asset, amount="amount_atoms",
                 where="outcome='settled' AND operation IN ("
                 + ",".join(map(quote, TRANSFER_OPS)) + ")"),
        relation("transfers", "transfer_asset", "instruction", i, "asset", asset,
                 transfer, outcome="outcome", operation="operation", asset=asset),
        relation("transfers", "mint", "asset", asset, "account", "destination_account",
                 transfer, outcome="outcome", operation="operation", asset=asset,
                 amount="amount_atoms",
                 where="outcome='settled' AND operation IN ('mint','mint_to')"),
        relation("transfers", "burn", "account", "source_account", "asset", asset,
                 transfer, outcome="outcome", operation="operation", asset=asset,
                 amount="amount_atoms", where="outcome='settled' AND operation='burn'"),
    ]
    for name, target in (("authority_change", "target_account"),
                         ("previous_authority", "old_authority"),
                         ("new_authority", "new_authority"),
                         ("delegate", "new_authority")):
        where = ("authority_type='delegate'" if name == "delegate" else
                 "authority_type<>'delegate'" if name == "new_authority" else "TRUE")
        rules.append(relation("authority_changes", name, "instruction", i, "account",
                              target, auth, outcome="outcome", operation="operation",
                              authority="authority_type", allowance="allowance_atoms",
                              where=where))
    # A decoded pool/actor is an observed instruction role, not a transfer.
    # Actual quantities are present only where the normalizer confirms execution.
    for name, kind, target in (("swap_pool", "pool", "pool"),
                               ("swap_actor", "account", "actor"),
                               ("swap_input_asset", "asset", "mint_in"),
                               ("swap_output_asset", "asset", "mint_out")):
        actual = "CASE WHEN outcome='settled' AND amount_evidence='synthetic_execution'"
        rules.append(relation("swaps", name, "instruction", i, kind, target, swap,
                              outcome="outcome", operation="operation",
                              amount_in=actual + " THEN actual_in_atoms END",
                              amount_out=actual + " THEN actual_out_atoms END",
                              mint_in="mint_in", mint_out="mint_out",
                              evidence="amount_evidence"))
    return rules


def connect():
    db = duckdb.connect()
    db.execute("SET threads=1")
    db.execute("SET memory_limit='1200MB'")
    db.execute("SET preserve_insertion_order=false")
    return db


def source_views(db, source):
    for table in INPUTS:
        db.execute(f"CREATE VIEW {table} AS SELECT * FROM "
                   f"read_parquet({quote(Path(source) / (table + '.parquet'))})")
    db.execute("""
        CREATE MACRO node_key(n,k,x) AS CASE WHEN x IS NULL THEN NULL
            ELSE CAST(to_json([n,k,x]) AS VARCHAR) END;
        CREATE MACRO ikey(t,i) AS CASE WHEN i IS NULL THEN NULL
            ELSE CAST(to_json([t,i]) AS VARCHAR) END;
        CREATE MACRO ekey(k,t,i,j) AS CAST(to_json([k,t,i,j]) AS VARCHAR);
    """)


def construct(source, output):
    """Write deterministic Parquet tables to a new directory, without loading NX."""
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    with connect() as db:
        db.execute(f"SET temp_directory={quote(output / 'spill')}")
        source_views(db, source)
        networks = db.execute("SELECT DISTINCT network FROM transactions").fetchall()
        if len(networks) != 1:
            raise ValueError("One network per input corpus")
        tx_path, edge_path, node_path = (output / name for name in
                                         ("transactions.parquet", "edges.parquet", "nodes.parquet"))
        db.execute(f"""
            COPY (SELECT network, tx_id, slot, tx_index, block_time, execution_status,
                  node_key(network,'transaction',tx_id) AS node_id
                  FROM transactions ORDER BY slot, tx_index, tx_id)
            TO {quote(tx_path)} (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
        # Execute each relation independently. Stream sorted batches into one
        # Parquet file; sorting the combined union exceeds modest memory limits.
        writer = None
        try:
            for query in edge_queries():
                cursor = db.execute(f"""
                    WITH raw AS ({query})
                    SELECT CAST(to_json([r.network,r.event_id,r.relation]) AS VARCHAR) AS edge_id,
                        r.* EXCLUDE(outcome,operation), t.slot,t.tx_index,t.block_time,
                        i.outer_index,i.inner_index,
                        coalesce(r.outcome,i.outcome) AS outcome,
                        coalesce(r.operation,i.operation) AS operation,
                        t.execution_status
                    FROM raw r JOIN transactions t USING(network,tx_id)
                    LEFT JOIN instructions i USING(network,tx_id,instruction_id)
                    ORDER BY t.slot,t.tx_index,r.tx_id,i.outer_index,i.inner_index,edge_id
                """)
                reader = cursor.fetch_record_batch(65536)
                if writer is None:
                    writer = pq.ParquetWriter(edge_path, reader.schema, compression="zstd")
                for batch in reader:
                    writer.write_batch(batch)
        finally:
            if writer is not None:
                writer.close()
        db.execute(f"CREATE VIEW e AS SELECT * FROM read_parquet({quote(edge_path)})")
        db.execute(f"""
            COPY (WITH ids AS (
                SELECT src AS node_id FROM e UNION SELECT dst FROM e
                UNION SELECT node_id FROM read_parquet({quote(tx_path)})
            ) SELECT node_id, json_extract_string(node_id,'$[0]') AS network,
                json_extract_string(node_id,'$[1]') AS node_type,
                json_extract_string(node_id,'$[2]') AS source_id
              FROM ids ORDER BY node_id)
            TO {quote(node_path)} (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
    return output
