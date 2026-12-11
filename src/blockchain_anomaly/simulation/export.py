"""Persist synthetic observations separately from configuration and ground truth."""
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import duckdb

from blockchain_anomaly.normalization.merge import attach
from blockchain_anomaly.normalization.schema import OBSERVED, SCHEMA
from blockchain_anomaly.normalization.validation import validate
from blockchain_anomaly.normalization.writer import ParquetSink

from .activity import generate, initialize
from .ledger import PROGRAMS
from .verification import reconcile

FIELDS = {name: tuple(f.name for f in table.arrow)[1:] for name, table in SCHEMA.items()}


def json_file(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, default=str)+"\n",
                    encoding="utf-8")


def writable_accounts(ledger, payer, operations):
    writable = {payer, ledger.treasury}
    for op in operations:
        if op.kind in ("native_transfer", "token_transfer", "swap"):
            writable.update(k for k in (op.source, op.dest) if k is not None)
        elif op.kind in ("approve", "revoke", "set_owner"):
            writable.add(op.source)
        elif op.kind in ("mint", "burn"):
            writable.update(k for k in (op.source, op.dest, op.mint) if k is not None)
        elif op.kind == "create_token":
            writable.add(op.dest)
        if op.kind == "swap" and op.pool in ledger.pools:
            pool = ledger.pools[op.pool]
            writable.update((pool.vault_a, pool.vault_b))
    return writable


class Export:
    def __init__(self, sink, metadata, ledger):
        self.sink = sink
        self.metadata = metadata
        self.ledger = ledger
        self.seen = {}
        self.types = {}
        self.programs = set(PROGRAMS.values())

    def put(self, table, **row):
        fields = FIELDS[table]
        if set(row) - set(fields):
            raise ValueError(f"Unknown fields for {table}: {set(row)-set(fields)}")
        target = self.metadata if table == "observation_coverage" else self.sink
        target.put(table, *(row.get(f) for f in fields))

    def observe(self, key, receipt):
        if key not in self.seen:
            self.seen[key] = [receipt.slot, receipt.slot, receipt.time, receipt.time]
        else:
            self.seen[key][1] = receipt.slot
            self.seen[key][3] = receipt.time
        a = receipt.after.get(key) or receipt.before.get(key)
        if a is not None:
            self.types[key] = a.kind
        elif key in self.programs:
            self.types[key] = "program"

    def transaction(self, r):
        self.programs.update(op.program_id for op in r.operations)
        keys = list(dict.fromkeys([r.payer, *r.signers, self.ledger.treasury,
                                   *(a for e in r.effects for a in e.operands)]))
        # Include every referenced identity, including prior authorities on attempted changes.
        positions = {key: i for i, key in enumerate(keys)}
        self.put("transactions", tx_id=r.id, slot=r.slot, block_time=r.time,
                 tx_index=r.position, version="synthetic", execution_status=(
                     "success" if r.success else "failed"),
                 error_json=None if r.success else json.dumps({"reason": r.error}),
                 fee_atoms=r.fee, signer_count=len(r.signers), alt_status="not_applicable",
                 instruction_status="compiled")
        writable = writable_accounts(self.ledger, r.payer, r.operations)
        for key, index in positions.items():
            self.observe(key, r)
            self.put("transaction_accounts", tx_id=r.id, account_index=index,
                     account_id=key, signer=key in r.signers, writable=key in writable,
                     key_source="static")
        for i, (op, effect, outcome) in enumerate(zip(r.operations, r.effects, r.outcomes,
                                                       strict=True)):
            iid = f"{i}:-"
            program = op.program_id
            common = dict(tx_id=r.id, instruction_id=iid)
            self.put("instructions", **common, outer_index=i, stack_height=1,
                     program_id=program, raw_program_index=positions[program],
                     parse_status="opaque" if op.program is not None else "decoded",
                     operation=op.kind, outcome=outcome)
            for ordinal, key in enumerate(effect.operands):
                self.put("instruction_accounts", **common, ordinal=ordinal,
                         transaction_account_index=positions[key], account_id=key)
            event = dict(**common, program_id=program, outcome=outcome)
            for index, row in enumerate(effect.transfers):
                self.put("transfers", **event, event_index=index, **row)
            if effect.authority is not None:
                self.put("authority_changes", **event, event_index=0, **effect.authority)
            if effect.swap is not None:
                swap = effect.swap.copy()
                if outcome != "settled":
                    for field in ("actual_in_atoms", "actual_out_atoms", "fee_atoms"):
                        swap.pop(field, None)
                    swap["amount_evidence"] = "synthetic_intent"
                self.put("swaps", **event, swap_id=iid, **swap)
        for key, index in positions.items():
            old, new = r.before.get(key), r.after.get(key)
            a = new or old
            if a is None or a.kind not in ("wallet", "token_account"):
                continue
            pre, post = old.balance if old else 0, new.balance if new else 0
            mint = a.mint
            decimals = self.ledger.assets[mint].decimals if mint else 9
            self.put("balance_changes", tx_id=r.id, balance_id=f"balance:{index}",
                     account_index=index, account_id=key,
                     asset_type="token" if mint else "native", mint=mint,
                     pre_atoms=pre, post_atoms=post, delta_atoms=post-pre,
                     pre_decimals=decimals if old else None,
                     post_decimals=decimals if new else None,
                     pre_owner=old.owner if old else None, post_owner=new.owner if new else None,
                     amount_evidence="synthetic_execution")
        self.put("observation_coverage", tx_id=r.id, observations=1, has_accounts=True,
                 has_instructions=True, has_meta=True, has_native_balances=True,
                 has_token_balances=True, has_inner=False, has_logs=False,
                 status="consistent", conflict_fields=[], parser_status="synthetic")

    def dimensions(self):
        for key in sorted(set(self.seen) | set(self.ledger.accounts) | self.programs):
            a = self.ledger.accounts.get(key)
            kind = a.kind if a is not None else self.types.get(key, "unknown")
            if key in self.programs:
                kind = "program"
            first, last, start, end = self.seen.get(key, (None, None, None, None))
            lifetime = dict(first_seen_slot=first, last_seen_slot=last,
                            first_seen_at=start, last_seen_at=end)
            self.put("accounts", account_id=key, account_type=kind,
                     evidence_types=[kind] if kind != "unknown" else [], **lifetime)
            if key in self.programs:
                self.put("programs", program_id=key, program_name=key,
                         decoder_supported=not key.startswith("sim-opaque-"), **lifetime)
        self.put("assets", asset_id="native", asset_type="native", decimals=9)
        for mint, asset in sorted(self.ledger.assets.items()):
            self.put("assets", asset_id=mint, mint=mint, asset_type="token",
                     decimals=asset.decimals)


def truth(ledger):
    return dict(accounts={k: asdict(v) for k, v in sorted(ledger.accounts.items())},
                assets={k: asdict(v) for k, v in sorted(ledger.assets.items())},
                pools={k: asdict(v) for k, v in sorted(ledger.pools.items())},
                supply={"native" if k is None else k: v for k, v in ledger.supply.items()})


def run(cfg, directory, *, receipt_source=None):
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(directory)
    directory.mkdir(parents=True, exist_ok=True)
    metadata_dir = directory/"metadata"
    metadata_dir.mkdir()
    ledger, wallets, tokens = initialize(cfg)
    initial = truth(ledger)
    json_file(metadata_dir/"configuration.json", asdict(cfg))
    json_file(metadata_dir/"initial_state.json", initial)
    operations, status, failures, activity, arrivals = (Counter() for _ in range(5))
    participation = Counter()
    amounts = defaultdict(list)
    reserves = defaultdict(list)
    swap_count = 0

    def trace(i):
        for pool in ledger.pools.values():
            reserves[pool.id].append((i, ledger.accounts[pool.vault_a].balance,
                                     ledger.accounts[pool.vault_b].balance))

    trace(0)
    source = generate if receipt_source is None else receipt_source
    with ParquetSink(directory/"observed", OBSERVED, network=ledger.network) as sink, \
            ParquetSink(metadata_dir, ["observation_coverage"], network=ledger.network) as meta:
        exporter = Export(sink, meta, ledger)
        i = 0
        for i, r in enumerate(source(cfg, ledger, wallets, tokens), 1):
            exporter.transaction(r)
            status["success" if r.success else "failed"] += 1
            if not r.success:
                failures[r.error] += 1
            activity[r.payer] += 1
            participation.update(set(r.before) - {ledger.treasury} - exporter.programs)
            arrivals[ledger.clock//10000] += 1
            for op, effect, outcome in zip(r.operations, r.effects, r.outcomes, strict=True):
                operations[op.kind, outcome] += 1
                if outcome == "settled":
                    swap_count += int(effect.swap is not None)
                    for row in effect.transfers:
                        if (row["source_account"] is not None
                                and row["destination_account"] is not None):
                            amounts[row["mint"] or "native"].append(row["amount_atoms"])
            if i % 100 == 0 or i == cfg.transactions:
                ledger.check()
                trace(i)
        if i != cfg.transactions:
            raise AssertionError("Receipt count differs from configuration")
        exporter.dimensions()
    ledger.check()
    final = truth(ledger)
    json_file(metadata_dir/"final_state.json", final)
    with duckdb.connect() as db:
        attach(db, metadata_dir, "sim_")
        stats, validation = validate(db, directory/"observed", "synthetic", "sim_")
        coverage_count = db.execute("select count(*) from sim_observation_coverage").fetchone()[0]
        if coverage_count != cfg.transactions:
            raise AssertionError("Incomplete coverage")
        if validation["errors"]:
            raise AssertionError(validation["errors"])
        # Coverage is stored separately but must obey the same schema and identity contract.
        import pyarrow.parquet as pq
        if not pq.read_schema(metadata_dir/"observation_coverage.parquet").equals(
                SCHEMA["observation_coverage"].arrow):
            raise AssertionError("Invalid coverage schema")
        if db.execute("""select count(*) from sim_observation_coverage c
                         where not exists (select 1 from sim_transactions t
                         where c.network=t.network and c.tx_id=t.tx_id)""").fetchone()[0]:
            raise AssertionError("Orphan coverage row")
        if db.execute("select count(distinct (network,tx_id)) from sim_observation_coverage"
                      ).fetchone()[0] != cfg.transactions:
            raise AssertionError("Duplicate coverage rows")
        reconciliation = reconcile(db, initial, final, ledger.treasury)
    return dict(seed=cfg.seed, network=ledger.network, transactions=cfg.transactions,
                initial_accounts=len(initial["accounts"]), final_accounts=len(ledger.accounts),
                wallets=len(wallets), assets=len(ledger.assets), pools=len(ledger.pools),
                slot_count=ledger.slot+1, virtual_ms=ledger.clock, status=dict(status),
                failure_reasons=dict(failures), swap_count=swap_count,
                operation_counts=[dict(operation=k, outcome=o, count=n)
                                  for (k,o),n in sorted(operations.items())],
                account_activity=[activity[k] for k in wallets],
                account_participation=[participation[k] for k in ledger.accounts
                                       if k != ledger.treasury],
                arrivals=sorted(arrivals.items()), amounts=dict(amounts),
                reserves=dict(reserves), checks=dict(ledger.checks),
                validation=validation, reconciliation=reconciliation, table_statistics=stats)
