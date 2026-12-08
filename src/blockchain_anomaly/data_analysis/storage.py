"""Stream source records into disposable, bounded-memory SQL storage."""

import csv
import hashlib
import json
import sqlite3
from datetime import datetime

import pyarrow as pa

from .raw import decode_base58, loss_metadata, read_episodes, rpc_records


def fingerprint(files, root):
    """Fingerprint exactly the input files; no source writes."""
    result = {}
    for path in sorted(set(files)):
        stat = path.stat()
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        result[path.relative_to(root).as_posix()] = {
            "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest,
        }
    return result


def append_rows(db, name, rows):
    if not rows:
        return
    table = pa.Table.from_pylist(rows)
    db.register("incoming", table)
    try:
        db.execute(f"insert into {name} by name select * from incoming")
    finally:
        db.unregister("incoming")
    rows.clear()


def decode_signature(value):
    try:
        result = decode_base58(value)
        return result if len(result) == 64 else None
    except (ValueError, TypeError):
        return None


def valid_address(value):
    try:
        return len(decode_base58(value)) == 32
    except (ValueError, TypeError):
        return False


def load_phishing(db, file):
    db.execute("""
        create table phish(
          signature varchar, signature_bytes blob, source_index varchar, label varchar,
          event_time timestamp, source_time varchar, victims varchar, phishers varchar,
          token_accounts varchar, loss varchar, loss_parseable boolean,
          loss_entries bigint, invalid_loss_entries bigint
        )
    """)
    rows = []
    with file.open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            try:
                time = datetime.strptime(record["time"], "%Y/%m/%d %H:%M")
            except ValueError:
                time = None
            parseable, entries, invalid = loss_metadata(record["loss"])
            rows.append({
                "signature": record["signature"],
                "signature_bytes": decode_signature(record["signature"]),
                "source_index": record["index"], "label": record["phish_type"],
                "event_time": time, "source_time": record["time"],
                "victims": record["victims"], "phishers": record["phishers"],
                "token_accounts": record["token_accounts"], "loss": record["loss"],
                "loss_parseable": parseable, "loss_entries": entries,
                "invalid_loss_entries": invalid,
            })
            if len(rows) >= 10000:
                append_rows(db, "phish", rows)
    append_rows(db, "phish", rows)
    db.execute("""
        create table phish_addresses as
        select signature, role, trim(address) as address
        from (
          select signature, 'victim' as role, unnest(string_split(victims, ',')) as address
          from phish
          union all
          select signature, 'phisher', unnest(string_split(phishers, ',')) from phish
          union all
          select signature, 'token_account', unnest(string_split(token_accounts, ','))
          from phish
        ) where trim(address) not in ('', '[]', 'None', 'nan')
    """)


def load_sandwich(db, parts):
    db.execute("""
        create table raw_episodes(
          episode_id varchar, part varchar, offset_bytes bigint, length_bytes bigint,
          event_date date, category varchar, program varchar, bot blob, pool blob,
          mint_in blob, mint_out blob, bot_back blob, roles_complete boolean,
          valid_order boolean, unique_legs boolean, amounts_finite boolean,
          amounts_nonnegative boolean, legs bigint, role_key blob, record_hash blob
        )
    """)
    db.execute("""
        create table raw_legs(
          episode_id varchar, role varchar, role_index bigint, signature blob,
          slot bigint, position bigint
        )
    """)
    episodes, legs = [], []
    for path in parts:
        with path.open("rb") as stream:
            for episode, records in read_episodes(stream, path.name):
                episodes.append(episode)
                legs.extend(records)
                if len(episodes) >= 10000 or len(legs) >= 60000:
                    append_rows(db, "raw_episodes", episodes)
                    append_rows(db, "raw_legs", legs)
        print(f"Read {path.name}", flush=True)
    append_rows(db, "raw_episodes", episodes)
    append_rows(db, "raw_legs", legs)


def load_controls(db, files):
    db.execute("""
        create table controls(
          family varchar, signature varchar, signature_bytes blob, matched_to varchar,
          slot bigint, block_time bigint, program varchar, opcode varchar,
          match_type varchar, matched_pool varchar, label varchar
        )
    """)
    rows = []
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                rows.append({
                    "family": path.stem + "_control",
                    "signature": record["signature"],
                    "signature_bytes": decode_signature(record["signature"]),
                    "matched_to": record.get("matched_to"), "slot": record.get("slot"),
                    "block_time": record.get("block_time"), "program": record.get("program"),
                    "opcode": record.get("opcode_hex"), "match_type": record.get("match"),
                    "matched_pool": record.get("matched_pool"), "label": record.get("label"),
                })
    append_rows(db, "controls", rows)


def load_rpc(db, files, root):
    db.execute("""
        create table rpc(
          signature blob, slot bigint, position bigint, block_time bigint,
          has_accounts boolean, has_instructions boolean, has_meta boolean,
          has_balances boolean, has_inner boolean, has_token_balances boolean,
          has_logs boolean, success boolean, source varchar, scope varchar
        )
    """)
    db.execute("""
        create table rpc_history(
          source varchar, scope varchar, address varchar, listed bigint
        )
    """)
    counts = []
    rows, listings = [], []
    for path in files:
        source = path.relative_to(root).as_posix()
        scope = "research" if path.is_relative_to(root / "raw") else "independent"
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as conn:
            attempts = conn.execute("select count(*) from attempts").fetchone()[0]
            responses = conn.execute("select count(*) from responses").fetchone()[0]
            methods = conn.execute(
                "select method,count(*) from responses group by method order by method"
            ).fetchall()
            stats = {"source": source, "scope": scope, "attempts": attempts,
                     "responses": responses, "methods": dict(methods),
                     "transaction_bodies": 0, "null_or_error_results": 0,
                     "invalid_signatures": 0, "body_hash_mismatches": 0}
            for method, params, body, digest in conn.execute(
                "select method,params_json,body,sha256 from responses order by request_key"
            ):
                if hashlib.sha256(body).hexdigest() != digest:
                    stats["body_hash_mismatches"] += 1
                    continue
                request = json.loads(params)
                response = json.loads(body)
                result = response.get("result")
                if result is None:
                    stats["null_or_error_results"] += 1
                    continue
                if method == "getSignaturesForAddress" and isinstance(result, list):
                    listings.append({"source": source, "scope": scope,
                                     "address": request[0], "listed": len(result)})
                for record in rpc_records(method, request, result):
                    if len(record["signature"]) != 64:
                        stats["invalid_signatures"] += 1
                        continue
                    rows.append(record | {"source": source, "scope": scope})
                    stats["transaction_bodies"] += 1
                    if len(rows) >= 20000:
                        append_rows(db, "rpc", rows)
            counts.append(stats)
        print(f"Read RPC: {source}", flush=True)
    append_rows(db, "rpc", rows)
    append_rows(db, "rpc_history", listings)
    return counts


def attach_normalized(db, root):
    for group in ("main", "quarantine", "meteora", "solarchive"):
        for path in sorted((root / group).glob("*.parquet")):
            # Paths are parameters, not interpolated SQL. View names come from known
            # local filenames; reject any characters outside the identifier alphabet.
            name = group + "_" + path.stem
            if not name.replace("_", "").isalnum():
                raise ValueError(f"invalid table name: {name}")
            relation = db.read_parquet(str(path))
            relation.create_view(name)
