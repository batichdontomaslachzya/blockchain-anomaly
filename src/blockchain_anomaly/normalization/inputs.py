"""Read existing RPC bodies without modifying the source caches."""

import hashlib
import json
import sqlite3
from collections import Counter
from dataclasses import dataclass, field

import pyarrow as pa

from .decoders import exact
from .encoding import unbase58
from .rpc import Dimension, TransactionRef, timestamp, write_rpc_tx
from .schema import OBSERVED
from .writer import ParquetSink

RPC_TABLES = tuple(name for name in OBSERVED if name != "assets")
FLAGS = ("has_accounts", "has_instructions", "has_meta", "has_native_balances",
         "has_token_balances", "has_inner", "has_logs")


def observations(paths, root):
    # Full block responses establish positions. Process them before direct responses.
    for method in ("getBlock", "getTransaction"):
        for path in sorted(paths):
            source = path.relative_to(root).as_posix()
            with sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1",
                                 uri=True) as db:
                query = ("select request_key,params_json,body,sha256 from responses "
                         "where method=? order by request_key")
                for key, params, body, digest in db.execute(query, (method,)):
                    if hashlib.sha256(body).hexdigest() != digest:
                        raise ValueError(f"RPC hash mismatch: {source}, {key}")
                    args = json.loads(params)
                    value = json.loads(body).get("result")
                    if not isinstance(value, dict):
                        continue
                    if method == "getBlock":
                        if args[1].get("transactionDetails") != "full":
                            raise ValueError("Block response has no guaranteed ledger indices")
                        for index, tx in enumerate(value.get("transactions") or []):
                            yield (source, f"{key}:{index}", "rpc_block_tx", digest, tx,
                                   args[0], timestamp(value.get("blockTime")), index,
                                   value.get("blockhash"), None)
                    else:
                        yield (source, f"{key}:tx", "rpc_direct_tx", digest, value,
                               value.get("slot"), timestamp(value.get("blockTime")),
                               value.get("transactionIndex"), None, args[0])


def payload_flags(value):
    message = value["transaction"]["message"]
    meta = value.get("meta")
    known = isinstance(meta, dict)
    meta = meta if known else {}
    return (bool(message.get("accountKeys")), isinstance(message.get("instructions"), list),
            known, all(isinstance(meta.get(k), list) for k in ("preBalances", "postBalances")),
            all(isinstance(meta.get(k), list) for k in ("preTokenBalances", "postTokenBalances")),
            isinstance(meta.get("innerInstructions"), list),
            isinstance(meta.get("logMessages"), list))


def reference(value, slot, when, position):
    meta = value.get("meta") or {}
    status = ("unknown" if "err" not in meta else
              "success" if meta["err"] is None else "failed")
    return TransactionRef(slot, when, position, status, exact(meta.get("fee")))


def content_hash(value):
    # Compare canonical execution payload, not endpoint envelope or block position.
    body = {k: value.get(k) for k in ("transaction", "meta", "version")}
    if isinstance(body["meta"], dict):
        # getBlock(rewards=False) omits this field; rewards are not transaction events.
        body["meta"] = {k: v for k, v in body["meta"].items() if k != "rewards"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).digest()


@dataclass
class Observation:
    ref: TransactionRef
    digest: bytes
    flags: tuple
    block_hash: str | None
    observations: int = 0
    conflicts: set = field(default_factory=set)
    parser_status: str = "reused"

    def merge(self, ref, digest, flags, block_hash):
        self.observations += 1
        self.flags = tuple(a or b for a, b in zip(self.flags, flags, strict=True))
        for name in ("slot", "time", "position", "outcome", "fee"):
            a, b = getattr(self.ref, name), getattr(ref, name)
            if a is None or a == "unknown":
                setattr(self.ref, name, b)
            elif b is not None and b != "unknown" and a != b:
                self.conflicts.add(name)
        if self.digest != digest:
            self.conflicts.add("payload")
        if self.block_hash is None:
            self.block_hash = block_hash
        elif block_hash is not None and self.block_hash != block_hash:
            self.conflicts.add("block_hash")


def normalize_rpc(paths, root, output, legacy=None, repair=None):
    """Reuse legacy compatible bodies, parse only new and known at-risk transactions."""
    legacy = legacy or {}
    repair = repair or set()
    registry = {}
    dims = Dimension()
    stats = Counter()
    tables = (*RPC_TABLES, "provenance", "observation_coverage")
    with ParquetSink(output, tables) as sink:
        for record in observations(paths, root):
            source, locator, kind, digest, value, slot, when, index, block_hash, requested = record
            sigs = value.get("transaction", {}).get("signatures") or []
            sig = sigs[0] if sigs else None
            if (not sig or len(unbase58(sig)) != 64 or (requested and sig != requested)
                    or not isinstance(value["transaction"].get("message"), dict)):
                raise ValueError(f"Invalid RPC transaction identity: {source}, {locator}")
            ref = reference(value, slot, when, index)
            flags = payload_flags(value)
            payload = content_hash(value)
            if sig not in registry:
                item = registry[sig] = Observation(ref, payload, flags, block_hash)
                if sig not in legacy or sig in repair:
                    write_rpc_tx(sink, dims, sig, value, ref, block_hash, stats)
                    item.parser_status = "reparsed" if sig in repair else "parsed"
                    stats[item.parser_status] += 1
                else:
                    # Audit legacy envelope against actual RPC; null positions can be enriched.
                    for name, old in zip(("slot", "time", "position", "outcome", "fee"),
                                         legacy[sig], strict=True):
                        new = getattr(ref, name)
                        if old is not None and new is not None and old != new:
                            item.conflicts.add("legacy_" + name)
                    stats["reused"] += 1
            item = registry[sig]
            item.merge(ref, payload, flags, block_hash)
            sink.put("provenance", source, locator, kind, "transaction", sig, sig, slot, when,
                     index, digest, "first" if item.observations == 1 else "repeat", None)
            stats["occurrences"] += 1
        dims.write(sink)
        for sig, item in sorted(registry.items()):
            status = "conflict" if item.conflicts else "consistent"
            sink.put("observation_coverage", sig, item.observations, *item.flags, status,
                     sorted(item.conflicts), item.parser_status)
    missing = set(legacy) - registry.keys()
    if missing:
        raise ValueError(f"{len(missing)} legacy RPC transactions have no source body")
    refs = pa.table({
        "tx_id": pa.array(list(registry), type=pa.string()),
        "slot": pa.array([r.ref.slot for r in registry.values()], type=pa.uint64()),
        "block_time": pa.array([r.ref.time for r in registry.values()],
                               type=pa.timestamp("us", tz="UTC")),
        "tx_index": pa.array([r.ref.position for r in registry.values()], type=pa.int64()),
        "block_hash": pa.array([r.block_hash for r in registry.values()], type=pa.string()),
        "conflict": pa.array([bool(r.conflicts) for r in registry.values()], type=pa.bool_()),
    })
    stats["unique"] = len(registry)
    stats["conflicts"] = sum(bool(r.conflicts) for r in registry.values())
    stats["repeated"] = sum(r.observations > 1 for r in registry.values())
    print(dict(stats), flush=True)
    return refs, dict(stats)
