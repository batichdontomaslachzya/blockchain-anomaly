"""Bounded-memory readers for publisher records and Solana RPC observations."""

import ast
import hashlib
import math
import struct
from datetime import date, timedelta

HEADER = struct.Struct("<BBHIIHBBBB")
PROGRAMS = (
    "raydium_v4", "pump_amm", "pump_amm_v2", "raydium_cpmm",
    "raydium_launchpad_cpmm", "raydium_clmm", "orca_whirlpool",
    "meteora_dlmm_v2", "obric_v2", "solfi",
)
TYPES = ("tight", "within_slot_wide", "cross_slot_wide")
ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
DIGITS = {c: i for i, c in enumerate(ALPHABET)}


def decode_base58(value):
    """Decode without stripping zero bytes."""
    if not value:
        raise ValueError("empty base58")
    number = 0
    for char in value:
        if char not in DIGITS:
            raise ValueError("invalid base58")
        number = number * 58 + DIGITS[char]
    return b"\0" * (len(value) - len(value.lstrip("1"))) + number.to_bytes(
        (number.bit_length() + 7) // 8, "big"
    )



def loss_metadata(value):
    """Validate the structure of publisher-reported losses without aggregating units."""
    try:
        entries = ast.literal_eval(value)
    except (ValueError, SyntaxError, TypeError):
        return False, None, None
    if not isinstance(entries, (list, tuple)):
        return False, None, None
    invalid = 0
    for entry in entries:
        valid = (
            isinstance(entry, (list, tuple))
            and len(entry) == 2
            and isinstance(entry[0], str)
            and bool(entry[0])
            and isinstance(entry[1], (int, float))
            and not isinstance(entry[1], bool)
        )
        if valid:
            try:
                valid = math.isfinite(entry[1]) and entry[1] >= 0
            except OverflowError:
                valid = False
        invalid += not valid
    return True, len(entries), invalid

def read_episodes(stream, part):
    """Yield one complete source record, never loading a whole binary part."""
    while header := stream.read(HEADER.size):
        offset = stream.tell() - len(header)
        if len(header) != HEADER.size:
            raise ValueError(f"truncated header: {part}:{offset}")
        nf, nb, nv, fs, bs, day, typ, flags, prog, _ = HEADER.unpack(header)
        n = nf + nb + nv
        keys_size = 128 + (32 if flags & 2 else 0)
        fixed = keys_size + 40
        rest = stream.read(fixed + n * 68)
        if len(rest) != fixed + n * 68:
            raise ValueError(f"truncated record: {part}:{offset}")
        keys = [rest[i:i + 32] for i in range(0, keys_size, 32)]
        amounts = struct.unpack_from("<5d", rest, keys_size)
        signatures = [rest[fixed + i * 64:fixed + (i + 1) * 64] for i in range(n)]
        ordering = [
            (fs + delta, position)
            for delta, position in struct.iter_unpack("<hH", rest[fixed + n * 64:])
        ]
        role_counts = (nf, nb, nv)
        roles = ("front", "back", "victims")
        groups = [ordering[:nf], ordering[nf:nf + nb], ordering[nf + nb:]]
        complete = all(role_counts)
        order = bool(
            complete and max(groups[0]) < min(groups[2])
            and max(groups[2]) < min(groups[1])
            and min(s for s, _ in groups[0]) == fs
            and max(s for s, _ in groups[1]) == bs
            and len(set(ordering)) == n
        )
        episode_id = f"{part}:{offset}"
        # Identity ignores ordering within a role, but preserves role assignment.
        sig_groups = [signatures[:nf], signatures[nf:nf + nb], signatures[nf + nb:]]
        role_key = hashlib.sha256(
            struct.pack("<BBH", nf, nb, nv)
            + b"".join(sig for group in sig_groups for sig in sorted(group))
        ).digest()
        episode = {
            "episode_id": episode_id, "part": part, "offset_bytes": offset,
            "length_bytes": len(header) + len(rest),
            "event_date": date(2023, 1, 1) + timedelta(days=day),
            "category": TYPES[typ] if typ < len(TYPES) else "unknown",
            "program": PROGRAMS[prog] if prog < len(PROGRAMS) else "unknown",
            "bot": keys[0], "pool": keys[1], "mint_in": keys[2], "mint_out": keys[3],
            "bot_back": keys[4] if flags & 2 else keys[0],
            "roles_complete": bool(complete), "valid_order": order,
            "unique_legs": len(set(signatures)) == n,
            "amounts_finite": all(map(math.isfinite, amounts)),
            "amounts_nonnegative": all(x >= 0 for x in amounts[:4]),
            "legs": n, "role_key": role_key,
            "record_hash": hashlib.sha256(header + rest).digest(),
        }
        legs = []
        cursor = 0
        for role, count in zip(roles, role_counts, strict=True):
            for index in range(count):
                slot, position = ordering[cursor]
                legs.append({
                    "episode_id": episode_id, "role": role, "role_index": index,
                    "signature": signatures[cursor], "slot": slot, "position": position,
                })
                cursor += 1
        yield episode, legs


def rpc_records(method, params, result):
    """Extract actual transaction bodies, not signature-listing evidence."""
    if not isinstance(result, dict):
        return
    if method == "getBlock":
        entries = enumerate(result.get("transactions") or [])
        slot = params[0]
    elif method == "getTransaction":
        entries = [(result.get("transactionIndex"), result)]
        slot = result.get("slot")
    else:
        return
    for position, entry in entries:
        transaction = entry.get("transaction")
        if not isinstance(transaction, dict):
            continue
        signatures = transaction.get("signatures") or []
        message = transaction.get("message") or {}
        meta = entry.get("meta")
        has_meta = isinstance(meta, dict)
        meta = meta if has_meta else {}
        try:
            signature = decode_base58(signatures[0]) if signatures else b""
        except (ValueError, TypeError):
            signature = b""
        yield {
            "signature": signature, "slot": slot, "position": position,
            "block_time": result.get("blockTime"),
            "has_accounts": bool(message.get("accountKeys")),
            "has_instructions": bool(message.get("instructions")),
            "has_meta": has_meta,
            "has_balances": (
                isinstance(meta.get("preBalances"), list)
                and isinstance(meta.get("postBalances"), list)
            ),
            "has_inner": isinstance(meta.get("innerInstructions"), list),
            "has_token_balances": (
                isinstance(meta.get("preTokenBalances"), list)
                and isinstance(meta.get("postTokenBalances"), list)
            ),
            "has_logs": isinstance(meta.get("logMessages"), list),
            "success": meta.get("err") is None if has_meta and "err" in meta else None,
        }
