from blockchain_anomaly.normalization.decoders import decode, keys_for, outcomes, exact


def test_exact_atoms_reject_fraction_and_binary_float():
    from decimal import Decimal
    import pytest
    assert exact("18446744073709551615") == 2**64 - 1
    assert exact(Decimal("12.000000000")) == 12
    with pytest.raises(ValueError):
        exact(0.5)
    with pytest.raises(ValueError):
        exact(Decimal("0.5"))


def test_alt_key_order_and_flags():
    message = {"accountKeys": ["payer", "program"], "header": {
        "numRequiredSignatures": 1, "numReadonlySignedAccounts": 0,
            "numReadonlyUnsignedAccounts": 1,
    }, "addressTableLookups": [{"accountKey": "table", "writableIndexes": [8],
        "readonlyIndexes": [5]}]}
    keys, status = keys_for(message, {"loadedAddresses": {"writable": ["w"], "readonly": ["r"]}})
    assert status == "resolved"
    assert [(k.address, k.signer, k.writable, k.lookup_index) for k in keys] == [
        ("payer", True, True, None), ("program", False, False, None),
        ("w", False, True, 8), ("r", False, False, 5),
    ]
    assert keys_for(message, {})[1] == "unresolved"


def test_failed_instruction_and_cpi_are_never_settled():
    err = {"InstructionError": [1, "Custom"]}
    assert [outcomes(err, i, False, True) for i in range(3)] == [
        "rolled_back", "attempted", "not_reached",
    ]
    assert outcomes(err, 1, True, True) == "rolled_back"


def test_sol_and_spl_exact_operations():
    from blockchain_anomaly.normalization.decoders import SYSTEM, TOKEN, TOKEN22
    sol = decode(SYSTEM, b"\x02\x00\x00\x00" + (2**64-1).to_bytes(8,"little"), ["a", "b"])
    assert sol.transfers[0].amount == 2**64-1
    spl = decode(TOKEN, b"\x0c" + (25).to_bytes(8,"little") + b"\x06", ["a","mint","b","owner"])
    assert spl.transfers[0].mint == "mint" and spl.transfers[0].decimals == 6
    fee = decode(TOKEN22, bytes([26,1])+(25).to_bytes(8,"little")+bytes([6])+(1).to_bytes(8,
        "little"),
                 ["a","mint","b","owner"])
    assert fee.transfers[0].expected_fee == 1
    assert decode(TOKEN, b"\xff", []).status == "unsupported_opcode"


def test_authority_none_is_removal_and_short_payload_is_malformed():
    from blockchain_anomaly.normalization.decoders import TOKEN
    op = decode(TOKEN, bytes([6, 2, 0]), ["account", "owner"])
    assert op.authorities[0].new_authority is None
    assert op.authorities[0].authority_type == "account_owner"
    assert decode(TOKEN, b"\x0c\x01", []).status == "malformed"


def test_cpi_requires_log_evidence_and_respects_failed_inner_call():
    from blockchain_anomaly.normalization.rpc import cpi_outcomes
    addresses=["outer","inner"]
    message={"instructions":[{"programIdIndex":0}]}
    calls={0:[{"programIdIndex":1,"stackHeight":2}]}
    meta={"err":None,"logMessages":[
        "Program outer invoke [1]", "Program inner invoke [2]",
        "Program inner failed: custom program error: 0x1","Program outer success",
    ]}
    assert cpi_outcomes(message,meta,addresses,calls)=={(0,0):"attempted"}
    assert cpi_outcomes(message,{"err":None},addresses,calls)=={}


def test_unchecked_transfer_metadata_does_not_guess_conflicting_mint():
    from blockchain_anomaly.normalization.rpc import overlay_token_metadata
    specs={"a":{("mint-a",6)},"b":{("mint-b",9)}}
    assert overlay_token_metadata(None,None,"a","b",specs)==(None,None)
    assert overlay_token_metadata("mint-a",None,"a","b",specs)==("mint-a",6)


def test_known_prefix_with_trailing_bytes_keeps_explicit_parse_status():
    from blockchain_anomaly.normalization.decoders import COMPUTE, DEX, SYSTEM, TOKEN, decode
    system = decode(SYSTEM, bytes([2,0,0,0])+bytes([3])+bytes(7)+bytes(8), ["src","dst"])
    assert system.status=="decoded_with_suffix" and system.transfers[0].amount==3
    raydium = decode(DEX["raydium_v4"], bytes([9])+bytes(16)+b"x", ["token","pool"])
    assert raydium.status=="decoded_with_suffix" and raydium.swap.pool=="pool"
    assert decode(COMPUTE,bytes([2])+bytes(8),[]).status=="decoded_with_suffix"
    authority = decode(TOKEN,bytes([6,2,0])+bytes(32),["target","old"])
    assert (authority.status=="decoded_with_suffix"
            and authority.authorities[0].new_authority is None)


def test_nested_success_rolled_back_by_failed_ancestor():
    from blockchain_anomaly.normalization.rpc import cpi_outcomes

    message = {"instructions": [{"programIdIndex": 0}]}
    calls = {0: [{"programIdIndex": 1, "stackHeight": 2},
                 {"programIdIndex": 2, "stackHeight": 3}]}
    addresses = ["outer", "failed", "child"]
    meta = {"err": None, "logMessages": [
        "Program outer invoke [1]", "Program failed invoke [2]",
        "Program child invoke [3]", "Program child success",
        "Program failed failed: custom program error", "Program outer success",
    ]}
    assert cpi_outcomes(message, meta, addresses, calls) == {
        (0, 0): "attempted", (0, 1): "rolled_back",
    }


def test_observation_unknown_position_and_conflict():
    from blockchain_anomaly.normalization.inputs import Observation
    from blockchain_anomaly.normalization.rpc import TransactionRef

    first = TransactionRef(4, 10, None, "success", 3)
    item = Observation(first, b"a", (False,) * 7, None)
    item.merge(first, b"a", (False,) * 7, None)
    item.merge(TransactionRef(4, 10, 2, "success", 3), b"a", (True,) * 7, "hash")
    assert item.ref.position == 2 and item.observations == 2
    assert item.flags == (True,) * 7 and not item.conflicts
    item.merge(TransactionRef(4, 10, 3, "success", 3), b"b", (False,) * 7, None)
    assert item.conflicts == {"position", "payload"}


def test_synthetic_writer_exact_atoms_and_nulls(tmp_path):
    import pyarrow.parquet as pq

    from blockchain_anomaly.normalization.schema import SCHEMA
    from blockchain_anomaly.normalization.writer import ParquetSink

    with ParquetSink(tmp_path, ["balance_changes"], network="synthetic") as sink:
        sink.put("balance_changes", "tx", "sol:0", 0, "a", "native", None,
                 2**64-1, None, None, 9, 9, None, None, None, None,
                 None, None, "synthetic_exact")
    table = pq.read_table(tmp_path / "balance_changes.parquet")
    assert table.schema.equals(SCHEMA["balance_changes"].arrow)
    row = table.to_pylist()[0]
    assert row["pre_atoms"] == 2**64-1 and row["post_atoms"] is None
    assert row["delta_atoms"] is None


def test_payload_hash_ignores_rewards_envelope_but_not_execution():
    from blockchain_anomaly.normalization.inputs import content_hash

    a = {"transaction": {"message": {}}, "meta": {"err": None, "rewards": None}}
    b = {"transaction": {"message": {}}, "meta": {"err": None, "rewards": []}}
    assert content_hash(a) == content_hash(b)
    b["meta"]["err"] = {"InstructionError": [0, "Custom"]}
    assert content_hash(a) != content_hash(b)


def test_rpc_increment_end_to_end(tmp_path):
    import hashlib
    import json
    import sqlite3

    import pyarrow.parquet as pq

    from blockchain_anomaly.normalization.encoding import SYSTEM, base58
    from blockchain_anomaly.normalization.inputs import normalize_rpc

    source = base58(bytes([1]) * 32)
    destination = base58(bytes([2]) * 32)
    signature = base58(bytes([3]) * 64)
    instruction = {"programIdIndex": 2, "accounts": [0, 1],
                   "data": base58(bytes([2, 0, 0, 0]) + (5).to_bytes(8, "little"))}
    message = {"accountKeys": [source, destination, SYSTEM], "instructions": [instruction],
               "header": {"numRequiredSignatures": 1, "numReadonlySignedAccounts": 0,
                          "numReadonlyUnsignedAccounts": 1}}
    tx = {"transaction": {"signatures": [signature], "message": message}, "version": "legacy",
          "meta": {"err": None, "fee": 1, "preBalances": [10, 0, 0],
                   "postBalances": [4, 5, 0], "rewards": None}}
    cache = tmp_path / "rpc.sqlite"
    with sqlite3.connect(cache) as db:
        db.execute("create table responses(request_key,method,params_json,body,sha256)")
        def insert(key, method, params, value):
            body = json.dumps({"result": value}).encode()
            db.execute("insert into responses values (?,?,?,?,?)",
                       (key, method, json.dumps(params), body, hashlib.sha256(body).hexdigest()))
        insert("b", "getBlock", [42, {"transactionDetails": "full"}],
               {"blockTime": 100, "transactions": [tx]})
        direct = tx | {"slot": 42, "blockTime": 100, "meta": tx["meta"] | {"rewards": []}}
        insert("t", "getTransaction", [signature], direct)
    refs, stats = normalize_rpc([cache], tmp_path, tmp_path / "normalized")
    assert stats["unique"] == 1 and stats["occurrences"] == 2 and stats["conflicts"] == 0
    assert refs["tx_index"].to_pylist() == [0]
    transfer = pq.read_table(tmp_path / "normalized/transfers.parquet").to_pylist()[0]
    assert transfer["network"] == "solana-mainnet"
    assert transfer["amount_atoms"] == 5 and transfer["outcome"] == "settled"
    coverage = pq.read_table(tmp_path / "normalized/observation_coverage.parquet").to_pylist()[0]
    assert coverage["observations"] == 2 and coverage["status"] == "consistent"


def test_writer_rejects_missing_required_field(tmp_path):
    import pytest

    from blockchain_anomaly.normalization.writer import ParquetSink

    with pytest.raises(ValueError, match="asset_id: required value missing"):
        with ParquetSink(tmp_path, ["assets"]) as sink:
            sink.put("assets", None, "native", None, 9)
