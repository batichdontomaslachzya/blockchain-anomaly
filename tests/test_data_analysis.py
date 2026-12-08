"""Small independent fixtures for raw observation parsing."""

import io
import struct

import pytest

from blockchain_anomaly.data_analysis.raw import decode_base58, read_episodes, rpc_records


def make_record(positions=(1, 3, 2), signatures=(b"a", b"b", b"c")):
    header = struct.pack("<BBHIIHBBBB", 1, 1, 1, 100, 100, 1, 0, 1, 0, 0)
    keys = b"k" * 128
    amounts = struct.pack("<5d", 1, 2, 3, 4, 5)
    sigs = b"".join(s * 64 for s in signatures)
    ordering = b"".join(struct.pack("<hH", 0, p) for p in positions)
    return header + keys + amounts + sigs + ordering


def test_record_roles_and_order():
    data = make_record()
    episode, legs = next(read_episodes(io.BytesIO(data), "part.bin"))
    assert episode["episode_id"] == "part.bin:0"
    assert episode["length_bytes"] == len(data)
    assert episode["valid_order"]
    assert episode["roles_complete"]
    assert episode["amounts_finite"]
    assert [leg["role"] for leg in legs] == ["front", "back", "victims"]
    assert [leg["position"] for leg in legs] == [1, 3, 2]
    assert legs[1]["signature"] == b"b" * 64


def test_bad_order_and_repeated_signature():
    episode, _ = next(
        read_episodes(io.BytesIO(make_record((3, 1, 2), (b"a", b"a", b"c"))), "p.bin")
    )
    assert not episode["valid_order"]
    assert not episode["unique_legs"]


def test_truncated_record():
    with pytest.raises(ValueError, match="truncated"):
        list(read_episodes(io.BytesIO(make_record()[:-1]), "p.bin"))


def test_base58_preserves_leading_zeroes():
    assert decode_base58("112") == b"\x00\x00\x01"
    with pytest.raises(ValueError):
        decode_base58("0")


def test_rpc_block_positions_and_missing_metadata():
    entry = {
        "transaction": {
            "signatures": ["2"],
            "message": {"accountKeys": ["3"], "instructions": [{}]},
        },
        "meta": {"err": None, "preBalances": [1], "postBalances": [0]},
    }
    result = {"blockTime": 1000, "transactions": [entry, entry | {"meta": None}]}
    rows = list(rpc_records("getBlock", [42], result))
    assert [(r["slot"], r["position"]) for r in rows] == [(42, 0), (42, 1)]
    assert rows[0]["has_accounts"] and rows[0]["has_instructions"]
    assert rows[0]["has_balances"] and rows[0]["success"]
    assert not rows[1]["has_balances"] and rows[1]["success"] is None


def test_rpc_listing_is_not_transaction_observation():
    assert not list(rpc_records("getSignaturesForAddress", ["2"], [{"signature": "2"}]))


def test_loss_is_structural_metadata_not_numeric_label():
    from blockchain_anomaly.data_analysis.raw import loss_metadata

    assert loss_metadata("[('sol', 100), ('asset', 1.5)]") == (True, 2, 0)
    assert loss_metadata("[]") == (True, 0, 0)
    assert loss_metadata("invalid") == (False, None, None)
    assert loss_metadata("[('sol', -1)]") == (True, 1, 1)


def test_coverage_with_empty_denominator():
    from blockchain_anomaly.data_analysis.metrics import coverage_row

    assert coverage_row("a", "t", "field", 4, 1)["present_pct"] == 25.0
    assert coverage_row("a", "t", "field", 4, 1)["missing"] == 3
    assert coverage_row("a", "t", "field", 0, 0)["present_pct"] is None


def test_episode_count_respects_denominator_and_evidence():
    from blockchain_anomaly.data_analysis.metrics import episode_completeness

    duckdb = pytest.importorskip("duckdb")
    with duckdb.connect() as db:
        db.execute("""
            create table raw_episodes as select * from (values
              ('a', 'key-a', 3, true, true, true, true, true),
              ('b', 'key-b', 3, true, true, true, true, true),
              ('c', 'key-c', 0, false, false, true, true, true)
            ) t(episode_id, role_key, legs, roles_complete, valid_order,
                unique_legs, amounts_finite, amounts_nonnegative);
            create table episode_observation as select * from (values
              ('a', 3, 3, 3, 3, 0), ('b', 1, 1, 1, 1, 0)
            ) t(episode_id, observed, ordered, structural, successful, rpc_conflicts);
            create table normalized_episodes as select * from (values
              ('complete'), ('partial'), ('unobserved')
            ) t(coverage_status);
            create table episode_normalized_graph as select * from (values
              ('a', 3, 0), ('b', 1, 0)
            ) t(episode_id, structural, actual_swaps);
        """)
        counts = {r["criterion"]: r["episodes"] for r in episode_completeness(db)}
    assert counts["publisher_records"] == 3
    assert counts["at_least_one_rpc_leg"] == 2
    assert counts["structural_graph_ready"] == 1
    assert counts["all_legs_normalized_graph_ready"] == 1
    assert counts["all_legs_normalized_actual_swap_amounts"] == 0
