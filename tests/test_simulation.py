"""Public ledger, AMM and persisted simulation contracts."""
import hashlib

import duckdb
import pytest

from blockchain_anomaly.simulation.amm import quote
from blockchain_anomaly.simulation.configuration import Config
from blockchain_anomaly.simulation.ledger import Ledger, Operation
from blockchain_anomaly.simulation.activity import initialize, generate
from blockchain_anomaly.simulation.export import run


def fixture():
    ledger = Ledger(7, fee=2)
    for name in ("alice", "bob"):
        ledger.wallet(name, 100)
    ledger.asset("mint", "alice", 6)
    ledger.token("a", "mint", "alice", 40)
    ledger.token("b", "mint", "bob", 10)
    ledger.seal()
    return ledger


def test_native_fee_and_rollback():
    ledger = fixture()
    r = ledger.execute("alice", [
        Operation("native_transfer", "alice", "alice", "bob", amount=10),
        Operation("native_transfer", "alice", "alice", "bob", amount=1000),
        Operation("native_transfer", "alice", "alice", "bob", amount=1),
    ])
    assert not r.success
    assert r.outcomes == ["rolled_back", "attempted", "not_reached"]
    assert ledger.accounts["alice"].balance == 98
    assert ledger.accounts["bob"].balance == 100
    assert ledger.accounts[ledger.treasury].balance == 2
    assert r.before["alice"].balance == 100 and r.after["alice"].balance == 98
    ledger.check()


def test_mint_burn_delegate_and_owner():
    ledger = fixture()
    assert ledger.execute("alice", [Operation("mint", "alice", dest="a",
                                             mint="mint", amount=5)]).success
    assert ledger.execute("alice", [Operation("burn", "alice", source="a",
                                             mint="mint", amount=3)]).success
    assert ledger.supply["mint"] == 52
    assert not ledger.execute("bob", [Operation("mint", "bob", dest="b",
                                               mint="mint", amount=5)]).success
    assert ledger.execute("alice", [Operation("approve", "alice", source="a",
                                             dest="bob", amount=4)]).success
    assert ledger.execute("bob", [Operation("token_transfer", "bob", "a", "b",
                                            amount=3)]).success
    assert ledger.accounts["a"].allowance == 1
    assert not ledger.execute("bob", [Operation("token_transfer", "bob", "a", "b",
                                                amount=2)]).success
    assert ledger.execute("alice", [Operation("revoke", "alice", source="a")]).success
    assert ledger.execute("alice", [Operation("set_owner", "alice", "a", "bob")]).success
    assert not ledger.execute("alice", [Operation("burn", "alice", source="a",
                                                 mint="mint", amount=1)]).success
    ledger.check()


def test_creation_and_supply_rollback():
    ledger = fixture()
    r = ledger.execute("alice", [
        Operation("create_token", "alice", dest="new", mint="mint"),
        Operation("mint", "alice", dest="new", mint="mint", amount=7),
        Operation("burn", "alice", source="new", mint="mint", amount=8),
    ])
    assert not r.success and "new" not in ledger.accounts
    assert ledger.supply["mint"] == 50
    ledger.check()


def test_amm_quote_rounding_and_slippage():
    assert quote(1000, 1000, 100, 30) == (90, 1)
    assert quote(1000, 1000, 1, 30) == (0, 1)
    cfg = Config(seed=9, wallets=12, transactions=20)
    ledger, wallets, tokens = initialize(cfg)
    pool = next(iter(ledger.pools.values()))
    actor = wallets[0]
    a, b = tokens[actor, pool.mint_a], tokens[actor, pool.mint_b]
    x, y = ledger.accounts[pool.vault_a].balance, ledger.accounts[pool.vault_b].balance
    expected, fee = quote(x, y, 1000, pool.fee_bps)
    r = ledger.execute(actor, [Operation("swap", actor, a, b, amount=1000,
                                        pool=pool.id, minimum=expected+1)])
    assert not r.success
    assert (ledger.accounts[pool.vault_a].balance,
            ledger.accounts[pool.vault_b].balance) == (x, y)
    r = ledger.execute(actor, [Operation("swap", actor, a, b, amount=1000,
                                        pool=pool.id, minimum=expected)])
    assert r.success
    assert r.effects[0].swap["actual_out_atoms"] == expected
    assert r.effects[0].swap["fee_atoms"] == fee
    assert ledger.accounts[pool.vault_a].balance == x+1000
    assert ledger.accounts[pool.vault_b].balance == y-expected
    ledger.check()


def test_reproducibility_and_schema(tmp_path):
    cfg = Config(seed=19, wallets=15, transactions=120)
    first, second = tmp_path/"a", tmp_path/"b"
    report = run(cfg, first)
    run(cfg, second)
    assert report["validation"]["errors"] == {}
    assert report["transactions"] == 120
    files = sorted(first.rglob("*.parquet"))
    assert len(files) == 12
    for p in files:
        assert hashlib.sha256(p.read_bytes()).digest() == hashlib.sha256(
            (second/p.relative_to(first)).read_bytes()).digest()
    with duckdb.connect() as db:
        path = str(first/"observed/transactions.parquet")
        assert db.execute("select count(distinct tx_id) from read_parquet(?)",
                          [path]).fetchone()[0] == 120
        assert db.execute("select count(*) from (select slot,tx_index from read_parquet(?) "
                          "group by 1,2 having count(*)>1)", [path]).fetchone()[0] == 0
    with pytest.raises(FileExistsError):
        run(cfg, first)


def test_activity_deterministic():
    cfg = Config(seed=3, wallets=15, transactions=100)
    a, w, t = initialize(cfg)
    b, v, u = initialize(cfg)
    ra, rb = list(generate(cfg, a, w, t)), list(generate(cfg, b, v, u))
    assert ra == rb
    assert all((x.slot, x.position) < (y.slot, y.position) and x.time <= y.time
               for x, y in zip(ra, ra[1:]))
    a.check()
    b.check()



def test_overflow_is_rejected_without_state_corruption():
    ledger = Ledger(7, fee=2)
    ledger.wallet("alice", 100)
    ledger.wallet("bob", 10**38-1)
    ledger.asset("mint", "alice", 6)
    ledger.token("a", "mint", "alice", 10**38-1)
    ledger.seal()
    r = ledger.execute("alice", [
        Operation("native_transfer", "alice", "alice", "bob", amount=1),
    ])
    assert not r.success and ledger.accounts["bob"].balance == 10**38-1
    assert ledger.accounts["alice"].balance == 98
    r = ledger.execute("alice", [Operation("mint", "alice", dest="a",
                                         mint="mint", amount=1)])
    assert not r.success and ledger.supply["mint"] == 10**38-1
    assert ledger.accounts["a"].balance == 10**38-1
    ledger.check()


def test_signature_fee_and_atomic_success():
    ledger = fixture()
    r = ledger.execute("alice", [
        Operation("native_transfer", "bob", "bob", "alice", amount=5),
    ])
    assert not r.success and r.error == "missing_signature"
    assert ledger.accounts["bob"].balance == 100
    r = ledger.execute("alice", [
        Operation("create_token", "alice", dest="new", mint="mint"),
        Operation("mint", "alice", dest="new", mint="mint", amount=7),
        Operation("token_transfer", "alice", "new", "b", amount=2),
    ])
    assert r.success
    assert ledger.accounts["new"].balance == 5
    assert ledger.accounts["b"].balance == 12
    assert ledger.supply["mint"] == 57
    ledger.check()
    ledger = Ledger(8, fee=2)
    ledger.wallet("poor", 1)
    ledger.wallet("other", 100)
    ledger.seal()
    r = ledger.execute("poor", [
        Operation("native_transfer", "poor", "poor", "other", amount=1),
    ])
    assert not r.success and r.fee == 0 and r.outcomes == ["not_reached"]
    assert ledger.accounts["poor"].balance == 1
    ledger.check()


def test_swap_then_rollback_and_zero_output():
    cfg = Config(seed=12, wallets=12, transactions=20)
    ledger, wallets, tokens = initialize(cfg)
    pool = next(iter(ledger.pools.values()))
    actor = wallets[0]
    a, b = tokens[actor, pool.mint_a], tokens[actor, pool.mint_b]
    keys = [a, b, pool.vault_a, pool.vault_b]
    before = ledger.snapshot(keys)
    r = ledger.execute(actor, [
        Operation("swap", actor, a, b, amount=1000, pool=pool.id),
        Operation("native_transfer", actor, actor, wallets[1], amount=10**30),
    ])
    assert not r.success and r.outcomes == ["rolled_back", "attempted"]
    assert before == ledger.snapshot(keys)
    r = ledger.execute(actor, [Operation("swap", actor, a, b, amount=1, pool=pool.id)])
    assert not r.success and r.error == "insufficient_liquidity"
    assert before == ledger.snapshot(keys)
    ledger.check()


def test_independent_namespaces_and_invalid_input():
    a, b = fixture(), Ledger(8)
    assert a.network != b.network
    assert a.id("transaction", 0) != b.id("transaction", 0)
    before = a.snapshot(a.accounts)
    with pytest.raises(ValueError):
        a.execute("alice", [Operation("native_transfer", "alice", "alice", "bob", amount=-1)])
    assert a.snapshot(a.accounts) == before and a.sequence == 0



def test_zero_supply_and_creation():
    ledger = Ledger(7, fee=1)
    ledger.wallet("alice", 100)
    ledger.asset("mint", "alice", 6)
    ledger.seal()
    r = ledger.execute("alice", [
        Operation("create_token", "alice", dest="new", mint="mint"),
        Operation("mint", "alice", dest="new", mint="mint", amount=10),
        Operation("burn", "alice", source="new", mint="mint", amount=10),
    ])
    assert r.success and ledger.supply["mint"] == 0
    assert ledger.accounts["new"].balance == 0
    ledger.check()


def test_validator_detects_tampered_swap(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from blockchain_anomaly.normalization.merge import attach
    from blockchain_anomaly.normalization.validation import validate

    cfg = Config(seed=40, wallets=12, transactions=20, failure_rate=0,
                 operation_weights=(0, 1, 0, 0, 0, 0, 0, 0))
    directory = tmp_path/"data"
    report = run(cfg, directory)
    assert report["reconciliation"]["amm_execution_replay"] == 0
    assert report["swap_count"] == 20
    # The real-data policy must still reject non-null actual amounts.
    with duckdb.connect() as db:
        attach(db, directory/"metadata", "real_")
        _, validation = validate(db, directory/"observed", "independent", "real_")
        assert validation["errors"]["unverified_actual_swaps"] == 20
    path = directory/"observed/swaps.parquet"
    table = pq.read_table(path)
    column = table["actual_out_atoms"].to_pylist()
    column[0] += 1
    index = table.schema.get_field_index("actual_out_atoms")
    changed = table.set_column(index, table.schema.field(index),
                               pa.array(column, type=table.schema.field(index).type))
    pq.write_table(changed, path)
    with duckdb.connect() as db:
        attach(db, directory/"metadata", "sim_")
        _, validation = validate(db, directory/"observed", "synthetic", "sim_")
        assert validation["errors"]["synthetic_actual_swaps"] == 1
