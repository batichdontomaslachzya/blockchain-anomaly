"""Controlled fixture and missing observation contracts."""
import pyarrow.parquet as pq
import pytest

from blockchain_anomaly.simulation.configuration import Config
from blockchain_anomaly.simulation.experiment import manifest
from blockchain_anomaly.simulation.scenarios import ScenarioConfig
from blockchain_anomaly.simulation.scenario_experiment import build_corpus, configurations
from blockchain_anomaly.simulation.observations import MASK_FIELDS, make_variants


def test_scenario_replay_and_common_export(tmp_path):
    cfg = ScenarioConfig(Config(seed=101, wallets=20, transactions=120), pairs=1)
    first, second = tmp_path/"a", tmp_path/"b"
    report = build_corpus(cfg, first)
    build_corpus(cfg, second)
    assert manifest(first) == manifest(second)
    assert report["transactions"] == 120
    assert report["scenario_count"] == 9
    assert report["anomaly_transactions"] == 7
    assert report["control_transactions"] == 9
    assert report["validation"]["errors"] == {}
    assert not any(report["reconciliation"].values())
    tx = pq.read_table(first/"full/observed/transactions.parquet").to_pylist()
    assert len({r["tx_id"] for r in tx}) == 120
    assert {r["network"] for r in tx} == {report["network"]}
    assert "scenario_id" not in tx[0]
    assert set(report["family_counts"]) == {"AAT", "ISA", "STMT", "sandwich", "cross_pool"}
    assert report["mask_checks"]


def test_masks_nested_and_nonmutating(tmp_path):
    cfg = ScenarioConfig(Config(seed=102, wallets=15, transactions=120), pairs=1)
    root = tmp_path/"corpus"
    build_corpus(cfg, root, variants=False)
    before = manifest(root/"full")
    out = root/"observations"
    rows = make_variants(root/"full", out, cfg.base.seed)
    assert manifest(root/"full") == before
    for mode in ("events", "fields"):
        previous = set()
        for rate in (10, 25, 50):
            directory = out/f"{mode}-{rate}"
            keys = {r["tx_id"] for r in pq.read_table(
                directory/"metadata/masked_transactions.parquet").to_pylist()}
            assert previous <= keys and len(keys) == 120*rate//100
            previous = keys
            table = pq.read_table(directory/"observed/transactions.parquet")
            assert len(table) == (120-len(keys) if mode == "events" else 120)
            if mode == "fields":
                assert all(table[name].null_count >= len(keys)
                           for name in MASK_FIELDS["transactions"])
    assert len(rows) == 6


def test_invalid_scenario_config():
    with pytest.raises(ValueError):
        ScenarioConfig(Config(seed=101, wallets=15, transactions=10), pairs=10)
    with pytest.raises(ValueError):
        ScenarioConfig(Config(seed=11), pairs=1)



def test_splits_and_reserved_behavior():
    configs = configurations(Config(wallets=15, transactions=120),
                             [101,103,107,109,113,127],1,0.07)
    assert len({c.corpus_id for c in configs}) == 6
    assert [c.split for c in configs] == [
        "training","training","training","validation","testing","held_out"]
    assert configs[-1].behavior not in {c.behavior for c in configs[:-1]}


def test_partial_observations_preserve_unmasked_values(tmp_path):
    cfg = ScenarioConfig(Config(seed=104, wallets=15, transactions=120), pairs=1)
    root = tmp_path/"corpus"
    build_corpus(cfg, root)
    complete = pq.read_table(root/"full/observed/transactions.parquet").to_pylist()
    for mode in ("events","fields"):
        view = root/f"observations/{mode}-25"
        hidden = {r["tx_id"] for r in pq.read_table(
            view/"metadata/masked_transactions.parquet").to_pylist()}
        observed = {r["tx_id"]:r for r in pq.read_table(
            view/"observed/transactions.parquet").to_pylist()}
        for row in complete:
            key=row["tx_id"]
            if mode=="events" and key in hidden:
                assert key not in observed
                continue
            expected=row.copy()
            if key in hidden:
                for name in MASK_FIELDS["transactions"]:
                    expected[name]=None
            assert observed[key]==expected
        coverage=pq.read_table(view/"metadata/scenario_coverage.parquet").to_pylist()
        assert len(coverage)==9
        assert sum(r["masked_transactions"] for r in coverage)<=len(hidden)
        assert any(r["observation_status"]!="complete" for r in coverage)


def test_fixed_normal_cross_pool_example():
    from blockchain_anomaly.simulation.amm import Pool
    from blockchain_anomaly.simulation.ledger import Ledger, Operation

    ledger=Ledger(105,fee=1)
    ledger.wallet("trader",100)
    ledger.asset("x","trader",6)
    ledger.asset("y","trader",6)
    ledger.token("tx","x","trader",10000)
    ledger.token("ty","y","trader",10000)
    ledger.pool(Pool("p","x","y","px","py",30),1000000,2000000)
    ledger.pool(Pool("q","x","y","qx","qy",30),2000000,1000000)
    ledger.seal()
    # Pre-funded, predetermined normal trades; no searching or optimizing.
    r=ledger.execute("trader",[Operation("swap","trader","tx","ty",amount=1000,pool="p")])
    s=ledger.execute("trader",[Operation("swap","trader","ty","tx",amount=1000,pool="q")])
    assert r.success and s.success
    assert ledger.accounts["tx"].balance>10000 and ledger.accounts["ty"].balance>10000
    ledger.check()
