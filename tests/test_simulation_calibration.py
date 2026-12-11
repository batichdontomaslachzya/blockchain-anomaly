"""Calibration contracts and compatibility with ordinary ledger execution."""
from random import Random

import pytest

from blockchain_anomaly.simulation.activity import initialize
from blockchain_anomaly.simulation.calibration import (
    Instruction, Profile, blocks, calibrated_source, load_observations, summarize,
)
from blockchain_anomaly.simulation.configuration import Config
from blockchain_anomaly.simulation.experiment import manifest
from blockchain_anomaly.simulation.export import run
from blockchain_anomaly.simulation.ledger import Operation


def test_fee_override_and_opaque_read_only():
    cfg = Config(seed=4, wallets=8, transactions=2)
    ledger, wallets, _ = initialize(cfg)
    payer, peer = wallets[:2]
    before = ledger.accounts[peer].balance
    r = ledger.execute(payer, [Operation("invoke", payer, program="sim-opaque-0",
                                        read_accounts=(peer,))], fee_atoms=1234)
    assert r.success and r.fee == 1234
    assert ledger.accounts[peer].balance == before
    assert r.before[payer].balance-r.after[payer].balance == 1234
    assert r.effects[0].operands == (payer,"sim-opaque-0",peer)
    assert ledger.accounts[ledger.treasury].balance == 1234
    r = ledger.execute(payer,[Operation("native_transfer",payer,payer,peer,
                                         amount=10**30)],fee_atoms=3456)
    assert not r.success and r.fee == 3456
    assert ledger.accounts[peer].balance == before
    assert ledger.accounts[ledger.treasury].balance == 4690
    assert ledger.fee == cfg.fee
    ledger.check()
    with pytest.raises(ValueError):
        ledger.execute(payer,[Operation("invoke",payer)],fee_atoms=-1)
    with pytest.raises(ValueError):
        ledger.execute(payer,[Operation("native_transfer",payer,payer,peer,
                                       program="sim-opaque-1")])
    with pytest.raises(ValueError):
        ledger.execute(payer,[Operation("invoke",payer,program=peer)])


def test_calibrated_source_replays_and_exports_missing_measurements(tmp_path):
    cfg = Config(seed=5,wallets=10,transactions=12)
    profiles = [
        Profile(9,4,1,7500,0,False,(Instruction("token_transfer","sim-opaque-0",3),
                                     Instruction("invoke","sim-opaque-1",4))),
        Profile(12,5,2,20000,2,True,(Instruction("native_transfer","sim-opaque-2",2),
                                     Instruction("invoke","sim-opaque-3",5))),
    ]
    first,second = tmp_path/"first",tmp_path/"second"
    for path in (first,second):
        result=run(cfg,path,receipt_source=calibrated_source(profiles))
        assert result["status"]=={"success":cfg.transactions}
        assert not any(result["reconciliation"].values())
    assert manifest(first)==manifest(second)
    tables=load_observations(first/"observed")
    tx=tables["transactions"]
    inst=tables["instructions"]
    assert set(tx.fee_atoms).issubset({7500,20000})
    assert tx.compute_units.isna().all() and tx.cost_units.isna().all()
    assert tx.log_messages.isna().all()
    opaque=inst.loc[inst.program_id.str.startswith("sim-opaque-")]
    assert len(opaque)==cfg.transactions
    assert opaque.operation.eq("invoke").all() and opaque.parse_status.eq("opaque").all()
    assert inst.raw_data.isna().all()
    summary=summarize(tables)
    assert summary.instructions.eq(2).all() and summary.programs.eq(2).all()
    assert summary.slot_gap.dropna().isin([0,2]).all()


def test_blocks_reproducible_and_contiguous():
    profiles=list(range(20))
    a=list(blocks(profiles,Random(9),23,block_size=5))
    b=list(blocks(profiles,Random(9),23,block_size=5))
    assert a==b and len(a)==23
    assert all(v in profiles for v in a)

    class Starts:
        def __init__(self):
            self.values = iter([3,18,1])

        def randrange(self, size):
            return next(self.values)

    assert list(blocks(profiles,Starts(),10,block_size=5)) == [3,4,5,6,7,18,19,1,2,3]
