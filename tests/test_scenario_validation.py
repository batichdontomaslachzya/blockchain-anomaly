"""Regression tests for causal observation and hypothetical intent separation."""

from dataclasses import replace

import pandas as pd
import pytest

from blockchain_anomaly.simulation.calibration import Instruction, Profile
from blockchain_anomaly.simulation.configuration import Config
from blockchain_anomaly.simulation.experiment import manifest
from blockchain_anomaly.simulation.scenario_validation import (
    LEVELS, build_world, collisions, inspect_world, read_world, representations,
)


def profiles():
    return [Profile(8, 4, 1, 7500, 0, False,
                    (Instruction("native_transfer", "sim-opaque-0", 3),
                     Instruction("invoke", "sim-opaque-1", 3)))]


@pytest.mark.parametrize("family, count", [("AAT", 2), ("ISA", 1), ("STMT", 1)])
def test_isolated_observations_and_intent_collisions(tmp_path, family, count):
    cfg = replace(Config(wallets=16), seed=71301, transactions=17+count)
    directory = tmp_path / "world"
    result, ids = build_world(cfg, family, 0, profiles(), 17, directory)
    assert len(ids) == count
    assert not any(result["reconciliation"].values())
    rows = inspect_world(directory, ids, "world")
    assert len(rows) == 17+count+1
    episode = rows[-1]
    expected_flag = {"AAT": "authority_change", "ISA": "invoke_payment",
                     "STMT": "multi_payment"}[family]
    assert episode[expected_flag]
    # The fixture boundary and family are evaluation metadata only.
    for row in rows:
        row["family"] = family
    obs = pd.DataFrame(rows)
    hypotheses = pd.DataFrame([
        {"world": "world", "intent_hypothesis": "benign"},
        {"world": "world", "intent_hypothesis": "adverse"},
    ])
    report = pd.DataFrame(collisions(obs, hypotheses))
    assert set(report.level) == set(LEVELS)
    assert (report.minimum_conflicts * 2 == report.hypothetical_assignments).all()
    assert set(report.loc[report.unit.eq("episode"), "mixed_profiles"]) == {1}
    ordered, data, history = read_world(directory)
    cutoff = len(ordered)-count
    before = representations([ordered[cutoff]], ordered[:cutoff+1], data, history)
    # Mutating a later observation cannot change any earlier representation.
    if cutoff+1 < len(ordered):
        data["transactions"][ordered[cutoff+1]][0]["fee_atoms"] = 123456789
        assert before == representations(
            [ordered[cutoff]], ordered[:cutoff+1], data, history)
    with pytest.raises(ValueError):
        representations([ordered[cutoff]], ordered[:cutoff], data, history)
    with pytest.raises(ValueError):
        representations([ordered[cutoff]], ordered[:cutoff+1][::-1], data, history)


def test_same_seed_replays_without_intent(tmp_path):
    cfg = Config(seed=71302, wallets=16, transactions=18)
    first, second = tmp_path/"first", tmp_path/"second"
    _, a = build_world(cfg, "ISA", 3, profiles(), 17, first)
    _, b = build_world(cfg, "ISA", 3, profiles(), 17, second)
    assert a == b and manifest(first) == manifest(second)
