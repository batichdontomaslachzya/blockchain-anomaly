"""Audit observational identifiability in isolated, fictional counterfactual worlds."""

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import pandas as pd

from ..models.data import file_hash
from ..simulation_audit.experiment import (
    TABLES, digest, groups, observed_profile, read, signer_history,
)
from .calibration import calibrated_source, calibration, load_observations
from .configuration import Config
from .experiment import manifest
from .export import json_file, run as export
from .scenarios import ControlledSource, Definition, FAMILIES, ScenarioConfig

FAMILIES_TO_AUDIT = ("AAT", "ISA", "STMT")
SEEDS = (1301, 1601, 1901)
LEVELS = ("event_shape", "event_amounts", "event_balances", "timing_history",
          "causal_prefix")
FLAGS = ("authority_change", "payment", "invoke_payment", "multi_payment")


def frozen_profiles(root):
    """Reuse the previous train-only calibration, not real evaluation objects."""
    path = root / "results/simulation_calibration/validation.json"
    baseline = json.loads(path.read_text(encoding="utf-8"))
    hashes = baseline["input_sha256"]
    for name, expected in hashes.items():
        if file_hash(root / name) != expected:
            raise ValueError(f"Calibration input changed: {name}")
    split = pd.read_parquet(root / "results/feature_analysis/splits.parquet")
    ids = split.loc[split.analysis_split.eq("train") & split.label.eq(0), "tx_id"]
    tables = load_observations(root / "data/processed/research", ids)
    if set(tables["transactions"].tx_id) != set(ids):
        raise ValueError("Incomplete frozen calibration cohort")
    profiles, coverage = calibration(tables)
    if len(profiles) != baseline["complete_profiles"] or coverage != baseline["mapped_operations"]:
        raise ValueError("Calibration differs from the frozen baseline")
    return profiles, hashes


class IsolatedSource:
    """One neutral fixture after an independent calibrated history; no intent input."""

    def __init__(self, cfg, family, variant, profiles, background):
        if family not in FAMILIES_TO_AUDIT or variant not in range(4):
            raise ValueError("Unknown observation fixture")
        if cfg.transactions != background + FAMILIES[family]:
            raise ValueError("Incorrect world budget")
        self.cfg = cfg
        self.family = family
        self.variant = variant
        self.profiles = profiles
        self.background = background
        self.fixture_ids = []

    def __call__(self, cfg, ledger, wallets, tokens):
        if cfg != self.cfg or self.fixture_ids:
            raise ValueError("Single-use isolated source")
        ordinary = calibrated_source(self.profiles)
        yield from ordinary(replace(cfg, transactions=self.background), ledger, wallets, tokens)
        neutral = Definition(self.family, "unspecified", self.variant)
        fixture = ControlledSource(ScenarioConfig(cfg, pairs=1))
        for receipt in fixture.fixture(neutral, ledger, wallets, tokens,
                                       Random(cfg.seed + 394127)):
            self.fixture_ids.append(receipt.id)
            yield receipt


def read_world(directory):
    frames = {name: read(directory / "observed" / f"{name}.parquet") for name in TABLES}
    data = {name: groups(frame, name) for name, frame in frames.items()}
    ordered = frames["transactions"].sort_values(["slot", "tx_index"], kind="stable")
    if ordered.tx_id.duplicated().any() or ordered[["slot", "tx_index"]].duplicated().any():
        raise ValueError("Ambiguous observation order")
    history = signer_history(ordered, frames["transaction_accounts"])
    return ordered.tx_id.tolist(), data, history


def behavior(txs, data):
    """Non-exclusive, label-independent facts about settled observations."""
    flags = dict.fromkeys(FLAGS, False)
    for tx in txs:
        instructions = {r["instruction_id"]: r["operation"]
                        for r in data["instructions"].get(tx, [])
                        if r["outcome"] == "settled"}
        payments = [r for r in data["transfers"].get(tx, [])
                    if r["outcome"] == "settled"
                    and instructions.get(r["instruction_id"]) in
                    ("native_transfer", "token_transfer")]
        flags["authority_change"] |= any(
            r["outcome"] == "settled" for r in data["authority_changes"].get(tx, []))
        flags["payment"] |= bool(payments)
        flags["invoke_payment"] |= bool(payments) and "invoke" in instructions.values()
        flags["multi_payment"] |= len(payments) > 1
    return flags


def representations(txs, prefix, data, history):
    """Use only the supplied chronological prefix through the observation cutoff."""
    if not txs or list(prefix[-len(txs):]) != list(txs):
        raise ValueError("Observation window must end at the cutoff")
    if len(set(prefix)) != len(prefix):
        raise ValueError("Duplicate observations")
    positions = [(int(data["transactions"][tx][0]["slot"]),
                  int(data["transactions"][tx][0]["tx_index"])) for tx in prefix]
    if positions != sorted(set(positions)):
        raise ValueError("Noncausal observation order")
    times = [data["transactions"][tx][0]["block_time"] for tx in prefix]
    relative = [(slot - positions[0][0], pos,
                 int((time - times[0]).total_seconds() * 1_000_000))
                for (slot, pos), time in zip(positions, times, strict=True)]
    local = relative[-len(txs):]
    timing = [(slot - local[0][0], time - local[0][2], history[tx])
              for tx, (slot, _, time) in zip(txs, local, strict=True)]
    return dict(
        event_shape=observed_profile(txs, data),
        event_amounts=observed_profile(txs, data, money=True),
        event_balances=observed_profile(txs, data, money=True, balances=True),
        timing_history=digest(timing),
        causal_prefix=digest([observed_profile(prefix, data, money=True, balances=True),
                              relative]),
    )


def inspect_world(directory, fixture_ids, world):
    ordered, data, history = read_world(directory)
    if ordered[-len(fixture_ids):] != fixture_ids:
        raise ValueError("Fixture boundary does not match persisted observations")
    rows = []
    first = len(ordered) - len(fixture_ids)
    # Membership is an evaluation join only; it is never passed to behavior().
    for i, tx in enumerate(ordered):
        if i < first:
            rows.append(dict(world=world, unit="background", ordinal=i,
                             **behavior([tx], data)))
        else:
            rows.append(dict(world=world, unit="transaction", ordinal=i-first,
                             **behavior([tx], data),
                             **representations([tx], ordered[:i+1], data, history)))
    rows.append(dict(world=world, unit="episode", ordinal=0,
                     **behavior(fixture_ids, data),
                     **representations(fixture_ids, ordered, data, history)))
    return rows


def collisions(observations, hypotheses):
    """Count collisions on hypothetical assignments, never verified attack labels."""
    observed = observations.loc[observations.unit.ne("background")]
    # Pair hypotheses are deliberately linked to the same observed world.
    joined = observed.merge(hypotheses[["world", "intent_hypothesis"]], on="world",
                            validate="many_to_many")
    rows = []
    for (unit, family), part in joined.groupby(["unit", "family"]):
        for level in LEVELS:
            counts = part.groupby([level, "intent_hypothesis"]).size().unstack(fill_value=0)
            counts = counts.reindex(columns=["benign", "adverse"], fill_value=0)
            mixed = counts.benign.gt(0) & counts.adverse.gt(0)
            rows.append(dict(unit=unit, family=family, level=level,
                             hypothetical_assignments=len(part), distinct=len(counts),
                             mixed_profiles=int(mixed.sum()),
                             cross_intent_pairs=int((counts.benign * counts.adverse).sum()),
                             minimum_conflicts=int(counts.min(axis=1).sum())))
    return rows


def independent_overlap(observations):
    """Compare separately simulated worlds without assigning intent to them."""
    rows = []
    for unit, part in observations.loc[observations.unit.ne("background")].groupby("unit"):
        part = part.copy()
        part["behavior_flags"] = part[list(FLAGS)].apply(
            lambda row: digest([bool(value) for value in row]), axis=1)
        for level in (*LEVELS, "behavior_flags"):
            counts = part.groupby([level, "family"]).size().unstack(fill_value=0)
            for i, left in enumerate(FAMILIES_TO_AUDIT):
                for right in FAMILIES_TO_AUDIT[i+1:]:
                    a, b = counts.get(left, pd.Series(0, index=counts.index)), counts.get(
                        right, pd.Series(0, index=counts.index))
                    rows.append(dict(unit=unit, level=level, first=left, second=right,
                                     shared_profiles=int((a.gt(0) & b.gt(0)).sum()),
                                     cross_family_pairs=int((a*b).sum())))
    return rows


def build_world(cfg, family, variant, profiles, background, directory):
    source = IsolatedSource(cfg, family, variant, profiles, background)
    result = export(cfg, directory, receipt_source=source)
    if result["validation"]["errors"] or any(result["reconciliation"].values()):
        raise AssertionError("Invalid isolated world")
    if len(source.fixture_ids) != FAMILIES[family]:
        raise AssertionError("Incomplete fixture")
    return result, source.fixture_ids


def run(root, out, seeds=SEEDS, background=32):
    root, out = Path(root), Path(out)
    # Do not permit overwriting any frozen artifacts.
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    if len(set(seeds)) != len(seeds) or not seeds or background < 17:
        raise ValueError("Invalid pilot configuration")
    profiles, hashes = frozen_profiles(root)
    audit = root / "results/simulation_audit/validation.json"
    audit_hash = file_hash(audit)
    out.mkdir(parents=True, exist_ok=True)
    records, hypotheses, worlds, checks = [], [], [], []
    for seed in seeds:
        for index, family in enumerate(FAMILIES_TO_AUDIT):
            for variant in range(4):
                # Independent worlds and histories; the two intentions never get distinct seeds.
                world_seed = seed * 100 + index * 10 + variant
                cfg = replace(Config(), seed=world_seed,
                              transactions=background + FAMILIES[family])
                world = f"world-{world_seed}"
                directory = out / "corpora" / world
                result, ids = build_world(cfg, family, variant, profiles, background, directory)
                rows = inspect_world(directory, ids, world)
                for row in rows:
                    row.update(seed=seed, family=family if row["unit"] != "background"
                               else "background")
                records.extend(rows)
                world_manifest = manifest(directory)
                worlds.append(dict(world=world, seed=seed, world_seed=world_seed,
                                   family=family, variant=variant, fixture_tx_ids=ids,
                                   background=background, status=result["status"],
                                   observation_evidence="persisted_synthetic_execution",
                                   intent_evidence="unavailable",
                                   detection_category="intent_unidentifiable",
                                   reconciliation=result["reconciliation"],
                                   sha256=world_manifest))
                for intent in ("benign", "adverse"):
                    hypotheses.append(dict(world=world, family=family,
                                           intent_hypothesis=intent,
                                           intent_evidence="unavailable",
                                           annotation_confidence="hypothetical_only",
                                           supervised_target=None,
                                           detection_category="intent_unidentifiable"))
                if index == 0 and variant == 0:
                    with TemporaryDirectory(dir=out, prefix="replay-") as temp:
                        _, replay_ids = build_world(
                            cfg, family, variant, profiles, background, Path(temp))
                        if replay_ids != ids or manifest(Path(temp)) != world_manifest:
                            raise AssertionError("Isolated world replay differs")
                        checks.append(dict(seed=seed, identical_files=len(world_manifest)))
        print("completed seed", seed, flush=True)
    observations = pd.DataFrame(records)
    annotations = pd.DataFrame(hypotheses)
    collision_table = pd.DataFrame(collisions(observations, annotations))
    if not (collision_table.minimum_conflicts * 2 ==
            collision_table.hypothetical_assignments).all():
        raise AssertionError("Counterfactual collision contract failed")
    summary = observations.groupby(["unit", "family"])[list(FLAGS)].agg(["sum", "count"])
    summary.columns = ["_".join(c) for c in summary.columns]
    observations.to_csv(out / "observed_profiles.csv", index=False)
    annotations.to_csv(out / "intent_hypotheses.csv", index=False)
    collision_table.to_csv(out / "collisions.csv", index=False)
    pd.DataFrame(independent_overlap(observations)).to_csv(
        out / "independent_overlap.csv", index=False)
    summary.to_csv(out / "behavior_summary.csv")
    json_file(out / "worlds.json", worlds)
    for name, expected in hashes.items():
        if file_hash(root / name) != expected:
            raise AssertionError(f"Frozen input changed: {name}")
    if file_hash(audit) != audit_hash:
        raise AssertionError("Frozen audit changed")
    json_file(out / "validation.json", dict(
        seeds=list(seeds), independent_worlds=len(worlds), hypotheses=len(annotations),
        background_transactions=int(observations.unit.eq("background").sum()),
        fixture_transactions=int(observations.unit.eq("transaction").sum()),
        collision_rows=len(collision_table), replays=checks, input_sha256=hashes,
        audit_sha256=audit_hash, supervised_attack_labels=0,
        scope="synthetic isolated worlds; frozen real train only for background calibration",
        limitations=["Two hypotheses share one observation, not independent samples.",
                     "Collisions establish a constructed identifiability limit, not prevalence.",
                     "Episode boundaries are evaluation metadata, not detector inputs.",
                     "Causal prefix covers the available simulated history, not hidden state.",
                     "Opaque program semantics and off-chain evidence are unavailable."]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/scenario_validation"))
    args = parser.parse_args()
    run(args.root, args.output)


if __name__ == "__main__":
    main()
