"""Reuse frozen transaction and episode-candidate data without rebuilding features."""
import json

import pandas as pd

from ..models.data import file_hash
from ..sandwich.windows import SETS


def sandwich_domains(root, fingerprint):
    directory = root / "results/sandwich"
    files = ["synthetic_features.parquet", "real_features.parquet", "real_matches.csv",
             "validation.json", "candidates.parquet"]
    for name in files:
        path = directory / name
        fingerprint[path.relative_to(root).as_posix()] = file_hash(path)
    manifest = json.loads((directory / "validation.json").read_text(encoding="utf-8"))
    for name, digest in manifest["input_sha256"].items():
        if file_hash(root / name) != digest:
            raise ValueError(f"Sandwich upstream changed: {name}")
        fingerprint[name] = digest
    if {k: list(v) for k, v in SETS.items()} != manifest["feature_sets"]:
        raise ValueError("Sandwich feature-set mismatch")
    synthetic = pd.read_parquet(directory / "synthetic_features.parquet").dropna(subset=["label"])
    synthetic = synthetic.set_index(["corpus", "candidate"], verify_integrity=True)
    splits = {}
    for name in ("train", "validation", "test", "held_out"):
        part = synthetic[synthetic.split.eq(name)]
        y = part.label.astype(int)
        if set(y.unique()) != {0, 1}:
            raise ValueError(f"Missing sandwich class: {name}")
        splits[name] = (part, y)
    # Verify candidate transaction disjointness across the frozen synthetic splits.
    inventory = pd.read_parquet(directory / "candidates.parquet",
                                columns=["corpus", "candidate", "split", "tx_ids"])
    inv = inventory.set_index(["corpus", "candidate"], verify_integrity=True)
    seen = set()
    for name, (part, _) in splits.items():
        rows = inv.loc[part.index]
        if not rows.split.eq(name).all():
            raise ValueError("Sandwich candidate split mismatch")
        tx = {t for ids in rows.tx_ids for t in ids}
        if tx & seen:
            raise ValueError("Sandwich split transaction overlap")
        seen.update(tx)
    real = pd.read_parquet(directory / "real_features.parquet").set_index(
        ["corpus", "candidate"], verify_integrity=True)
    matches = pd.read_csv(directory / "real_matches.csv")
    if not matches.positive.is_unique or not matches.unlabeled_control.dropna().is_unique:
        raise ValueError("Duplicate real sandwich candidates")
    paired = matches.dropna(subset=["unlabeled_control"])
    for name, positives, controls in (
        ("real_matched", paired.positive, paired.unlabeled_control),
        ("real_positive_only", matches.positive, []),
    ):
        pos, neg = list(map(int, positives)), list(map(int, controls))
        if set(pos) & set(neg):
            raise ValueError("Overlapping real candidate labels")
        idx = pd.MultiIndex.from_tuples([("research", i) for i in pos + neg],
                                        names=real.index.names)
        y = pd.Series([1]*len(pos) + [0]*len(neg), index=idx, dtype=int)
        splits[name] = (real.loc[idx], y)
    return splits, {k: list(v) for k, v in SETS.items()}


def id_values(index):
    if isinstance(index, pd.MultiIndex):
        return [f"{corpus}:{candidate}" for corpus, candidate in index]
    return index.astype(str).tolist()
