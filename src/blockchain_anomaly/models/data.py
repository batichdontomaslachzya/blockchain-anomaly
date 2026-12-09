"""Load frozen cohorts and feature sets without altering upstream artifacts."""
import hashlib
import json

import pandas as pd

from ..feature_analysis.experiment import read_view

SETS = ("baseline", "graph_only", "combined", "combined_without_redundancy",
        "topology_only", "heterogeneous_graph", "missingness_diagnostic")
FAMILIES = ("AAT", "ISA", "STMT")
SYNTHETIC_SPLITS = {"training": "train", "validation": "validation",
                    "testing": "test", "held_out": "held_out"}


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load(root):
    analysis = root / "results/feature_analysis"
    state_path = root / "results/features/feature_validation.json"
    set_path = analysis / "feature_sets.json"
    split_path = analysis / "splits.parquet"
    protocol_path = analysis / "split_protocol.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    sets = json.loads(set_path.read_text(encoding="utf-8"))["sets"]
    sets = {name: sets[name] for name in SETS}
    if any(not names or len(names) != len(set(names)) for names in sets.values()):
        raise ValueError("Empty or duplicate feature set")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol["primary"] != "chronological":
        raise ValueError("Unexpected frozen real split")
    paths = [state_path, set_path, split_path, protocol_path]
    views = [x for x in state["corpora"] if x["mode"] == "full"
             and x["corpus"] != "independent"]
    for item in views:
        corpus = item["corpus"]
        paths.extend(sorted((root / "data/features" / corpus / "full").glob("*.parquet")))
        if corpus != "research":
            paths.append(root / "data/synthetic/scenarios" / corpus /
                         "full/ground_truth/membership.parquet")
    fingerprint = {str(p.relative_to(root)).replace("\\", "/"): file_hash(p)
                   for p in paths}

    real, _ = read_view(root / "data/features/research/full")
    labels = pd.read_parquet(split_path).set_index("tx_id", verify_integrity=True)
    if set(real.index) != set(labels.index):
        raise ValueError("Frozen real split keys do not match features")
    domains = {"real": {}}
    for split in ("train", "validation", "test"):
        y = labels.loc[labels.analysis_split.eq(split), "label"].astype(int)
        domains["real"][split] = (real.loc[y.index], y)
    if sum(len(y) for _, y in domains["real"].values()) + int(
            labels.analysis_split.eq("excluded_boundary").sum()) != len(labels):
        raise ValueError("Unexpected real split assignment")

    for family in FAMILIES:
        domains["synthetic_" + family] = {}
    pieces = {}
    for item in views:
        corpus = item["corpus"]
        if corpus == "research":
            continue
        split = SYNTHETIC_SPLITS[item["split"]]
        frame, _ = read_view(root / "data/features" / corpus / "full")
        members = pd.read_parquet(root / "data/synthetic/scenarios" / corpus /
                                  "full/ground_truth/membership.parquet")
        members = members.set_index("tx_id", verify_integrity=True)
        if set(frame.index) != set(members.index):
            raise ValueError("Synthetic membership keys do not match features")
        for family in FAMILIES:
            m = members.loc[members.scenario_family.eq(family) &
                            members.experimental_label.isin(["anomaly", "control"])]
            y = m.experimental_label.eq("anomaly").astype(int)
            pieces.setdefault((family, split), []).append((frame.loc[y.index], y))
    for (family, split), parts in pieces.items():
        domains["synthetic_" + family][split] = (
            pd.concat([x for x, _ in parts], verify_integrity=True),
            pd.concat([y for _, y in parts], verify_integrity=True))
    for splits in domains.values():
        for frame, y in splits.values():
            if not frame.index.equals(y.index):
                raise ValueError("Feature/label order mismatch")
            if not set().union(*map(set, sets.values())).issubset(frame.columns):
                raise ValueError("Missing frozen feature")
    return domains, sets, fingerprint, protocol
