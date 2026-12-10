"""Recompute saved transfer metrics and audit frozen cohorts and exact collisions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             matthews_corrcoef, recall_score, roc_auc_score)

from .benchmark import choose_threshold
from .data import file_hash, load
from .robustness import MODELS
from .transferability import (TRANSFER_SETS, collision_sets, duplicate_pairs,
                              make_sets, real_family, target_cohorts)

KEYS = ["source", "target", "split", "cohort", "model", "feature_set"]
FIT_KEYS = ["source", "model", "feature_set"]
COLLISION_KEYS = ["domain", "split", "feature_set"]


def expected_keys(domains, sets):
    fits, metrics = set(), set()
    for source in domains:
        for fs in sets:
            if source != "real" and fs not in TRANSFER_SETS:
                continue
            for model in MODELS:
                fits.add((source, model, fs))
                for target, splits in domains.items():
                    if target != source and (fs not in TRANSFER_SETS or
                                             (source != "real" and target != "real")):
                        continue
                    for split in splits:
                        if split == "train" or (split == "validation" and target != source):
                            continue
                        for cohort in target_cohorts(source, target):
                            metrics.add((source, target, split, cohort, model, fs))
    return fits, metrics


def run(root, out):
    manifest = json.loads((out / "validation.json").read_text(encoding="utf-8"))
    assert all(file_hash(root / p) == h for p, h in manifest["input_sha256"].items())
    domains, frozen, _, _ = load(root)
    analysis = root / "results/feature_analysis"
    labels = pd.read_parquet(analysis / "splits.parquet").set_index("tx_id", verify_integrity=True)
    risk_table = pd.read_csv(analysis / "missingness_analysis.csv")
    risk = set(risk_table.loc[risk_table.high_risk, "feature"])
    sets = make_sets(frozen, domains, risk)
    assert sets == manifest["feature_sets"]
    catalog = pd.read_csv(root / "results/features/feature_catalog.csv").set_index("name")
    for name in TRANSFER_SETS:
        assert not risk.intersection(sets[name])
        assert all(s["train"][0][sets[name]].notna().all().all() for s in domains.values())
    for prefix in ("clean", "common", "strict"):
        assert set(sets[prefix+"_baseline"]) < set(sets[prefix+"_graph"])
        added = set(sets[prefix+"_graph"]) - set(sets[prefix+"_baseline"])
        assert added <= set(frozen["graph_only"]) & set(frozen["combined_without_redundancy"])
    for base, graph in (("common_baseline", "shared_dedup_graph"),
                        ("strict_baseline", "strict_dedup_graph")):
        added = set(sets[graph]) - set(sets[base])
        assert added and set(sets[base]) <= set(sets[graph])
        assert not duplicate_pairs(domains, sets[base], sorted(added))

    metrics = pd.read_csv(out / "metrics.csv", float_precision="round_trip").set_index(
        KEYS, verify_integrity=True)
    fits = pd.read_csv(out / "fit_log.csv", float_precision="round_trip").set_index(
        FIT_KEYS, verify_integrity=True)
    predictions = pd.read_parquet(out / "predictions.parquet")
    expected_fits, expected_metrics = expected_keys(domains, sets)
    assert set(fits.index) == expected_fits
    assert set(metrics.index) == expected_metrics
    assert not predictions.duplicated(KEYS + ["tx_id"]).any()
    assert set(map(tuple, predictions[KEYS].drop_duplicates().to_numpy())) == expected_metrics
    previous = pd.read_parquet(root / "results/models/predictions.parquet")
    old = pd.read_csv(root / "results/models/metrics.csv", float_precision="round_trip")
    thresholds, replays = 0, 0
    for key, part in predictions.groupby(KEYS, sort=False):
        source, target, split, cohort, model, fs = key
        x, y = domains[target][split]
        if cohort != "all":
            _, y = real_family(x, y, labels, cohort)
        p = part.set_index("tx_id", verify_integrity=True)
        assert set(p.index) == set(y.index)
        p = p.loc[y.index]
        np.testing.assert_array_equal(p.label, y)
        assert p.probability.between(0, 1).all()
        fit = fits.loc[(source, model, fs)]
        threshold = fit.threshold
        assert p.threshold.eq(threshold).all()
        assert fit.features == len(sets[fs])
        alert = p.probability.to_numpy() >= threshold
        np.testing.assert_array_equal(p.prediction, alert)
        tn, fp, fn, tp = confusion_matrix(y, alert, labels=[0, 1]).ravel()
        values = dict(average_precision=average_precision_score(y, p.probability),
                      roc_auc=roc_auc_score(y, p.probability),
                      f1=f1_score(y, alert, zero_division=0), mcc=matthews_corrcoef(y, alert),
                      recall=recall_score(y, alert, zero_division=0), objects=len(y),
                      positives=int(y.sum()), positive_fraction=y.mean(),
                      alert_fraction=alert.mean(), tn=tn, fp=fp, fn=fn, tp=tp,
                      threshold=threshold)
        row = metrics.loc[key]
        assert row.fit_status == fit.fit_status
        for metric, value in values.items():
            assert np.isclose(row[metric], value, atol=1e-12, rtol=0), (key, metric)
        if source == target and split == "validation" and cohort == "all":
            assert np.isclose(choose_threshold(y, p.probability), threshold, atol=1e-10, rtol=0)
            thresholds += 1
        if source == target == "real" and fs in ("baseline", "combined") and cohort == "all":
            prior = previous[(previous.domain == "real") & (previous.split == split)
                             & (previous.model == model) & (previous.feature_set == fs)]
            prior = prior.set_index("tx_id", verify_integrity=True).loc[y.index]
            np.testing.assert_array_equal(prior.label, y)
            np.testing.assert_allclose(prior.probability, p.probability, atol=1e-10, rtol=0)
            np.testing.assert_array_equal(prior.prediction, alert)
            saved = old[(old.domain == "real") & (old.split == "validation")
                        & (old.model == model) & (old.feature_set == fs)].threshold.item()
            assert threshold == saved
            replays += 1
    assert thresholds == len(fits)

    collision = pd.read_csv(out / "collisions.csv").set_index(COLLISION_KEYS, verify_integrity=True)
    members = pd.read_parquet(out / "collision_members.parquet")
    assert not members.duplicated(COLLISION_KEYS + ["tx_id"]).any()
    checked = 0
    for domain, splits in domains.items():
        for split, (frame, y) in splits.items():
            for fs, names in collision_sets(frame, sets, catalog).items():
                # Direct value grouping, independently of the column-factorization implementation.
                groups = frame[names].groupby(names, dropna=False, sort=False).ngroup()
                count = y.groupby(groups).agg(["size", "sum"])
                mixed = count[(count["sum"] > 0) & (count["sum"] < count["size"])]
                affected = groups[groups.isin(mixed.index)]
                part = members[(members.domain == domain) & (members.split == split)
                               & (members.feature_set == fs)].set_index("tx_id", verify_integrity=True)
                assert set(part.index) == set(affected.index), (domain, split, fs)
                part = part.loc[affected.index]
                np.testing.assert_array_equal(part.label, y.loc[affected.index])
                np.testing.assert_array_equal(part.positives, affected.map(mixed["sum"]))
                np.testing.assert_array_equal(part.controls, affected.map(mixed["size"]-mixed["sum"]))
                if len(part):
                    mapping = pd.DataFrame(dict(saved=part.vector, direct=affected))
                    assert mapping.groupby("saved").direct.nunique().max() == 1
                    assert mapping.groupby("direct").saved.nunique().max() == 1
                row = collision.loc[(domain, split, fs)]
                errors = int(np.minimum(mixed["sum"], mixed["size"]-mixed["sum"]).sum())
                assert row.unique_vectors == len(count) and row.mixed_vectors == len(mixed)
                assert row.ambiguous_objects == len(part) and row.minimum_errors == errors
                assert np.isclose(row.empirical_accuracy_ceiling, 1-errors/len(y))
                checked += 1
    assert checked == len(collision)
    shifts = pd.read_csv(out / "domain_shift.csv")
    separation = pd.read_csv(out / "class_separation.csv")
    for domain, splits in domains.items():
        if domain == "real":
            continue
        family = domain.removeprefix("synthetic_")
        for split, (frame, y) in splits.items():
            rs = "test" if split == "held_out" else split
            rf, ry = real_family(*domains["real"][rs], labels, family)
            for label in (0, 1):
                part = shifts[(shifts.family == family) & (shifts.split == split)
                              & (shifts.label == label)].set_index("feature", verify_integrity=True)
                assert set(part.index) == set(frame)
                assert part.real_split.eq(rs).all()
                assert part.real_objects.eq(int((ry == label).sum())).all()
                assert part.synthetic_objects.eq(int((y == label).sum())).all()
                np.testing.assert_array_equal(part.real_available, rf.loc[ry == label,
                                                                          part.index].notna().sum())
                np.testing.assert_array_equal(part.synthetic_available, frame.loc[y == label,
                                                                                 part.index].notna().sum())
            for name, yy in (("real", ry), ("synthetic", y)):
                part = separation[(separation.family == family) & (separation.split == split)
                                  & (separation.domain == name)]
                assert part.control_objects.eq(int((yy == 0).sum())).all()
                assert part.positive_objects.eq(int((yy == 1).sum())).all()
    manifest["audit"] = dict(fits_checked=len(fits), metrics_recomputed=len(metrics),
                             prediction_rows=len(predictions), thresholds_checked=thresholds,
                             original_prediction_replays=replays, collision_rows_checked=checked,
                             collision_members_checked=len(members),
                             distribution_cohorts_verified=True,
                             input_hashes_verified=len(manifest["input_sha256"]))
    (out / "validation.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["audit"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/transferability"))
    args = parser.parse_args()
    run(args.root, args.output)


if __name__ == "__main__":
    main()
