"""Independent persisted-result and frozen-cohort audit."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)

from ..models.data import file_hash


def run(root, out):
    info = json.loads((out/"validation.json").read_text(encoding="utf-8"))
    table = pd.read_csv(out/"metrics.csv", float_precision="round_trip")
    pred = pd.read_parquet(out/"predictions.parquet")
    grid = pd.read_csv(out/"validation_grid.csv", float_precision="round_trip")
    counts = pd.read_csv(out/"cohorts.csv")
    prep = pd.read_csv(out/"preprocessing.csv")
    keys = ["domain", "feature_set", "model", "split"]
    assert not table.duplicated(keys).any()
    assert not pred.duplicated(keys+["tx_id"]).any()
    assert not grid.duplicated(keys[:-1]+["parameter"]).any()
    expected = counts.set_index(["domain", "split"])
    for r in prep.itertuples():
        train = expected.loc[r.domain, "train"]
        assert r.train_objects == train.objects
        assert r.train_controls == train.controls
        assert r.train_positives_excluded == train.positives
    memberships = {}
    for key, p in pred.groupby(keys, sort=False):
        domain, fs, model, split = key
        r = table.set_index(keys).loc[key]
        cohort = expected.loc[domain, split]
        assert len(p) == cohort.objects == r.objects
        assert p.label.sum() == cohort.positives == r.positives
        assert p.threshold.eq(r.threshold).all() and p.parameter.eq(r.parameter).all()
        y, s = p.label.to_numpy(), p.score.to_numpy()
        assert np.isfinite(s).all()
        alert = s >= r.threshold
        assert np.array_equal(p.prediction, alert)
        assert tuple(confusion_matrix(y, alert, labels=[0, 1]).ravel()) == (r.tn, r.fp, r.fn, r.tp)
        for name, func in (("precision", precision_score), ("recall", recall_score), ("f1", f1_score)):
            assert np.isclose(r[name], func(y, alert, zero_division=0), atol=1e-12, rtol=0)
        if len(set(y)) == 2:
            assert np.isclose(r.average_precision, average_precision_score(y, s), atol=1e-12)
            assert np.isclose(r.roc_auc, roc_auc_score(y, s), atol=1e-12)
            assert np.isclose(r.mcc, matthews_corrcoef(y, alert), atol=1e-12)
        else:
            assert pd.isna(r.average_precision) and pd.isna(r.roc_auc) and pd.isna(r.mcc)
        member = p.set_index("tx_id").label.sort_index()
        if (domain, split) in memberships:
            pd.testing.assert_series_equal(member, memberships[domain, split])
        else:
            memberships[domain, split] = member
        if split == "validation":
            pr, re, thresholds = precision_recall_curve(y, s)
            f = np.divide(2*pr[:-1]*re[:-1], pr[:-1]+re[:-1],
                          out=np.zeros(len(thresholds)), where=pr[:-1]+re[:-1] > 0)
            assert thresholds[np.flatnonzero(f == f.max())[-1]] == r.threshold
    for key, group in grid.groupby(keys[:-1]):
        valid = group[group.status.eq("ok")]
        actual = table[(table.domain == key[0]) & (table.feature_set == key[1]) &
                       (table.model == key[2])]
        if valid.empty:
            assert actual.empty and group.reason.notna().all()
            continue
        chosen = valid.sort_values(["average_precision", "f1", "parameter"],
                                   ascending=[False, False, True]).iloc[0]
        assert len(actual) and actual.parameter.eq(chosen.parameter).all()
        assert actual.threshold.eq(chosen.threshold).all()
    # Verify real and signer subset identities against their original persisted inputs.
    real = pd.read_parquet(root/"results/feature_analysis/splits.parquet")
    for split in ("validation", "test"):
        expected_y = real[real.analysis_split.eq(split)].set_index("tx_id").label.sort_index()
        pd.testing.assert_series_equal(memberships["real", split], expected_y, check_dtype=False)
    membership = pd.read_parquet(root/"results/final_evaluation/membership.parquet")
    for split in ("unseen_train_signers", "unseen_train_validation_signers", "unseen_signers_and_groups"):
        expected_y = membership[membership.cohort.eq(split)].set_index("tx_id").label.sort_index()
        pd.testing.assert_series_equal(memberships["real", split], expected_y, check_dtype=False)
    picks = pd.read_csv(out/"validation_selection.csv", float_precision="round_trip")
    for key, group in table[table.split.eq("validation")].groupby(["domain", "model"]):
        selected = group.sort_values(["average_precision", "f1", "feature_set"],
                                     ascending=[False, False, True]).iloc[0]
        actual = picks[(picks.domain == key[0]) & (picks.model == key[1])].iloc[0]
        assert selected.feature_set == actual.feature_set and selected.parameter == actual.parameter
    for name, digest in info["input_sha256"].items():
        assert file_hash(root/name) == digest, name
    resources = pd.read_csv(out/"resources.csv")
    assert resources.seconds.ge(0).all()
    assert resources.rss_peak_mib.ge(resources.rss_start_mib).all()
    assert resources.rss_increase_mib.ge(0).all()
    audit = dict(metrics_recomputed=len(table), predictions_checked=len(pred),
                 candidates_checked=len(grid), selected_configurations=info["configurations"],
                 cohort_keys_checked=len(memberships), validation_set_choices=len(picks),
                 skipped_candidates=int(grid.status.ne("ok").sum()),
                 input_hashes_verified=len(info["input_sha256"]),
                 resource_rows=len(resources))
    (out/"audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/anomaly_detection"))
    args = parser.parse_args()
    run(args.root, args.output)


if __name__ == "__main__":
    main()
