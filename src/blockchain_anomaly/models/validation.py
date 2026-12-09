"""Check persisted benchmark outputs against the frozen evaluation contract."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .benchmark import best_validation, choose_threshold, scores
from .data import file_hash, SETS


def run(root, out):
    manifest = json.loads((out / "benchmark_validation.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(out / "metrics.csv", float_precision="round_trip")
    pred = pd.read_parquet(out / "predictions.parquet")
    picks = pd.read_csv(out / "validation_selection.csv", float_precision="round_trip")
    cohort = pd.read_csv(out / "cohorts.csv")
    fits = pd.read_csv(out / "fit_log.csv")
    keys = ["domain", "feature_set", "model", "split"]
    assert not metrics.duplicated(keys).any()
    assert not pred.duplicated(keys + ["tx_id"]).any()
    assert np.isfinite(pred.probability).all()
    assert pred.probability.between(0, 1).all()
    assert len(fits) == manifest["configurations"]
    assert len(metrics) == manifest["metric_rows"]
    assert set(metrics.feature_set) == set(SETS)
    assert set(metrics.model) == set(manifest["parameters"])
    lookup = metrics.set_index(keys)
    checks = 0
    for (domain, split), frame in pred.groupby(["domain", "split"]):
        expected = cohort[(cohort.domain == domain) & (cohort.split == split)].iloc[0]
        reference = None
        for (fs, model), part in frame.groupby(["feature_set", "model"]):
            assert len(part) == expected.objects and part.label.sum() == expected.positives
            index = part[["tx_id", "label"]].reset_index(drop=True)
            if reference is None:
                reference = index
            else:
                pd.testing.assert_frame_equal(index, reference)
            row = lookup.loc[(domain, fs, model, split)]
            threshold = lookup.loc[(domain, fs, model, "validation"), "threshold"]
            assert row.threshold == threshold
            if split == "validation":
                assert np.isclose(choose_threshold(part.label, part.probability), threshold)
            np.testing.assert_array_equal(part.prediction, part.probability >= threshold)
            recomputed = scores(part.label, part.probability, threshold)
            for name, value in recomputed.items():
                assert np.isclose(row[name], value, atol=1e-12), (domain, fs, model, split, name)
            checks += 1
        assert frame.groupby(["feature_set", "model"]).ngroups == len(SETS)*len(manifest["parameters"])
    assert checks == len(metrics)
    for pick in picks.itertuples():
        candidates = metrics[(metrics.domain == pick.domain) & (metrics.split == "validation")]
        candidates = candidates[candidates.feature_set.ne("missingness_diagnostic")] if (
            pick.scope == "overall") else candidates[candidates.feature_set.eq(pick.scope)]
        best = best_validation(candidates.to_dict("records"))
        assert (pick.model, pick.feature_set) == (best["model"], best["feature_set"])
    delta = pd.read_csv(out / "graph_uplift.csv")
    for row in delta.itertuples(index=False):
        for metric in ("average_precision", "roc_auc", "precision", "recall", "f1", "mcc", "brier"):
            base = lookup.loc[(row.domain, "baseline", row.model, row.split), metric]
            value = lookup.loc[(row.domain, row.feature_set, row.model, row.split), metric]
            assert np.isclose(getattr(row, "delta_"+metric), value-base, atol=1e-12)
    assert all(file_hash(root / path) == digest
               for path, digest in manifest["input_sha256"].items())
    manifest["audit"] = {"recomputed_metric_rows": checks, "same_cohort": True,
                         "validation_thresholds": True, "validation_selection": True,
                         "graph_uplift_verified": True, "input_hashes_verified": True}
    # Replace non-finite optional-library parameter sentinels by explicit strings.
    clean = json.loads(json.dumps(manifest), parse_constant=lambda value: value)
    (out / "benchmark_validation.json").write_text(
        json.dumps(clean, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(manifest["audit"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/models"))
    args = parser.parse_args()
    run(args.root, args.output)


if __name__ == "__main__":
    main()
