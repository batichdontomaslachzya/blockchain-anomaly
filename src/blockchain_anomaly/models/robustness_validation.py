"""Audit robustness cohorts, frozen thresholds, and persisted predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef

from .benchmark import choose_threshold
from .data import SYNTHETIC_SPLITS, file_hash, load
from .robustness import MEASURES, MODELS, MODES, ablation_sets

KEYS = ["domain", "split", "mode", "model", "feature_set"]


def independent_scores(y, p, observed, threshold):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    a = observed & (p >= threshold)
    yp, yn = y == 1, y == 0
    tp = int((a & yp).sum())
    fp = int((a & yn).sum())
    fn = int((observed & ~a & yp).sum())
    tn = int((observed & ~a & yn).sum())
    missing_pos = int((~observed & yp).sum())
    missing_neg = int((~observed & yn).sum())
    both = (tp + fn > 0) and (tn + fp > 0)
    return dict(objects=len(y), observed_objects=int(observed.sum()),
                missing_objects=int((~observed).sum()), positives=int(yp.sum()),
                observed_positives=tp+fn, missing_positives=missing_pos,
                missing_controls=missing_neg, coverage=observed.mean(),
                positive_coverage=(tp+fn)/yp.sum(), control_coverage=(tn+fp)/yn.sum(),
                average_precision=average_precision_score(y[observed], p[observed])
                if both else np.nan,
                recall=tp/(tp+fn) if tp+fn else np.nan,
                f1=f1_score(y[observed], a[observed], zero_division=0)
                if observed.any() else np.nan,
                mcc=matthews_corrcoef(y[observed], a[observed]) if both else np.nan,
                tn=tn, fp=fp, fn=fn, tp=tp, end_to_end_recall=tp/yp.sum(),
                end_to_end_f1=f1_score(y, a, zero_division=0),
                end_to_end_mcc=matthews_corrcoef(y, a))


def run(root, out):
    manifest = json.loads((out / "validation.json").read_text(encoding="utf-8"))
    assert all(file_hash(root / p) == h for p, h in manifest["input_sha256"].items())
    domains, frozen, _, _ = load(root)
    catalog = pd.read_csv(root / "results/features/feature_catalog.csv")
    sets = ablation_sets(frozen, catalog.set_index("name").group.to_dict())
    assert sets == manifest["feature_sets"]
    state = json.loads((root / "results/features/feature_validation.json").read_text(
        encoding="utf-8"))
    mask_keys = {}
    for item in state["corpora"]:
        corpus, mode = item["corpus"], item["mode"]
        if corpus in ("research", "independent") or mode == "full":
            continue
        key = (SYNTHETIC_SPLITS[item["split"]], mode)
        ids = pd.read_parquet(root / "data/features" / corpus / mode / "keys.parquet").tx_id
        prior = mask_keys.setdefault(key, set())
        assert not prior.intersection(ids)
        prior.update(ids)

    metrics = pd.read_csv(out / "metrics.csv", float_precision="round_trip")
    pred = pd.read_parquet(out / "predictions.parquet")
    fits = pd.read_csv(out / "fit_log.csv", float_precision="round_trip")
    old = pd.read_csv(root / "results/models/metrics.csv", float_precision="round_trip")
    old_p = pd.read_parquet(root / "results/models/predictions.parquet")
    assert not metrics.duplicated(KEYS).any()
    assert not pred.duplicated(KEYS + ["tx_id"]).any()
    fit_keys = ["domain", "model", "feature_set"]
    fit_index = fits.set_index(fit_keys, verify_integrity=True)
    expected_fits = {(d, model, fs) for d in domains for model in MODELS for fs in sets}
    assert set(fit_index.index) == expected_fits
    expected = {(d, s, mode, model, fs) for d, splits in domains.items()
                for s in splits for mode in (("full",) if d == "real" else ("full", *MODES))
                for model in MODELS for fs in sets}
    mi = metrics.set_index(KEYS, verify_integrity=True)
    assert set(mi.index) == expected
    assert set(map(tuple, pred[KEYS].drop_duplicates().to_numpy())) == expected
    full = pred[pred["mode"].eq("full")].set_index(
        ["domain", "split", "model", "feature_set", "tx_id"], verify_integrity=True)
    threshold_checks = 0
    for (d, model, fs), r in fit_index.iterrows():
        val = full.loc[(d, "validation", model, fs)]
        assert r.features == len(sets[fs])
        assert np.isclose(r.threshold, choose_threshold(val.label, val.probability),
                          atol=1e-10, rtol=0)
        if fs in ("baseline", "combined"):
            prior = old[(old.domain == d) & (old.model == model)
                        & (old.feature_set == fs) & (old.split == "validation")]
            assert r.threshold == prior.threshold.item()
            assert r.threshold_origin == "previous_benchmark"
        else:
            assert r.threshold_origin == "full_validation"
        threshold_checks += 1
    replays = 0
    rows = 0
    for key, part in pred.groupby(KEYS, sort=False):
        d, split, mode, model, fs = key
        y = domains[d][split][1]
        part = part.set_index("tx_id", verify_integrity=True)
        assert set(part.index) == set(y.index)
        part = part.loc[y.index]
        np.testing.assert_array_equal(part.label, y)
        observed = np.ones(len(y), dtype=bool) if mode == "full" else y.index.isin(
            mask_keys[(split, mode)])
        np.testing.assert_array_equal(part.observed, observed)
        np.testing.assert_array_equal(part.probability.notna(), observed)
        assert part.probability.dropna().between(0, 1).all()
        threshold = fit_index.loc[(d, model, fs), "threshold"]
        assert part.threshold.eq(threshold).all()
        np.testing.assert_array_equal(part.alert, observed & (part.probability >= threshold))
        row = mi.loc[key]
        assert row.threshold == threshold
        for metric, value in independent_scores(y, part.probability, observed, threshold).items():
            assert np.isclose(row[metric], value, atol=1e-12, equal_nan=True), (key, metric)
        base = full.loc[(d, split, model, fs)].loc[y.index]
        common = independent_scores(y, base.probability, observed, threshold)
        for metric in ("average_precision", "recall", "f1", "mcc"):
            assert np.isclose(row["paired_full_" + metric], common[metric],
                              atol=1e-12, equal_nan=True)
            assert np.isclose(row["delta_paired_" + metric], row[metric]-common[metric],
                              atol=1e-12, equal_nan=True)
        if fs in ("baseline", "combined") and split != "train" and mode == "full":
            prior = old_p[(old_p.domain == d) & (old_p.model == model)
                          & (old_p.feature_set == fs) & (old_p.split == split)]
            prior = prior.set_index("tx_id", verify_integrity=True).loc[y.index]
            np.testing.assert_array_equal(prior.label, y)
            np.testing.assert_allclose(part.probability, prior.probability, atol=1e-10, rtol=0)
            np.testing.assert_array_equal(part.alert, prior.prediction)
            replays += 1
        rows += 1
    assert replays == manifest["original_prediction_replays"]
    for filename, subset, reference in (
            ("ablation.csv", metrics[metrics["mode"].eq("full")], "baseline"),
            ("mask_deltas.csv", metrics[metrics["mode"].ne("full")], "full")):
        table = pd.read_csv(out / filename, float_precision="round_trip")
        assert len(table) == len(subset)
        assert set(map(tuple, table[KEYS].to_numpy())) == set(map(tuple, subset[KEYS].to_numpy()))
        assert not table.duplicated(KEYS).any()
        for r in table.itertuples(index=False):
            key = (r.domain, r.split, r.mode, r.model, r.feature_set)
            other = (r.domain, r.split, "full", r.model,
                     "baseline" if reference == "baseline" else r.feature_set)
            for metric in MEASURES:
                value = mi.loc[key, metric]
                ref = mi.loc[other, metric]
                assert np.isclose(getattr(r, metric), value, atol=1e-12, equal_nan=True)
                assert np.isclose(getattr(r, "delta_" + metric), value-ref,
                                  atol=1e-12, equal_nan=True)
    manifest["audit"] = dict(fits_checked=len(fits), threshold_checks=threshold_checks,
                             metric_rows_recomputed=rows, prediction_rows=len(pred),
                             original_prediction_replays=replays, mask_cohorts_verified=True,
                             input_hashes_verified=len(manifest["input_sha256"]),
                             delta_tables_verified=True)
    (out / "validation.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["audit"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/robustness"))
    args = parser.parse_args()
    run(args.root, args.output)


if __name__ == "__main__":
    main()
