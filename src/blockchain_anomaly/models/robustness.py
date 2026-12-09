"""Fixed-model feature ablation and robustness on existing observation masks."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             matthews_corrcoef, recall_score)

from ..feature_analysis.experiment import read_view
from .benchmark import choose_threshold, fit_model, matrix, model_factories, validate_splits
from .data import SYNTHETIC_SPLITS, file_hash, load

MODELS = ("logistic_regression", "random_forest", "catboost")
MODES = tuple(f"{kind}-{level}" for kind in ("events", "fields") for level in (10, 25, 50))
MEASURES = ("average_precision", "recall", "f1", "mcc", "coverage",
            "end_to_end_recall", "end_to_end_f1", "end_to_end_mcc")


def ablation_sets(frozen, groups):
    base = list(frozen["baseline"])
    combined = list(frozen["combined"])
    if not set(base) <= set(combined):
        raise ValueError("Baseline not nested in combined")
    sets = {"baseline": base}
    for group in ("structural", "connectivity", "heterogeneous"):
        extra = [name for name in combined if groups[name] == group]
        if not extra:
            raise ValueError(f"Empty feature group: {group}")
        sets["baseline_" + group] = base + extra
    sets["combined"] = combined
    if any(len(names) != len(set(names)) for names in sets.values()):
        raise ValueError("Duplicate feature")
    return sets


def evaluate(y, probability, threshold):
    """Survivor metrics; disappeared objects have no score, no alert."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(probability, dtype=float)
    if y.shape != p.shape or not len(y) or not set(y) <= {0, 1}:
        raise ValueError("Invalid evaluation cohort")
    if np.isinf(p).any() or np.any((p[np.isfinite(p)] < 0) | (p[np.isfinite(p)] > 1)):
        raise ValueError("Invalid probability")
    observed = np.isfinite(p)
    ys, ps = y[observed], p[observed]
    positive = y == 1
    controls = y == 0
    alerts = observed & (p >= threshold)
    tn, fp, fn, tp = confusion_matrix(ys, alerts[observed], labels=[0, 1]).ravel()
    missing_pos = int((positive & ~observed).sum())
    missing_neg = int((controls & ~observed).sum())
    npos, nneg = int(positive.sum()), int(controls.sum())
    both = len(np.unique(ys)) == 2
    return dict(objects=len(y), observed_objects=int(observed.sum()),
                missing_objects=int((~observed).sum()), positives=npos,
                observed_positives=int(ys.sum()), missing_positives=missing_pos,
                missing_controls=missing_neg, coverage=float(observed.mean()),
                positive_coverage=(npos-missing_pos)/npos if npos else np.nan,
                control_coverage=(nneg-missing_neg)/nneg if nneg else np.nan,
                average_precision=average_precision_score(ys, ps) if both else np.nan,
                recall=recall_score(ys, alerts[observed]) if ys.sum() else np.nan,
                f1=f1_score(ys, alerts[observed], zero_division=0) if len(ys) else np.nan,
                mcc=matthews_corrcoef(ys, alerts[observed]) if both else np.nan,
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                end_to_end_recall=tp/npos if npos else np.nan,
                end_to_end_f1=f1_score(y, alerts, zero_division=0),
                end_to_end_mcc=matthews_corrcoef(y, alerts) if npos and nneg else np.nan,
                threshold=threshold)


def masked_views(root, fingerprint):
    state = json.loads((root / "results/features/feature_validation.json").read_text(
        encoding="utf-8"))
    parts = {}
    full_ids = {}
    for item in state["corpora"]:
        corpus, mode = item["corpus"], item["mode"]
        if corpus in ("research", "independent"):
            if mode != "full":
                raise ValueError("Unexpected real mask; explicit protocol needed")
            continue
        split = SYNTHETIC_SPLITS[item["split"]]
        path = root / "data/features" / corpus / mode
        if mode == "full":
            full_ids[corpus] = set(pd.read_parquet(path / "keys.parquet").tx_id)
            continue
        if mode not in MODES:
            raise ValueError(f"Unexpected mode: {mode}")
        for p in sorted(path.glob("*.parquet")):
            fingerprint[p.relative_to(root).as_posix()] = file_hash(p)
        frame, _ = read_view(path)
        if not set(frame.index) <= full_ids[corpus]:
            raise ValueError("Masked observation not in original corpus")
        parts.setdefault((split, mode), []).append(frame)
    if set(parts) != {(s, m) for s in SYNTHETIC_SPLITS.values() for m in MODES}:
        raise ValueError("Missing mask/split combination")
    return {key: pd.concat(frames, verify_integrity=True) for key, frames in parts.items()}


def run(root, out):
    out.mkdir(parents=True, exist_ok=True)
    domains, frozen, fingerprint, _ = load(root)
    catalog_path = root / "results/features/feature_catalog.csv"
    old_path = root / "results/models/metrics.csv"
    old_pred_path = root / "results/models/predictions.parquet"
    for path in (catalog_path, old_path, old_pred_path):
        fingerprint[path.relative_to(root).as_posix()] = file_hash(path)
    groups = pd.read_csv(catalog_path).set_index("name", verify_integrity=True).group.to_dict()
    sets = ablation_sets(frozen, groups)
    old = pd.read_csv(old_path, float_precision="round_trip")
    old_pred = pd.read_parquet(old_pred_path)
    masks = masked_views(root, fingerprint)
    factories = model_factories()
    if not set(MODELS) <= factories.keys():
        raise RuntimeError("Required model unavailable")
    metrics, predictions, fits = [], [], []
    replays = 0
    for domain, splits in domains.items():
        validate_splits({key: y for key, (_, y) in splits.items()})
        for fs, names in sets.items():
            train, yt = splits["train"]
            val, yv = splits["validation"]
            for model in MODELS:
                pipeline, status = fit_model(model, factories[model], matrix(train, names),
                                             yt.to_numpy())
                val_p = pipeline.predict_proba(matrix(val, names))[:, 1]
                threshold = choose_threshold(yv.to_numpy(), val_p)
                if fs in ("baseline", "combined"):
                    old_row = old[(old.domain == domain) & (old.feature_set == fs)
                                  & (old.model == model) & (old.split == "validation")]
                    saved = old_row.threshold.item()
                    if not np.isclose(threshold, saved, atol=1e-10, rtol=0):
                        raise ValueError("Original threshold reproduction mismatch")
                    threshold = saved
                    origin = "previous_benchmark"
                else:
                    origin = "full_validation"
                fits.append(dict(domain=domain, feature_set=fs, model=model,
                                 fit_status=status, threshold=threshold,
                                 threshold_origin=origin, features=len(names)))
                for split, (frame, y) in splits.items():
                    # Train measurements are descriptive only, never a selection criterion.
                    full_p = pipeline.predict_proba(matrix(frame, names))[:, 1]
                    if fs in ("baseline", "combined") and split != "train":
                        prior = old_pred[(old_pred.domain == domain) & (old_pred.feature_set == fs)
                                         & (old_pred.model == model) & (old_pred.split == split)]
                        prior = prior.set_index("tx_id", verify_integrity=True).loc[y.index]
                        np.testing.assert_array_equal(prior.label, y)
                        np.testing.assert_allclose(full_p, prior.probability, atol=1e-10, rtol=0)
                        np.testing.assert_array_equal(full_p >= threshold, prior.prediction)
                        replays += 1
                    modes = ("full",) if domain == "real" else ("full", *MODES)
                    for mode in modes:
                        if mode == "full":
                            p = full_p.copy()
                        else:
                            masked = masks[(split, mode)]
                            survived = y.index.isin(masked.index)
                            p = np.full(len(y), np.nan)
                            if survived.any():
                                p[survived] = pipeline.predict_proba(
                                    matrix(masked.loc[y.index[survived]], names))[:, 1]
                        result = evaluate(y, p, threshold)
                        common_full = evaluate(y, np.where(np.isfinite(p), full_p, np.nan),
                                               threshold)
                        row = dict(domain=domain, split=split, mode=mode, model=model,
                                   feature_set=fs, fit_status=status, **result)
                        for metric in ("average_precision", "recall", "f1", "mcc"):
                            row["paired_full_" + metric] = common_full[metric]
                            row["delta_paired_" + metric] = result[metric]-common_full[metric]
                        metrics.append(row)
                        predictions.append(pd.DataFrame(dict(
                            domain=domain, split=split, mode=mode, model=model, feature_set=fs,
                            tx_id=y.index, label=y.to_numpy(), probability=p,
                            observed=np.isfinite(p), alert=np.isfinite(p)&(p>=threshold),
                            threshold=threshold)))
        print(domain, "15 fixed full-train fits complete", flush=True)
    m = pd.DataFrame(metrics)
    m.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(fits).to_csv(out / "fit_log.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(out / "predictions.parquet", index=False)
    keys = ["domain", "split", "model"]
    full = m[m["mode"].eq("full")]
    baseline = full[full.feature_set.eq("baseline")][keys + list(MEASURES)]
    delta = full.merge(baseline, on=keys, suffixes=("", "_baseline"), validate="many_to_one")
    for metric in MEASURES:
        delta["delta_" + metric] = delta[metric] - delta[metric + "_baseline"]
    delta.to_csv(out / "ablation.csv", index=False)
    keys.append("feature_set")
    reference = full[keys + list(MEASURES)]
    masked = m[m["mode"].ne("full")].merge(reference, on=keys, suffixes=("", "_full"),
                                           validate="many_to_one")
    for metric in MEASURES:
        masked["delta_" + metric] = masked[metric] - masked[metric + "_full"]
    masked.to_csv(out / "mask_deltas.csv", index=False)
    if not all(file_hash(root / p) == h for p, h in fingerprint.items()):
        raise ValueError("Upstream artifacts changed")
    manifest = dict(feature_sets=sets, modes=MODES, models=MODELS,
                    input_sha256=fingerprint, fits=len(fits), metric_rows=len(m),
                    original_prediction_replays=replays, masked_real_available=False,
                    train_metrics="descriptive in-sample; no selection",
                    missing_objects="no prediction; no alert; AP only on survivors",
                    threshold="previous exact threshold for baseline/combined; full validation F1 otherwise",
                    combined_extra_groups=[n for n in sets["combined"]
                                           if groups[n] not in ("baseline", "structural",
                                                                "connectivity", "heterogeneous")])
    (out / "validation.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/robustness"))
    args = parser.parse_args()
    run(args.root, args.output)


if __name__ == "__main__":
    main()
