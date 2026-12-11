"""Frozen-cohort comparison of control-trained classical anomaly detectors."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ..graph_kernels.experiment import evaluation_cohorts, metrics
from ..graph_kernels.resources import measure
from ..models.benchmark import choose_threshold, validate_splits
from ..models.data import file_hash, load
from .data import id_values, sandwich_domains
from .detectors import GRID, NotApplicable, Preprocessor, control_training, fit_detector

SETS = ("baseline", "graph_only", "combined")
METRICS = ("average_precision", "roc_auc", "precision", "recall", "f1", "mcc",
           "tn", "fp", "fn", "tp")


def select_candidate(rows):
    return max(rows, key=lambda r: (r["average_precision"], r["f1"], -r["parameter"]))


def record(rows, predictions, key, split, y, score, threshold):
    row = dict(**key, split=split, **metrics(y, score, threshold))
    rows.append(row)
    predictions.append(pd.DataFrame(dict(
        **key, split=split, tx_id=id_values(y.index), label=y.to_numpy(),
        score=score, threshold=threshold, prediction=(score >= threshold).astype(int))))


def run_domain(domain, splits, sets, cohorts, rows, predictions, grid, resources, preprocessing):
    validate_splits({s: y for s, (_, y) in splits.items()
                     if not s.startswith("real_")})
    train, y_train = splits["train"]
    val, y_val = splits["validation"]
    for feature_set in SETS:
        names = sets[feature_set]
        context = dict(domain=domain, feature_set=feature_set)
        x = control_training(train, y_train, names)
        try:
            with measure(resources, **context, phase="preprocess"):
                prep = Preprocessor.fit(x)
                x = prep.transform(x)
                v = prep.transform(val[names])
        except NotApplicable as exc:
            for model, params in GRID.items():
                for parameter in params:
                    grid.append(dict(**context, model=model, parameter=parameter,
                                     status="not_applicable", reason=str(exc)))
            continue
        preprocessing.append(dict(**context, train_objects=len(y_train),
                                  train_controls=len(x), train_positives_excluded=int(y_train.sum()),
                                  original_features=len(names), usable_features=x.shape[1],
                                  retained_features=json.dumps([n for n, keep in
                                                                zip(names, prep.columns) if keep]),
                                  constant_features=int(np.sum(np.ptp(x, axis=0) == 0)),
                                  rank=int(np.linalg.matrix_rank(x - x.mean(axis=0)))))
        # Select each detector's parameters solely from validation. No test transformations yet.
        winners = {}
        for model, params in GRID.items():
            candidates = []
            for parameter in params:
                key = dict(**context, model=model, parameter=parameter)
                try:
                    with measure(resources, **key, phase="fit"):
                        detector, warning_messages = fit_detector(model, parameter, x)
                    with measure(resources, **key, phase="validation_score"):
                        score = detector.score(v)
                        threshold = choose_threshold(y_val, score)
                    row = dict(**key, status="ok", reason="", warnings=json.dumps(warning_messages),
                               **metrics(y_val, score, threshold))
                    grid.append(row)
                    candidates.append((row, detector, score))
                except (NotApplicable, np.linalg.LinAlgError) as exc:
                    grid.append(dict(**key, status="not_applicable", reason=str(exc)))
            if candidates:
                best = select_candidate([r for r, _, _ in candidates])
                winners[model] = next((r, d, s) for r, d, s in candidates if r is best)
        for model, (best, detector, validation_score) in winners.items():
            key = dict(**context, model=model, parameter=best["parameter"], source="control_trained")
            threshold = best["threshold"]
            record(rows, predictions, key, "validation", y_val, validation_score, threshold)
            for split, (frame, y) in splits.items():
                if split in ("train", "validation"):
                    continue
                with measure(resources, **key, phase="evaluation_score", split=split):
                    score = detector.score(prep.transform(frame[names]))
                record(rows, predictions, key, split, y, score, threshold)
                if split == "test" and domain == "real":
                    for name, idx in cohorts.items():
                        record(rows, predictions, key, name, y.iloc[idx], score[idx], threshold)
        print(domain, feature_set, "detectors", len(winners), flush=True)


def prior_comparison(root, domains, cohorts, fingerprint):
    """Import existing ML/WL predictions, checking the same evaluation keys and labels."""
    prior = root / "results/graph_kernels"
    paths = [prior / "comparison.csv", prior / "metrics.csv", prior / "predictions.parquet",
             prior / "audit.json", root / "results/sandwich/predictions.parquet",
             root / "results/sandwich/validation_selection.csv"]
    for path in paths:
        fingerprint[path.relative_to(root).as_posix()] = file_hash(path)
    saved = pd.read_csv(paths[1], float_precision="round_trip")
    picks = pd.read_csv(paths[0], float_precision="round_trip")
    raw = pd.read_parquet(paths[2])
    rows, predictions = [], []
    keys = ["domain", "approach", "model", "representation", "depth", "split"]
    # All historical ML and selected WL variants are retained; mark validation-selected
    # comparison rows for plots and concise summaries without choosing on evaluation data.
    chosen = set(map(tuple, picks[keys].itertuples(index=False, name=None)))
    labels = {}
    for domain, splits in domains.items():
        for split, (_, y) in splits.items():
            labels[domain, split] = pd.Series(y.to_numpy(), index=id_values(y.index))
        if domain == "real":
            y = splits["test"][1]
            for name, idx in cohorts.items():
                labels[domain, name] = pd.Series(y.iloc[idx].to_numpy(), index=id_values(y.index[idx]))
    for key, part in raw.groupby(keys, sort=False):
        domain, approach, model, rep, depth, split = key
        y = labels[domain, split]
        p = part.set_index("tx_id", verify_integrity=True)
        if set(p.index) != set(y.index):
            raise ValueError("Prior ML/WL cohort mismatch")
        p = p.loc[y.index]
        if not np.array_equal(p.label, y):
            raise ValueError("Prior ML/WL label mismatch")
        threshold = p.threshold.unique().item()
        score = p.score.to_numpy()
        old = saved
        for col, value in zip(keys, key):
            old = old[old[col].eq(value)]
        if len(old) != 1:
            raise ValueError("Prior ML/WL metric key mismatch")
        calculated = metrics(y, score, threshold)
        for name in METRICS:
            if not np.isclose(calculated[name], old.iloc[0][name], atol=1e-10, rtol=0,
                              equal_nan=True):
                raise ValueError(f"Prior metric mismatch: {name}")
        meta = dict(domain=domain, feature_set=approach, model=model,
                    representation=rep, depth=depth, source="prior_wl" if rep != "existing" else "prior_ml",
                    selected_comparison=key in chosen, parameter=np.nan)
        rows.append(dict(**meta, split=split, **calculated))
        predictions.append(pd.DataFrame(dict(**meta, split=split, tx_id=y.index,
                                             label=y.to_numpy(), score=score, threshold=threshold,
                                             prediction=(score >= threshold).astype(int))))
    # Sandwich models were trained on synthetic window candidates, not phishing transactions.
    # Use the original validation-selected model per feature set, with its original threshold.
    sand = pd.read_parquet(paths[4])
    sand["tx_id"] = sand.corpus.astype(str) + ":" + sand.candidate.astype(str)
    choices = pd.read_csv(paths[5])
    for choice in choices[choices.scope.isin(SETS)].itertuples(index=False):
        model, fs = choice.model, choice.feature_set
        p0 = sand[(sand.model == model) & (sand.feature_set == fs)]
        for split, (_, y0) in domains["sandwich"].items():
            if split == "train":
                continue
            y = labels["sandwich", split]
            p = p0[p0.split.eq("real" if split.startswith("real_") else split)]
            p = p.set_index("tx_id", verify_integrity=True).loc[y.index]
            if not split.startswith("real_") and not np.array_equal(p.label, y):
                raise ValueError("Prior sandwich label mismatch")
            threshold = p.threshold.unique().item()
            if not np.isclose(threshold, choice.threshold, atol=1e-10, rtol=0):
                raise ValueError("Prior sandwich threshold mismatch")
            score = p.score.to_numpy()
            meta = dict(domain="sandwich", feature_set=fs, model=model, representation="existing",
                        depth=0, source="prior_ml", selected_comparison=True, parameter=np.nan)
            rows.append(dict(**meta, split=split, **metrics(y, score, threshold)))
            predictions.append(pd.DataFrame(dict(**meta, split=split, tx_id=y.index,
                                                 label=y.to_numpy(), score=score, threshold=threshold,
                                                 prediction=(score >= threshold).astype(int))))
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)


def run(root, out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Preserve existing output: {out}")
    rows, predictions, grid, resources, preprocessing = [], [], [], [], []
    with measure(resources, phase="load"):
        domains, sets, fingerprint, protocol = load(root)
        sandwich, sandwich_sets = sandwich_domains(root, fingerprint)
        domains["sandwich"] = sandwich
        membership = root / "results/final_evaluation/membership.parquet"
        fingerprint[membership.relative_to(root).as_posix()] = file_hash(membership)
        cohorts = evaluation_cohorts(root, domains["real"])
        # Include the frozen positive-only novel-group diagnostic separately.
        group = pd.read_parquet(membership)
        y = domains["real"]["test"][1]
        subset = group[group.cohort.eq("unseen_signers_and_groups")]
        if not subset.tx_id.is_unique or not set(subset.tx_id) <= set(y.index):
            raise ValueError("Invalid novel-group cohort")
        if not np.array_equal(y.loc[subset.tx_id], subset.label):
            raise ValueError("Novel-group labels mismatch")
        novel_idx = np.flatnonzero(y.index.isin(subset.tx_id))
    for domain, splits in domains.items():
        run_domain(domain, splits, sandwich_sets if domain == "sandwich" else sets,
                   {**cohorts, "unseen_signers_and_groups": novel_idx}, rows, predictions,
                   grid, resources, preprocessing)
    with measure(resources, phase="prior_comparison"):
        prior, prior_predictions = prior_comparison(root, domains, cohorts, fingerprint)
    table = pd.DataFrame(rows)
    pred = pd.concat(predictions, ignore_index=True)
    val = table[table.split.eq("validation")]
    # Optional cross-set winner per detector for PR/score plots, chosen on validation only.
    picks = val.sort_values(["average_precision", "f1", "feature_set"],
                            ascending=[False, False, True]).groupby(["domain", "model"]).head(1)
    selected = table.merge(picks[["domain", "model", "feature_set"]], on=["domain", "model", "feature_set"])
    summary = pd.concat([selected.assign(representation="existing", selected_comparison=True),
                         prior[prior.selected_comparison]], ignore_index=True)
    for name, digest in fingerprint.items():
        if file_hash(root / name) != digest:
            raise ValueError(f"Input changed: {name}")
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("metrics", table), ("validation_grid", pd.DataFrame(grid)),
                       ("preprocessing", pd.DataFrame(preprocessing)),
                       ("resources", pd.DataFrame(resources)), ("prior_metrics", prior),
                       ("comparison", summary), ("validation_selection", picks)):
        data.to_csv(out / (name + ".csv"), index=False)
    pred.to_parquet(out / "predictions.parquet", index=False)
    prior_predictions.to_parquet(out / "prior_predictions.parquet", index=False)
    cohort_rows = []
    for domain, splits in domains.items():
        for split, (_, y) in splits.items():
            cohort_rows.append(dict(domain=domain, split=split, objects=len(y), positives=int(y.sum()),
                                    controls=int((1-y).sum())))
        if domain == "real":
            y = splits["test"][1]
            for name, idx in {**cohorts, "unseen_signers_and_groups": novel_idx}.items():
                cohort_rows.append(dict(domain=domain, split=name, objects=len(idx),
                                        positives=int(y.iloc[idx].sum()), controls=int((1-y.iloc[idx]).sum())))
    pd.DataFrame(cohort_rows).to_csv(out / "cohorts.csv", index=False)
    (out / "validation.json").write_text(json.dumps(dict(
        protocol=protocol, input_sha256=fingerprint, grid=GRID, cpu_threads=1,
        fit="label-informed control subset; detectors fit without labels; preprocessing control train only",
        selection="validation AP then F1 then smaller parameter; threshold validation F1",
        test_status="reused exploratory splits; no independent external test",
        real_control="unlabeled proxy negatives, not guaranteed normal",
        sandwich="synthetic controls; frozen synthetic split; retrospective real matched and positive-only",
        positive_only="AP, ROC-AUC and MCC unreported; remaining threshold metrics descriptive",
        configurations=len(val), metrics=len(table), candidates=len(grid),
        prior_metrics=len(prior), predictions=len(pred)), indent=2), encoding="utf-8")
    print("Completed", len(val), "configurations;", len(table), "metric rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/anomaly_detection"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.root, args.output)


if __name__ == "__main__":
    main()
