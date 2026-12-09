"""Fixed-parameter ML comparison with validation-only decision thresholds."""
import argparse
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import file_hash, load

SEED = 42
THREADS = 2


def model_factories():
    factories = {
        "logistic_regression": lambda: LogisticRegression(max_iter=2000, random_state=SEED),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=150, random_state=SEED, n_jobs=1),
    }
    optional = {
        "catboost": ("catboost", lambda m: m.CatBoostClassifier(
            iterations=200, depth=6, learning_rate=.05, random_seed=SEED,
            verbose=False, allow_writing_files=False, thread_count=THREADS)),
        "xgboost": ("xgboost", lambda m: m.XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=.05, random_state=SEED,
            n_jobs=THREADS, tree_method="hist", eval_metric="logloss")),
        "lightgbm": ("lightgbm", lambda m: m.LGBMClassifier(
            n_estimators=200, learning_rate=.05, random_state=SEED,
            n_jobs=THREADS, verbosity=-1, deterministic=True, force_col_wise=True)),
    }
    for name, (module, factory) in optional.items():
        try:
            mod = importlib.import_module(module)
        except ImportError:
            continue
        factories[name] = lambda mod=mod, factory=factory: factory(mod)
    return factories


def matrix(frame, names, missingness=False):
    selected = frame.loc[:, names]
    if missingness:
        return selected.isna().to_numpy(dtype=np.float64)
    values = selected.apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    if np.isinf(values).any():
        raise ValueError("Infinite feature")
    return values


def validate_splits(splits):
    if not {"train", "validation", "test"}.issubset(splits):
        raise ValueError("Required split absent")
    seen = set()
    for name, y in splits.items():
        if not y.index.is_unique or seen.intersection(y.index):
            raise ValueError("Object overlap between splits")
        if set(y.unique()) != {0, 1}:
            raise ValueError(f"{name} must contain both classes")
        seen.update(y.index)


def fit_model(name, factory, x, y):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    transformed = imputer.fit_transform(x)
    constant = bool(np.all(np.ptp(transformed, axis=0) == 0))
    if constant:
        estimator = DummyClassifier(strategy="prior")
        status = "constant_prior"
    else:
        estimator = factory()
        status = "trained"
    steps = [("imputer", imputer)]
    if name == "logistic_regression":
        steps.append(("scale", StandardScaler()))
    steps.append(("classifier", estimator))
    pipeline = Pipeline(steps).fit(x, y)
    return pipeline, status


def choose_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f = np.divide(2 * precision[:-1] * recall[:-1], precision[:-1] + recall[:-1],
                  out=np.zeros(len(thresholds)), where=precision[:-1]+recall[:-1] > 0)
    # Highest threshold among equal validation F1 values.
    return float(thresholds[np.flatnonzero(f == f.max())[-1]])


def scores(y, p, threshold):
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(average_precision=average_precision_score(y, p), roc_auc=roc_auc_score(y, p),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0), mcc=matthews_corrcoef(y, pred),
                brier=brier_score_loss(y, p), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                objects=len(y), positives=int(np.sum(y)), threshold=threshold)


def importance(pipeline, names):
    estimator = pipeline.named_steps["classifier"]
    if hasattr(estimator, "coef_"):
        values = np.abs(estimator.coef_[0])
        method = "absolute_standardized_coefficient"
    elif hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
        method = "native_feature_importance"
    else:
        return []
    return [dict(feature=name, importance=float(value), method=method)
            for name, value in zip(names, values, strict=True)]


def best_validation(rows):
    return min(rows, key=lambda r: (-r["average_precision"], r["model"], r["feature_set"]))


def run(root, out):
    started = perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    domains, sets, fingerprint, protocol = load(root)
    factories = model_factories()
    metrics, predictions, selections, importances, cohort, fit_log = [], [], [], [], [], []
    for domain, splits in domains.items():
        validate_splits({key: y for key, (_, y) in splits.items()})
        for split, (_, y) in splits.items():
            cohort.append(dict(domain=domain, split=split, objects=len(y),
                               positives=int(y.sum()), controls=int((1-y).sum())))
        fitted = {}
        matrices = {}
        for feature_set, names in sets.items():
            diagnostic = feature_set == "missingness_diagnostic"
            x_train = matrix(splits["train"][0], names, diagnostic)
            x_val = matrix(splits["validation"][0], names, diagnostic)
            y_train = splits["train"][1].to_numpy()
            y_val = splits["validation"][1].to_numpy()
            matrices[feature_set] = (names, diagnostic)
            for model, factory in factories.items():
                begin = perf_counter()
                pipeline, status = fit_model(model, factory, x_train, y_train)
                p = pipeline.predict_proba(x_val)[:, 1]
                threshold = choose_threshold(y_val, p)
                key = (feature_set, model)
                fitted[key] = (pipeline, threshold, status)
                row = dict(domain=domain, feature_set=feature_set, model=model,
                           fit_status=status, split="validation", **scores(y_val, p, threshold))
                metrics.append(row)
                fit_log.append(dict(domain=domain, feature_set=feature_set, model=model,
                                    fit_status=status, seconds=perf_counter()-begin,
                                    features=len(names)))
                predictions.append(pd.DataFrame(dict(
                    domain=domain, feature_set=feature_set, model=model, split="validation",
                    tx_id=splits["validation"][1].index, label=y_val, probability=p,
                    prediction=(p >= threshold).astype(int))))
        # Freeze every selection from validation before evaluating any test labels.
        val_rows = [r for r in metrics if r["domain"] == domain and r["split"] == "validation"]
        regular = [r for r in val_rows if r["feature_set"] != "missingness_diagnostic"]
        overall = best_validation(regular)
        for feature_set in sets:
            winner = best_validation([r for r in val_rows if r["feature_set"] == feature_set])
            selections.append(dict(domain=domain, scope=feature_set, **{
                k: winner[k] for k in ("feature_set", "model", "average_precision", "threshold")}))
        selections.append(dict(domain=domain, scope="overall", **{
            k: overall[k] for k in ("feature_set", "model", "average_precision", "threshold")}))
        key = (overall["feature_set"], overall["model"])
        importances.extend(dict(domain=domain, feature_set=key[0], model=key[1], **r)
                           for r in importance(fitted[key][0], sets[key[0]]))
        for split in ("test", "held_out"):
            if split not in splits:
                continue
            frame, y = splits[split]
            for feature_set, (names, diagnostic) in matrices.items():
                x = matrix(frame, names, diagnostic)
                for model in factories:
                    pipeline, threshold, status = fitted[(feature_set, model)]
                    p = pipeline.predict_proba(x)[:, 1]
                    metrics.append(dict(domain=domain, feature_set=feature_set, model=model,
                                        fit_status=status, split=split,
                                        **scores(y.to_numpy(), p, threshold)))
                    predictions.append(pd.DataFrame(dict(
                        domain=domain, feature_set=feature_set, model=model, split=split,
                        tx_id=y.index, label=y.to_numpy(), probability=p,
                        prediction=(p >= threshold).astype(int))))
        print(f"{domain}: {len(fitted)} configurations; validation winner "
              f"{overall['model']}/{overall['feature_set']} "
              f"AP={overall['average_precision']:.4f}", flush=True)

    table = pd.DataFrame(metrics)
    pred = pd.concat(predictions, ignore_index=True)
    # Every comparison uses exactly the same ordered IDs and labels per domain/split.
    for (_, _), group in pred.groupby(["domain", "split"], sort=False):
        reference = None
        for _, part in group.groupby(["feature_set", "model"], sort=False):
            keys = part[["tx_id", "label"]].reset_index(drop=True)
            if reference is None:
                reference = keys
            else:
                pd.testing.assert_frame_equal(reference, keys)
    measures = ["average_precision", "roc_auc", "precision", "recall", "f1", "mcc", "brier"]
    base = table.loc[table.feature_set.eq("baseline"),
                     ["domain", "split", "model"] + measures]
    delta = table.loc[~table.feature_set.isin(["baseline", "missingness_diagnostic"])].merge(
        base, on=["domain", "split", "model"], suffixes=("", "_baseline"), validate="many_to_one")
    for measure in measures:
        delta["delta_" + measure] = delta[measure] - delta[measure + "_baseline"]
    for path, digest in fingerprint.items():
        if file_hash(root / path) != digest:
            raise ValueError(f"Upstream input changed: {path}")
    table.to_csv(out / "metrics.csv", index=False)
    pred.to_parquet(out / "predictions.parquet", index=False)
    delta.to_csv(out / "graph_uplift.csv", index=False)
    pd.DataFrame(selections).to_csv(out / "validation_selection.csv", index=False)
    pd.DataFrame(importances).to_csv(out / "feature_importance.csv", index=False)
    pd.DataFrame(cohort).to_csv(out / "cohorts.csv", index=False)
    pd.DataFrame(fit_log).to_csv(out / "fit_log.csv", index=False)
    versions = {"sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}
    for model in ("catboost", "xgboost", "lightgbm"):
        if model in factories:
            versions[model] = importlib.import_module(model).__version__
    manifest = dict(seed=SEED, threads=THREADS, versions=versions,
                    parameters={k: v().get_params() for k, v in factories.items()},
                    feature_sets=sets, real_protocol=protocol,
                    input_sha256=fingerprint, upstream_unchanged=True, identical_cohorts=True,
                    train_only_preprocessing=True, selection="validation AP; ties by model/set name",
                    threshold="maximum validation F1; highest threshold on ties",
                    missingness="isna indicators only, no values or technical counts",
                    constant_prior="all imputed training columns constant; explicitly use train prior",
                    synthetic="separate AAT/ISA/STMT matched scenario controls; exclude other families",
                    real="positive versus unlabeled controls; participant overlap",
                    configurations=len(fit_log), metric_rows=len(table),
                    constant_prior_fits=sum(r["fit_status"] == "constant_prior" for r in fit_log),
                    elapsed_seconds=perf_counter()-started)
    clean = json.loads(json.dumps(manifest, default=str), parse_constant=lambda value: value)
    (out / "benchmark_validation.json").write_text(
        json.dumps(clean, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("configurations", "metric_rows",
                                             "constant_prior_fits", "elapsed_seconds")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/models"))
    args = parser.parse_args()
    run(args.root, args.output)


if __name__ == "__main__":
    main()
