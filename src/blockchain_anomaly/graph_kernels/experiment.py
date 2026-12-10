"""Frozen-split WL study. All new model selection uses validation AP and F1."""

import argparse
import json
from itertools import chain
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)

from ..models.benchmark import choose_threshold, validate_splits
from ..models.data import file_hash, load
from .graphs import read_graphs
from .models import MODELS, fit, model_matrices, numeric_features, predict
from .resources import measure
from .wl import (DEPTHS, REPRESENTATIONS, at_depth, csr_signatures,
                 distinguishability, histograms, raw_signature, vectorize)

PRIOR_SETS = ("baseline", "graph_only", "combined")
SIGNER_COHORTS = ("unseen_train_signers", "unseen_train_validation_signers")
WL_APPROACHES = ("wl", "combined_wl")


def metrics(y, score, threshold):
    y = np.asarray(y)
    score = np.asarray(score)
    if not np.isfinite(score).all() or len(y) != len(score):
        raise ValueError("Invalid model scores")
    pred = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    two_classes = len(set(y)) == 2
    return dict(
        objects=len(y), positives=int(y.sum()), threshold=float(threshold),
        average_precision=float(average_precision_score(y, score)) if two_classes else np.nan,
        roc_auc=float(roc_auc_score(y, score)) if two_classes else np.nan,
        precision=float(precision_score(y, pred, zero_division=0)),
        recall=float(recall_score(y, pred, zero_division=0)),
        f1=float(f1_score(y, pred, zero_division=0)),
        mcc=float(matthews_corrcoef(y, pred)) if two_classes else np.nan,
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
    )


def evaluation_cohorts(root, real):
    membership = pd.read_parquet(root / "results/final_evaluation/membership.parquet")
    test = real["test"][1]
    cohorts = {}
    for name in SIGNER_COHORTS:
        subset = membership.loc[membership.cohort.eq(name), ["tx_id", "label"]]
        if not subset.tx_id.is_unique or not set(subset.tx_id) <= set(test.index):
            raise ValueError("Invalid frozen signer cohort")
        if not np.array_equal(test.loc[subset.tx_id].to_numpy(), subset.label.to_numpy()):
            raise ValueError("Signer cohort label mismatch")
        cohorts[name] = np.flatnonzero(test.index.isin(subset.tx_id))
        if set(test.iloc[cohorts[name]].unique()) != {0, 1}:
            raise ValueError("Expected two-class signer cohort")
    return cohorts


def record_scores(rows, predictions, key, split, ids, y, score, threshold):
    rows.append(dict(**key, split=split, **metrics(y, score, threshold)))
    predictions.append(pd.DataFrame(dict(
        **key, split=split, tx_id=ids, label=np.asarray(y),
        score=np.asarray(score), threshold=threshold,
        prediction=(np.asarray(score) >= threshold).astype(int),
    )))


def evaluate_scores(rows, predictions, key, split, y, score, threshold, cohorts):
    record_scores(rows, predictions, key, split, y.index, y, score, threshold)
    if split == "test" and key["domain"] == "real":
        for name, idx in cohorts.items():
            record_scores(rows, predictions, key, name, y.index[idx], y.iloc[idx],
                          np.asarray(score)[idx], threshold)


def frozen_comparison(root, domains, cohorts, rows, predictions, resources):
    """Reuse previously saved predictions on exactly the same frozen splits."""
    saved = pd.read_csv(root / "results/models/metrics.csv", float_precision="round_trip")
    pred = pd.read_parquet(root / "results/models/predictions.parquet")
    fits = pd.read_csv(root / "results/models/fit_log.csv")
    pred = pred[pred.feature_set.isin(PRIOR_SETS)]
    saved = saved[saved.feature_set.isin(PRIOR_SETS)]
    for (domain, approach, model), group in saved.groupby(["domain", "feature_set", "model"]):
        key = dict(domain=domain, approach=approach, model=model,
                   representation="existing", depth=0, score_type="probability",
                   source="frozen_predictions")
        threshold = group.loc[group.split.eq("validation"), "threshold"].item()
        for split, (_, y) in domains[domain].items():
            if split == "train":
                continue
            old = group[group.split.eq(split)].iloc[0]
            p = pred[(pred.domain == domain) & (pred.feature_set == approach)
                     & (pred.model == model) & (pred.split == split)]
            p = p.set_index("tx_id", verify_integrity=True)
            if set(p.index) != set(y.index):
                raise ValueError("Frozen prediction keys mismatch")
            p = p.loc[y.index]
            if not np.array_equal(p.label, y):
                raise ValueError("Frozen prediction label mismatch")
            score = p.probability.to_numpy()
            computed = metrics(y, score, threshold)
            for metric in ("average_precision", "roc_auc", "precision", "recall",
                           "f1", "mcc", "tn", "fp", "fn", "tp"):
                if not np.isclose(computed[metric], old[metric], atol=1e-9, rtol=0):
                    raise ValueError(f"Prior metric mismatch: {domain} {approach} {metric}")
            evaluate_scores(rows, predictions, key, split, y, score, threshold, cohorts)
        prior_fit = fits[(fits.domain == domain) & (fits.feature_set == approach)
                         & (fits.model == model)].iloc[0]
        resources.append(dict(**key, phase="historical_fit", seconds=prior_fit.seconds,
                              model_features=prior_fit.features,
                              rss_start_mib=np.nan, rss_peak_mib=np.nan,
                              rss_increase_mib=np.nan))


def compute_counts(root, paths, splits, representation):
    ids = [tx for _, y in splits.values() for tx in y.index]
    result = {}
    for tx_id, nodes, edges in read_graphs(root, paths, ids):
        result[tx_id] = histograms(nodes, edges, representation, max(DEPTHS))
    if set(result) != set(ids):
        raise ValueError("Graph count keys mismatch")
    return {split: [result[tx] for tx in y.index] for split, (_, y) in splits.items()}


def add_distinguishability(rows, domain, representation, depth, docs, matrices, splits):
    for view, signatures in (
        ("raw_wl", {name: [raw_signature(doc) for doc in values]
                    for name, values in docs.items()}),
        ("train_projected_wl", {name: csr_signatures(mat)
                                for name, mat in matrices.items()}),
    ):
        for split, sig in signatures.items():
            rows.append(dict(domain=domain, representation=representation, depth=depth,
                             view=view, split=split,
                             **distinguishability(sig, splits[split][1])))
        rows.append(dict(domain=domain, representation=representation, depth=depth,
                         view=view, split="all_research",
                         **distinguishability(chain.from_iterable(signatures.values()),
                                             chain.from_iterable(y for _, y in splits.values()))))


def validate_candidate(candidate):
    # Tie breaking is deterministic and independent of any test cohort.
    return (candidate["average_precision"], candidate["f1"],
            -candidate["depth"], -REPRESENTATIONS.index(candidate["representation"]))


def run_domain(root, domain, splits, paths, combined_names, cohorts,
               rows, predictions, grid, collision_rows, vocabulary, resources):
    validate_splits({name: y for name, (_, y) in splits.items()})
    with measure(resources, domain=domain, phase="numeric_preprocessing"):
        scaled, raw = numeric_features(splits, combined_names)
    best = {}
    for representation in REPRESENTATIONS:
        with measure(resources, domain=domain, representation=representation,
                     phase="wl_extraction"):
            counts = compute_counts(root, paths, splits, representation)
        for depth in DEPTHS:
            key = dict(domain=domain, representation=representation, depth=depth)
            with measure(resources, **key, phase="vectorization"):
                docs = {split: [at_depth(c, depth) for c in values]
                        for split, values in counts.items()}
                encoder, matrices = vectorize(docs["train"],
                    {name: values for name, values in docs.items() if name != "train"})
                norms = {split: np.sqrt([sum(v*v for v in doc.values()) for doc in values])
                         for split, values in docs.items()}
                for split, mat in matrices.items():
                    total = sum(sum(doc.values()) for doc in docs[split])
                    kept = int(mat.sum())
                    vocabulary.append(dict(**key, split=split,
                        features=len(encoder.vocabulary_), objects=mat.shape[0],
                        nnz=mat.nnz, csr_bytes=mat.data.nbytes+mat.indices.nbytes+mat.indptr.nbytes,
                        dropped_count_mass=total-kept, total_count_mass=total))
            if domain != "real":
                with measure(resources, **key, phase="distinguishability"):
                    add_distinguishability(collision_rows, domain, representation,
                                           depth, docs, matrices, splits)
            for model in MODELS:
                for approach in WL_APPROACHES:
                    model_key = dict(**key, model=model, approach=approach,
                                     score_type="margin" if model == "svm" else "probability",
                                     source="new_fit")
                    numeric = None
                    if approach == "combined_wl":
                        numeric = raw if model == "catboost" else scaled
                    with measure(resources, **model_key, phase="fit_validation"):
                        x = model_matrices(matrices, model, numeric, norms=norms)
                        estimator, status = fit(model, x["train"], splits["train"][1])
                        val_score = predict(estimator, x["validation"])
                        threshold = choose_threshold(splits["validation"][1], val_score)
                        m = metrics(splits["validation"][1], val_score, threshold)
                    candidate = dict(**model_key, fit_status=status,
                                     model_features=x["train"].shape[1], **m)
                    resources[-1]["model_features"] = x["train"].shape[1]
                    grid.append(candidate)
                    group = (approach, model)
                    if group not in best or (
                        validate_candidate(candidate) > validate_candidate(best[group][0])
                    ):
                        best[group] = (candidate, estimator, x, val_score)
            print(f"{domain} {representation} h={depth} features={len(encoder.vocabulary_)}",
                  flush=True)
        del counts
    for candidate, estimator, x, val_score in best.values():
        candidate["selected"] = True
        key = {name: candidate[name] for name in (
            "domain", "approach", "model", "representation", "depth", "score_type", "source")}
        threshold = candidate["threshold"]
        for split, (_, y) in splits.items():
            if split == "train":
                continue
            with measure(resources, **key, phase="selected_evaluation", split=split):
                score = val_score if split == "validation" else predict(estimator, x[split])
                evaluate_scores(rows, predictions, key, split, y, score, threshold, cohorts)
    print(f"Completed {domain}: {len(best)} selected configurations", flush=True)


def save_outputs(out, rows, predictions, grid, collisions, vocabulary, resources):
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(grid).assign(selected=lambda df: df.selected.eq(True) if "selected" in df
                              else False).to_csv(out / "validation_grid.csv", index=False)
    pd.DataFrame(collisions).to_csv(out / "distinguishability.csv", index=False)
    pd.DataFrame(vocabulary).to_csv(out / "vocabulary.csv", index=False)
    pd.DataFrame(resources).to_csv(out / "resources.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(out / "predictions.parquet", index=False)


def run(root, out):
    from .plots import make_plots

    start = perf_counter()
    domains, frozen, fingerprint, protocol = load(root)
    cohorts = evaluation_cohorts(root, domains["real"])
    state = json.loads(
        (root / "results/features/feature_validation.json").read_text(encoding="utf-8")
    )
    corpora = sorted({
        item["corpus"] for item in state["corpora"]
        if item["mode"] == "full" and item["corpus"] not in ("research", "independent")
    })
    if not corpora:
        raise ValueError("No frozen synthetic graph corpora")
    paths = {"real": [root / "data/graphs/research/full"],
             "synthetic": [root / "data/graphs" / name / "full" for name in corpora]}
    for p in chain.from_iterable(paths.values()):
        for name in ("edges.parquet", "transactions.parquet"):
            f = p / name
            fingerprint[f.relative_to(root).as_posix()] = file_hash(f)
    for name in ("results/final_evaluation/membership.parquet", "results/models/metrics.csv",
                 "results/models/predictions.parquet", "results/models/fit_log.csv"):
        fingerprint[name] = file_hash(root / name)
    out.mkdir(parents=True, exist_ok=False)
    rows, predictions, grid, collisions, vocabulary, resources = [], [], [], [], [], []
    frozen_comparison(root, domains, cohorts, rows, predictions, resources)
    for domain, splits in domains.items():
        run_domain(root, domain, splits, paths["real" if domain == "real" else "synthetic"],
                   frozen["combined"], cohorts, rows, predictions, grid, collisions,
                   vocabulary, resources)
        save_outputs(out, rows, predictions, grid, collisions, vocabulary, resources)
    if any(file_hash(root / name) != digest for name, digest in fingerprint.items()):
        raise ValueError("Frozen input changed during experiment")
    make_plots(out)
    manifest = dict(
        status="complete", input_sha256=fingerprint, frozen_protocol=protocol,
        graph_scope="one full observed transaction multigraph, including its anchor vertex",
        representations=list(REPRESENTATIONS), depths=list(DEPTHS),
        wl_initial_round_included=True, dictionary="train only",
        labels="constant or node type; relation plus incidence direction only in directed view",
        coloring="SHA-256 of canonical signatures; theoretical hash collisions possible",
        svm="LinearSVC squared hinge C=1 on exact normalized train-coordinate WL feature map",
        logistic_regression="C=1, normalized WL counts, combined numeric train standardization",
        catboost="60 iterations, depth 5, lr .1, rsm .5, border_count 16; raw WL counts;"
                 " train df >=2, maximum 4096 by train document frequency",
        selection="validation AP, F1, then lower depth and declared representation order;"
                  " F1-optimal validation threshold; no test/held_out selection",
        test_status="reused exploratory evaluation, not an independent new test",
        distinguishability="empirical majority-class bound per exact raw/projected histogram;"
                           " equal WL histograms do not establish graph isomorphism",
        prior="frozen benchmark predictions, historical fit time; prior RAM not recorded",
        sample_rss_interval_seconds=0.05, available_ram_mib=psutil.virtual_memory().available/2**20,
        dense_gram_allocated=False,
        dense_gram_estimate_mib={domain: len(splits["train"][1])**2*8/2**20
                                 for domain, splits in domains.items()},
        total_seconds=perf_counter()-start, metric_rows=len(rows),
        validation_candidates=len(grid), selected=sum(bool(r.get("selected")) for r in grid),
        distinguishability_rows=len(collisions), resource_rows=len(resources),
        input_hashes_verified=len(fingerprint),
    )
    (out / "validation.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("metric_rows", "validation_candidates",
          "selected", "distinguishability_rows", "total_seconds")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/graph_kernels"))
    args = parser.parse_args()
    run(args.root, args.output)


if __name__ == "__main__":
    main()
