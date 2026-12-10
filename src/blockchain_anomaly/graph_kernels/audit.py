"""Audit saved WL experiments and measure selected historical baseline replays."""

import argparse
import json
import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ..models.benchmark import fit_model, matrix, model_factories
from ..models.data import file_hash, load
from .experiment import PRIOR_SETS, SIGNER_COHORTS
from .resources import measure
from .wl import DEPTHS, REPRESENTATIONS

KEY = ["domain", "approach", "model", "representation", "depth", "split"]


def audit_cohorts(root, real):
    """Independently check the frozen signer cohorts from observed account rows."""
    file = root / "data/processed/research/transaction_accounts.parquet"
    labels = pd.concat([y for _, y in real.values()])
    with duckdb.connect(config={"threads": 2, "memory_limit": "512MB"}) as db:
        db.register("ids", pd.DataFrame({"tx_id": labels.index}))
        accounts = db.execute(
            """SELECT a.tx_id, a.account_id FROM read_parquet(?) a
               JOIN ids i USING(tx_id) WHERE a.signer IS TRUE""", [str(file)]
        ).df()
    signers = accounts.groupby("tx_id").account_id.agg(list).to_dict()
    train = real["train"][1].index
    validation = real["validation"][1].index
    test = real["test"][1].index
    membership = pd.read_parquet(root / "results/final_evaluation/membership.parquet")
    result = {}
    for name, reference in zip(SIGNER_COHORTS, (train, train.union(validation)), strict=True):
        seen = {account for tx in reference for account in signers.get(tx, [])
                if pd.notna(account)}
        eligible = {tx for tx in test if signers.get(tx)
                    and all(pd.notna(a) and a not in seen for a in signers[tx])}
        expected = set(membership.loc[membership.cohort.eq(name), "tx_id"])
        if eligible != expected:
            raise ValueError(f"Signer membership mismatch: {name}")
        result[name] = len(eligible)
    return result


def audited_metrics(y, score, threshold):
    pred = score >= threshold
    actual = y.astype(bool)
    tp = int((pred & actual).sum())
    tn = int((~pred & ~actual).sum())
    fp = int((pred & ~actual).sum())
    fn = int((~pred & actual).sum())

    def div(a, b):
        return a/b if b else 0.0

    return dict(
        objects=len(y), positives=int(y.sum()), tn=tn, fp=fp, fn=fn, tp=tp,
        average_precision=average_precision_score(y, score), roc_auc=roc_auc_score(y, score),
        precision=div(tp, tp+fp), recall=div(tp, tp+fn),
        f1=div(2*tp, 2*tp+fp+fn),
        mcc=div(tp*tn-fp*fn, math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))),
    )


def audit_threshold(y, score):
    """Evaluate F1 at each distinct score by cumulative class counts."""
    order = np.argsort(-score, kind="stable")
    s = score[order]
    tp = np.cumsum(y[order])
    end = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s)-1]
    f1 = 2*tp[end]/(end+1+y.sum())
    return float(s[end[np.argmax(f1)]])


def audit_outputs(root, out, domains):
    table = pd.read_csv(out / "metrics.csv", float_precision="round_trip")
    grid = pd.read_csv(out / "validation_grid.csv", float_precision="round_trip")
    predictions = pd.read_parquet(out / "predictions.parquet")
    if table.duplicated(KEY).any() or predictions.duplicated([*KEY, "tx_id"]).any():
        raise ValueError("Duplicate evaluation rows")
    if len(grid) != 4*3*4*3*2 or int(grid.selected.sum()) != 24:
        raise ValueError("Incomplete validation grid")
    sorted_grid = grid.assign(rep_order=grid.representation.map(
        dict(zip(REPRESENTATIONS, range(len(REPRESENTATIONS))))))
    ranks = sorted_grid.sort_values(
        ["average_precision", "f1", "depth", "rep_order"],
        ascending=[False, False, True, True])
    expected = set(ranks.drop_duplicates(["domain", "approach", "model"]).index)
    if expected != set(grid.index[grid.selected]):
        raise ValueError("Validation selection mismatch")
    cohorts = audit_cohorts(root, domains["real"])
    membership = pd.read_parquet(root / "results/final_evaluation/membership.parquet")
    grouped = predictions.groupby(KEY, sort=False)
    if len(grouped) != len(table):
        raise ValueError("Metric/prediction group count mismatch")
    for row in table.to_dict("records"):
        key = tuple(row[k] for k in KEY)
        p = grouped.get_group(key)
        domain, approach, model, rep, depth, split = key
        expected_y = domains[domain]["test" if split in SIGNER_COHORTS else split][1]
        if split in SIGNER_COHORTS:
            ids = membership.loc[membership.cohort.eq(split), "tx_id"]
            expected_y = expected_y.loc[ids]
        if set(expected_y.index) != set(p.tx_id) or not np.array_equal(
                expected_y.loc[p.tx_id].to_numpy(), p.label.to_numpy()):
            raise ValueError(f"Frozen evaluation keys or labels differ: {key}")
        y = p.label.to_numpy()
        score = p.score.to_numpy()
        threshold = row["threshold"]
        if not np.isfinite(score).all() or not np.all(p.threshold == threshold):
            raise ValueError("Invalid saved threshold or scores")
        if not np.array_equal((score >= threshold).astype(int), p.prediction):
            raise ValueError("Prediction threshold mismatch")
        computed = audited_metrics(y, score, threshold)
        for name, value in computed.items():
            if not np.isclose(value, row[name], atol=1e-9, rtol=0):
                raise ValueError(f"Metric mismatch: {key} {name}")
        if split == "validation" and not np.isclose(
                threshold, audit_threshold(y, score), rtol=0, atol=1e-10):
            # Equal-F1 ties can differ by one floating point rounding operation.
            if not np.isclose(computed["f1"], audited_metrics(
                    y, score, audit_threshold(y, score))["f1"], rtol=0, atol=1e-12):
                raise ValueError(f"Non-optimal validation threshold: {key}")
        if approach not in PRIOR_SETS:
            candidate = grid[(grid.domain == domain) & (grid.approach == approach)
                             & (grid.model == model) & grid.selected]
            if len(candidate) != 1 or candidate.representation.item() != rep or (
                    candidate.depth.item() != depth or candidate.threshold.item() != threshold):
                raise ValueError("Exploratory metric does not use selected configuration")
    col = pd.read_csv(out / "distinguishability.csv")
    if len(col) != 3*3*4*2*5:
        raise ValueError("Incomplete distinguishability study")
    if not np.allclose(col.accuracy_upper_bound,
                       1-col.unavoidable_errors/col.objects):
        raise ValueError("Invalid distinguishability bound")
    for _, group in col.groupby(["domain", "representation", "view", "split"]):
        group = group.sort_values("depth")
        if list(group.depth) != list(DEPTHS) or np.any(
                np.diff(group.unique_representations) < 0) or np.any(
                np.diff(group.unavoidable_errors) > 0):
            raise ValueError("Cumulative WL refinement monotonicity failed")
    vocab = pd.read_csv(out / "vocabulary.csv")
    if len(vocab) != 12*15 or not (vocab.loc[vocab.split.eq("train"),
                                          "dropped_count_mass"] == 0).all():
        raise ValueError("Invalid train vocabulary coverage")
    if (vocab.dropped_count_mass < 0).any():
        raise ValueError("Invalid dropped WL count mass")
    resources = pd.read_csv(out / "resources.csv")
    new = resources[resources.phase.eq("fit_validation")]
    if len(new) != len(grid) or not (new.rss_peak_mib >= new.rss_start_mib).all():
        raise ValueError("Invalid resource measurement")
    return dict(metrics_recomputed=len(table), predictions_checked=len(predictions),
                validation_candidates=len(grid), selected_candidates=int(grid.selected.sum()),
                selected_convergence_warnings=int((grid.selected & grid.fit_status.eq(
                    "convergence_warning")).sum()), collision_rows_checked=len(col),
                vocabulary_rows_checked=len(vocab), signer_cohorts=cohorts)


def replay_baselines(out, domains, sets):
    """Time/RSS of the validation-selected historical classifiers, not a new test."""
    comparison = pd.read_csv(out / "comparison.csv")
    selected = comparison[(comparison.split == "validation")
                          & comparison.approach.isin(PRIOR_SETS)]
    pred = pd.read_parquet(out / "predictions.parquet")
    factories = model_factories()
    rows = []
    for row in selected.to_dict("records"):
        domain, approach, model = (row[k] for k in ("domain", "approach", "model"))
        train, y = domains[domain]["train"]
        val, yv = domains[domain]["validation"]
        names = sets[approach]
        with measure(rows, domain=domain, approach=approach, model=model,
                     phase="historical_validation_selected_replay"):
            fitted, status = fit_model(model, factories[model], matrix(train, names), y)
            p = fitted.predict_proba(matrix(val, names))[:, 1]
        old = pred[(pred.domain == domain) & (pred.approach == approach)
                   & (pred.model == model) & (pred.split == "validation")]
        saved = old.set_index("tx_id").loc[yv.index, "score"].to_numpy()
        rows[-1].update(model_features=len(names), fit_status=status,
                        max_abs_validation_score_difference=float(np.max(np.abs(p-saved))),
                        scores_match=bool(np.allclose(p, saved, atol=1e-9, rtol=0)))
        print(f"Replayed {domain} {approach} {model}", flush=True)
    pd.DataFrame(rows).to_csv(out / "baseline_resources.csv", index=False)
    return len(rows), sum(r["scores_match"] for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/graph_kernels"))
    args = parser.parse_args()
    manifest = json.loads((args.output / "validation.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("Experiment is incomplete")
    for name, digest in manifest["input_sha256"].items():
        if file_hash(args.root / name) != digest:
            raise ValueError(f"Frozen input changed: {name}")
    domains, sets, _, _ = load(args.root)
    audit = audit_outputs(args.root, args.output, domains)
    count, matched = replay_baselines(args.output, domains, sets)
    audit.update(baseline_replays=count, baseline_validation_scores_match=matched,
                 signer_source_sha256=file_hash(
                     args.root / "data/processed/research/transaction_accounts.parquet"))
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
