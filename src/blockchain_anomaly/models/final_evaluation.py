"""Frozen real-model evaluation with participant-disjoint diagnostic cohorts."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

from .benchmark import choose_threshold, scores
from .data import file_hash
from .robustness import MODELS

SETS = ("baseline", "common_baseline", "shared_dedup_graph",
        "strict_baseline", "strict_dedup_graph")
PAIRS = (("common_baseline", "shared_dedup_graph"),
         ("strict_baseline", "strict_dedup_graph"))


def group_summary(frame):
    return frame.groupby("group").agg(
        objects=("label", "size"), positives=("label", "sum"),
        slot_min=("slot", "min"), slot_max=("slot", "max")
    ).assign(controls=lambda x: x.objects-x.positives)


def signer_cohort(test, accounts, reference):
    """Require observed signers, all known as addresses and none seen in reference."""
    signed = accounts[accounts.signer.fillna(False)]
    seen = set(signed.loc[signed.tx_id.isin(reference), "account_id"].dropna())
    eligible = signed[signed.tx_id.isin(test)].groupby("tx_id").account_id.agg(
        lambda x: bool(x.notna().all() and not set(x).intersection(seen)))
    return test.intersection(eligible.index[eligible])


def evaluate(y, probability, threshold):
    if not len(y):
        return dict(objects=0, positives=0, threshold=threshold, average_precision=np.nan,
                    roc_auc=np.nan, precision=np.nan, recall=np.nan, f1=np.nan,
                    mcc=np.nan, tn=0, fp=0, fn=0, tp=0)
    if len(set(y)) == 2:
        return scores(y, probability, threshold)
    pred = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(objects=len(y), positives=int(y.sum()), threshold=threshold,
                average_precision=np.nan, roc_auc=np.nan, mcc=np.nan,
                precision=precision_score(y, pred, zero_division=np.nan),
                recall=recall_score(y, pred, zero_division=np.nan),
                f1=f1_score(y, pred, zero_division=np.nan),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def run(root, out):
    analysis = root / "results/feature_analysis"
    prior = root / "results/transferability"
    inputs = [analysis / "splits.parquet",
              root / "data/processed/research/transaction_accounts.parquet",
              prior / "predictions.parquet", prior / "fit_log.csv",
              prior / "validation.json"]
    hashes = {p.relative_to(root).as_posix(): file_hash(p) for p in inputs}
    manifest = json.loads(inputs[-1].read_text(encoding="utf-8"))
    assert manifest["audit"]["metrics_recomputed"] == 666
    for path, digest in manifest["input_sha256"].items():
        assert file_hash(root / path) == digest, path
    frame = pd.read_parquet(inputs[0]).set_index("tx_id", verify_integrity=True)
    assert set(frame.label.unique()) == {0, 1} and frame.group.notna().all()
    accounts = pd.read_parquet(inputs[1], columns=["tx_id", "account_id", "signer"])
    accounts = accounts[accounts.tx_id.isin(frame.index)]
    groups = group_summary(frame)
    control_groups = int(groups.controls.gt(0).sum())
    assert control_groups < 3, "Reassess feasibility: group-count obstruction absent"
    splits = {name: frame.index[frame.analysis_split.eq(name)]
              for name in ("train", "validation", "test")}
    train, val, test = (splits[n] for n in splits)
    assert frame.loc[train, "slot"].max() < frame.loc[val, "slot"].min()
    assert frame.loc[val, "slot"].max() < frame.loc[test, "slot"].min()
    ref = train.union(val)
    unseen = signer_cohort(test, accounts, ref)
    novel_group = test[~frame.loc[test, "group"].isin(frame.loc[ref, "group"])]
    cohorts = {**splits, "unseen_train_signers": signer_cohort(test, accounts, train),
               "unseen_train_validation_signers": unseen,
               "unseen_train_validation_groups": novel_group,
               "unseen_signers_and_groups": unseen.intersection(novel_group)}
    cohorts = {k: v for k, v in cohorts.items() if k != "train"}
    summaries, overlap, membership = [], [], []

    def participants(ids, signers=False):
        part = accounts[accounts.tx_id.isin(ids)]
        if signers:
            part = part[part.signer.fillna(False)]
        return set(part.account_id.dropna())

    for name, ids in {"train": train, **cohorts}.items():
        part = frame.loc[ids]
        gs = group_summary(part)
        summaries.append(dict(cohort=name, objects=len(part), positives=int(part.label.sum()),
                              controls=int(part.label.eq(0).sum()), groups=len(gs),
                              control_groups=int(gs.controls.gt(0).sum()),
                              positive_groups=int(gs.positives.gt(0).sum()),
                              accounts=len(participants(ids)), signers=len(participants(ids, True)),
                              slot_min=part.slot.min(), slot_max=part.slot.max(),
                              family_counts=json.dumps(part.family.value_counts().to_dict())))
        membership.append(part[["group", "label", "family"]].reset_index().assign(cohort=name))
    for left, right in [*combinations(splits, 2),
                        *((r, c) for r in ("train", "validation")
                          for c in cohorts if c not in splits)]:
        a, b = splits[left], cohorts[right]
        overlap.append(dict(left=left, right=right, objects=len(a.intersection(b)),
                            groups=len(set(frame.loc[a, "group"]) & set(frame.loc[b, "group"])),
                            accounts=len(participants(a) & participants(b)),
                            signers=len(participants(a, True) & participants(b, True))))
    assert not participants(unseen, True) & participants(ref, True)
    pred = pd.read_parquet(inputs[2])
    pred = pred[(pred.source == "real") & (pred.target == "real") & (pred.cohort == "all")
                & pred.feature_set.isin(SETS) & pred.model.isin(MODELS)]
    fits = pd.read_csv(inputs[3], float_precision="round_trip")
    fits = fits[(fits.source == "real") & fits.feature_set.isin(SETS)
                & fits.model.isin(MODELS)].set_index(["model", "feature_set"], verify_integrity=True)
    assert len(fits) == len(MODELS)*len(SETS)
    rows = []
    for (model, fs), fit in fits.iterrows():
        threshold = fit.threshold
        by_split = {}
        for split in ("validation", "test"):
            p = pred[(pred.model == model) & (pred.feature_set == fs) & (pred.split == split)]
            p = p.set_index("tx_id", verify_integrity=True)
            assert set(p.index) == set(splits[split])
            assert p.label.eq(frame.loc[p.index, "label"]).all()
            assert p.probability.between(0, 1).all() and p.threshold.eq(threshold).all()
            assert p.prediction.eq(p.probability >= threshold).all()
            by_split[split] = p
        v = by_split["validation"]
        assert np.isclose(choose_threshold(v.label, v.probability), threshold, atol=1e-10, rtol=0)
        for name, ids in cohorts.items():
            p = by_split["validation" if name == "validation" else "test"].loc[ids]
            rows.append(dict(cohort=name, model=model, feature_set=fs,
                             **evaluate(p.label, p.probability, threshold)))
    metrics = pd.DataFrame(rows)
    deltas = []
    for name, ids in cohorts.items():
        if name == "validation":
            continue
        gs = group_summary(frame.loc[ids])
        assert gs.controls.gt(0).sum() < 2
        for model in MODELS:
            table = metrics[(metrics.cohort == name) & (metrics.model == model)].set_index("feature_set")
            for base, graph in PAIRS:
                deltas.append(dict(cohort=name, model=model, baseline=base, graph=graph,
                                   delta_ap=table.loc[graph, "average_precision"]-table.loc[base, "average_precision"],
                                   delta_f1=table.loc[graph, "f1"]-table.loc[base, "f1"],
                                   groups=len(gs), control_groups=int(gs.controls.gt(0).sum()),
                                   ap_ci_low=np.nan, ap_ci_high=np.nan, f1_ci_low=np.nan,
                                   f1_ci_high=np.nan,
                                   interval_status="not_estimable_insufficient_independent_control_groups"))
    assert all(file_hash(root / p) == h for p, h in hashes.items())
    out.mkdir(parents=True, exist_ok=True)
    groups.reset_index().to_csv(out / "group_summary.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "cohorts.csv", index=False)
    pd.DataFrame(overlap).to_csv(out / "overlap.csv", index=False)
    pd.concat(membership, ignore_index=True).to_parquet(out / "membership.parquet", index=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(deltas).to_csv(out / "deltas.csv", index=False)
    info = dict(group_disjoint_binary_split_possible=False, control_groups=control_groups,
                total_groups=len(groups), reason="Three disjoint binary splits require at least three control-bearing groups",
                uncertainty="No group confidence intervals: fewer than two independent control-bearing groups per test cohort",
                prediction_source="Frozen real transferability predictions; validation thresholds verified",
                feature_sets={n: manifest["feature_sets"][n] for n in SETS},
                input_sha256=hashes, upstream_hashes_verified=len(manifest["input_sha256"]),
                configurations=len(fits), metric_rows=len(metrics), delta_rows=len(deltas),
                single_class_policy="AP, ROC-AUC and MCC intentionally unreported; threshold metrics descriptive only",
                signer_limitation="Novel observed signers are not necessarily novel connected groups")
    (out / "validation.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("control_groups", "total_groups",
                                            "configurations", "metric_rows", "delta_rows")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/final_evaluation"))
    args = parser.parse_args()
    run(args.root, args.output)


if __name__ == "__main__":
    main()
