"""Consolidate frozen experimental artifacts without fitting or feature extraction."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


class FrozenResults:
    def __init__(self, root):
        self.root = Path(root)
        self.hashes = {}

    def read(self, name):
        path = self.root / "results" / name
        with path.open("rb") as stream:
            self.hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.suffix == ".csv":
            return pd.read_csv(path)
        if path.suffix == ".parquet":
            return pd.read_parquet(path)
        return json.loads(path.read_text(encoding="utf-8"))

    def verify(self):
        for name, expected in self.hashes.items():
            with (self.root / "results" / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Changed frozen input: {name}")


def keys(frame, column="tx_id"):
    pair = frame[[column, "label"]].dropna()
    if pair[column].duplicated().any():
        raise ValueError("Duplicate object in a comparison cohort")
    return frozenset(zip(pair[column].astype(str), pair.label.astype(int), strict=True))


def cohort_checks(frame, groups, reference, column="tx_id"):
    rows = []
    for key, part in frame.groupby(groups, dropna=False, sort=True):
        meta = dict(zip(groups, key, strict=True))
        cohort = (meta["domain"], meta["split"])
        if cohort not in reference:
            continue
        actual = keys(part, column)
        expected = reference[cohort]
        rows.append(dict(**meta, objects=len(actual), positives=sum(y for _, y in actual),
                         reference_objects=len(expected), missing=len(expected - actual),
                         extra=len(actual - expected), exact_match=actual == expected))
    return rows


def selected(metrics, selections, cols):
    return metrics.merge(selections[cols].drop_duplicates(), on=cols,
                         how="inner", validate="many_to_one")


def run(root, out):
    source = FrozenResults(root)
    out = Path(out)
    results = (Path(root) / "results").resolve()
    if out.resolve() == results or out.resolve() in results.parents:
        raise ValueError("Output must be separate from frozen results")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    tables = {}
    def load(name):
        return source.read(name + ".csv")
    def save(name, table):
        tables[name] = table
    ml = load("models/metrics")
    ml_choice = load("models/validation_selection")
    ml = ml.merge(ml_choice.loc[ml_choice.scope.ne("overall"),
                               ["domain", "feature_set", "model"]].assign(selected_within_set=True),
                  how="left", on=["domain", "feature_set", "model"], validate="many_to_one")
    ml = ml.merge(ml_choice.loc[ml_choice.scope.eq("overall"),
                               ["domain", "feature_set", "model"]].assign(selected_overall=True),
                  how="left", on=["domain", "feature_set", "model"], validate="many_to_one")
    for col in ("selected_within_set", "selected_overall"):
        ml[col] = ml[col].eq(True)
    save("ml_metrics", ml)
    save("ml_validation_selection", ml_choice)
    wl = load("graph_kernels/comparison")
    anomaly = load("anomaly_detection/metrics")
    anomaly_choice = load("anomaly_detection/validation_selection")
    anomaly = anomaly.merge(anomaly_choice[["domain", "feature_set", "model", "parameter"]]
                            .assign(selected_detector=True), how="left",
                            on=["domain", "feature_set", "model", "parameter"],
                            validate="many_to_one")
    anomaly["selected_detector"] = anomaly.selected_detector.eq(True)
    save("wl_comparison", wl)
    save("anomaly_metrics", anomaly)
    save("anomaly_validation_selection", anomaly_choice)
    save("anomaly_not_applicable", load("anomaly_detection/validation_grid")
         .query('status == "not_applicable"'))
    # Membership checks use saved prediction keys and labels, never scores or new fits.
    mp = source.read("models/predictions.parquet")
    wp = source.read("graph_kernels/predictions.parquet")
    ap = source.read("anomaly_detection/predictions.parquet")
    reference = {(d, s): keys(x) for (d, s), x in mp.query(
        'model == "logistic_regression" and feature_set == "baseline"').groupby(["domain", "split"])}
    checks = []
    for name, frame, group in (
        ("ml", mp, ["domain", "split", "feature_set", "model"]),
        ("wl", wp, ["domain", "split", "approach", "model", "representation", "depth"]),
        ("anomaly", ap, ["domain", "split", "feature_set", "model", "parameter"]),
    ):
        checks.extend(dict(experiment=name, **row) for row in cohort_checks(frame, group, reference))
    # Novel signer cohorts have their own memberships, not the full test cohort.
    membership = source.read("final_evaluation/membership.parquet")
    signer_ref = {("real", c): keys(x) for c, x in membership.groupby("cohort")
                  if c.startswith("unseen_")}
    for name, frame, group in (
        ("wl_signers", wp, ["domain", "split", "approach", "model", "representation", "depth"]),
        ("anomaly_signers", ap, ["domain", "split", "feature_set", "model", "parameter"]),
    ):
        checks.extend(dict(experiment=name, **row) for row in cohort_checks(frame, group, signer_ref))
    sp = source.read("sandwich/predictions.parquet")
    sp = sp[sp.label.notna() & sp.split.isin(["validation", "test", "held_out"])].copy()
    sp["tx_id"] = sp.corpus.astype(str) + ":" + sp.candidate.astype(str)
    sp["domain"] = "sandwich"
    sandwich_ref = {("sandwich", s): keys(x) for s, x in sp.query(
        'model == "logistic_regression" and feature_set == "baseline"').groupby("split")}
    checks.extend(dict(experiment="sandwich_ml", **row) for row in cohort_checks(
        sp, ["domain", "split", "feature_set", "model"], sandwich_ref))
    checks.extend(dict(experiment="sandwich_anomaly", **row) for row in cohort_checks(
        ap, ["domain", "split", "feature_set", "model", "parameter"], sandwich_ref))
    rp = source.read("robustness/predictions.parquet")
    checks.extend(dict(experiment="robustness", **row) for row in cohort_checks(
        rp, ["domain", "split", "mode", "feature_set", "model"], reference))
    # AP under masking is conditional on survivors; compare only identical survivors.
    survivors = rp[rp.observed].copy()
    survivor_checks = []
    for (domain, split, mode), part in survivors.groupby(["domain", "split", "mode"]):
        expected = keys(part.query('model == "logistic_regression" and feature_set == "baseline"'))
        for (model, feature_set), config in part.groupby(["model", "feature_set"]):
            actual = keys(config)
            survivor_checks.append(dict(domain=domain, split=split, mode=mode, model=model,
                                        feature_set=feature_set, observed=len(actual),
                                        exact_match=actual == expected))
    survivor_checks = pd.DataFrame(survivor_checks)
    if not survivor_checks.exact_match.all():
        raise ValueError("Different survivor cohorts")
    save("mask_survivor_checks", survivor_checks)
    tp = source.read("transferability/predictions.parquet").query('cohort == "all"').rename(
        columns={"target": "domain", "source": "training_domain"})
    checks.extend(dict(experiment="transfer", **row) for row in cohort_checks(
        tp, ["domain", "split", "training_domain", "feature_set", "model"], reference))
    cp = pd.DataFrame(checks)
    # Rules may abstain; preserve differences rather than silently aligning counts.
    save("cohort_checks", cp)
    for name in ("ml", "wl", "anomaly", "wl_signers", "anomaly_signers", "sandwich_anomaly", "robustness", "transfer"):
        part = cp[cp.experiment.eq(name)]
        if part.empty or not part.exact_match.all():
            raise ValueError(f"Comparison cohort mismatch: {name}")
    a = load("robustness/ablation")
    masks = load("robustness/mask_deltas")
    save("ablation", a)
    save("missing_observations", masks)
    # Additional comparisons use previously verified cohorts; no new model selection.
    save("signer_metrics", load("final_evaluation/metrics"))
    save("signer_cohorts", load("final_evaluation/cohorts"))
    save("signer_graph_deltas", load("final_evaluation/deltas"))
    save("signer_overlap", load("final_evaluation/overlap"))
    save("transfer_metrics", load("transferability/metrics"))
    save("feature_collisions", load("transferability/collisions"))
    save("training_duplicates", load("transferability/training_duplicates"))
    save("domain_shift", load("transferability/domain_shift"))
    save("class_separation", load("transferability/class_separation"))
    save("wl_collisions", load("graph_kernels/distinguishability"))
    save("sandwich_synthetic", load("sandwich/synthetic_metrics"))
    save("sandwich_validation_selection", load("sandwich/validation_selection"))
    save("sandwich_real_episodes", load("sandwich/episode_summary").query('split == "real"'))
    save("sandwich_real_matched", load("sandwich/real_matched_summary"))
    save("sandwich_graph_deltas", load("sandwich/graph_uplift"))
    save("sandwich_real_graph_deltas", load("sandwich/real_graph_uplift"))
    save("graph_resources", load("graphs/graph_performance"))
    save("feature_resources", load("features/feature_performance"))
    save("ml_resources", load("models/fit_log"))
    save("wl_resources", load("graph_kernels/resources"))
    save("ml_replay_resources", load("graph_kernels/baseline_resources"))
    save("anomaly_resources", load("anomaly_detection/resources"))
    dist = load("simulation_calibration/distributions")
    cal = dist.groupby(["cohort", "metric", "mode"], as_index=False).ks.mean()
    save("calibration_ks", cal.pivot(index=["cohort", "metric"], columns="mode", values="ks").reset_index())
    save("calibration_distributions", dist)
    save("calibration_correlations", load("simulation_calibration/joint_summary"))
    save("calibration_categories", load("simulation_calibration/categorical_comparison"))
    save("calibration_timing", load("simulation_calibration/slot_activity"))
    save("audit_collisions", load("simulation_audit/collisions"))
    save("audit_transaction_collisions", load("simulation_audit/transaction_collisions"))
    save("audit_graph_retention", load("simulation_audit/graph_retention"))
    save("audit_feature_retention", load("simulation_audit/feature_retention"))
    save("audit_domain_shift", load("simulation_audit/domain_shift"))
    save("intent_collisions", load("scenario_validation/collisions"))
    save("intent_behavior", load("scenario_validation/behavior_summary"))
    save("intent_independent_overlap", load("scenario_validation/independent_overlap"))
    for name in ("feature_analysis/split_protocol", "models/benchmark_validation",
                 "robustness/validation", "transferability/validation", "final_evaluation/validation",
                 "graph_kernels/validation", "graph_kernels/audit", "anomaly_detection/validation",
                 "anomaly_detection/audit", "sandwich/validation", "simulation_audit/validation",
                 "simulation_calibration/validation", "simulation_calibration/reproducibility",
                 "scenario_validation/validation"):
        source.read(name + ".json")
    # Unified, validation-selected comparison on exactly checked cohorts.
    columns = ["domain", "split", "method", "model", "features", "selection_scope",
               "objects", "positives", "average_precision", "roc_auc", "precision", "recall", "f1", "mcc"]
    groups = []
    def add(frame, method, features, scope):
        frame = frame.copy()
        frame["method"] = method
        frame["features"] = features if isinstance(features, str) else features(frame)
        frame["selection_scope"] = scope
        groups.append(frame[columns])
    add(ml[ml.selected_overall], "supervised_ml", lambda x: x.feature_set, "overall_validation")
    add(wl[wl.approach.isin(["wl", "combined_wl"])], "wl", lambda x: x.approach + ":" +
        x.representation + ":h=" + x.depth.astype(str), "validation_within_approach")
    add(anomaly[anomaly.selected_detector & anomaly.domain.ne("sandwich")], "control_trained",
        lambda x: x.feature_set, "validation_within_detector")
    add(selected(tables["sandwich_synthetic"], tables["sandwich_validation_selection"].query('scope == "overall"'),
        ["model", "feature_set"])
        .assign(domain="sandwich"), "supervised_ml", lambda x: x.feature_set, "overall_validation")
    add(tables["sandwich_synthetic"].query('feature_set == "structural_rule"').assign(domain="sandwich"),
        "fixed_rule", "structural_rule", "fixed_rule")
    add(anomaly[anomaly.selected_detector & anomaly.domain.eq("sandwich") &
                anomaly.split.isin(["validation", "test", "held_out"])], "control_trained",
        lambda x: x.feature_set, "validation_within_detector")
    save("selected_comparison", pd.concat(groups, ignore_index=True))
    hypotheses = [
        ("real_label_discrimination", "supported_within_sample", "ML and WL separate publisher positives from proxy controls", "selected_comparison;ml_metrics"),
        ("universal_graph_gain", "not_supported", "Graph gains vary by model and feature group; several deltas are negative", "ablation;ml_metrics;signer_graph_deltas"),
        ("conditional_graph_gain", "supported_within_sample", "Heterogeneous and deduplicated graph features improve selected matched comparisons", "ablation;signer_graph_deltas"),
        ("wl_universal_superiority", "not_supported", "Directed WL works well but combined WL has lower retrospective AP than baseline ML", "wl_comparison"),
        ("control_trained_parity", "not_supported", "Validation-selected control-trained detectors do not reach supervised ML or WL AP on real test", "selected_comparison"),
        ("unseen_signers", "supported_within_sample", "Strong discrimination remains on novel observed signers", "signer_metrics;wl_comparison"),
        ("unseen_groups", "not_estimable", "Only two control-bearing connected groups; held-out group cohort has no controls", "signer_cohorts;signer_overlap"),
        ("missing_events", "supported_within_sample", "Event masking reduces end-to-end coverage and recall even if conditional AP changes little", "missing_observations"),
        ("synthetic_intent_detection", "not_supported", "Historical synthetic labels are near chance; paired opposite intent hypotheses have identical observations", "selected_comparison;intent_collisions"),
        ("cross_domain_transfer", "not_supported", "Transfer is unstable and source validation thresholds can degenerate", "transfer_metrics;domain_shift"),
        ("sandwich_behavior", "supported_within_sample", "Observable structural patterns identify covered publisher episodes; not verified attack specificity", "sandwich_real_episodes;sandwich_real_matched"),
        ("sandwich_real_specificity", "not_estimable", "No verified real negatives; matched unlabeled windows are not true negatives", "sandwich_real_matched"),
        ("background_calibration", "supported_within_train", "KS and joint correlation errors improve on calibration proxy controls", "calibration_ks;calibration_correlations"),
        ("calibration_improves_detection", "not_tested", "No models were trained or evaluated on new calibrated isolated scenarios", "intent_collisions;calibration_ks"),
        ("gnn_superiority", "not_tested", "GNN experiment blocked by unavailable dependency", "local_report"),
        ("external_generalization", "not_tested", "Reused exploratory test and proxy controls do not establish external validation", "signer_cohorts;selected_comparison"),
    ]
    save("hypotheses", pd.DataFrame(hypotheses, columns=["hypothesis", "status", "interpretation", "evidence_tables"]))
    source.verify()
    for name, table in tables.items():
        table.to_csv(out / (name + ".csv"), index=False, encoding="utf-8")
    report = dict(input_sha256=source.hashes, table_rows={k: len(v) for k, v in tables.items()},
                  exact_membership_checks=int(cp.exact_match.sum()),
                  differing_membership_checks=int((~cp.exact_match).sum()),
                  policy="Frozen metrics only; compare within identical labeled memberships; no fitting or new selection",
                  test_status="Retrospective reused test, not external confirmation",
                  intent_policy="Historical synthetic labels are experimental; alternative intentions are hypotheses only")
    (out / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/comparison"))
    args = parser.parse_args()
    result = run(args.root, args.output)
    print("Consolidated", len(result["table_rows"]), "tables from", len(result["input_sha256"]), "frozen inputs")


if __name__ == "__main__":
    main()
