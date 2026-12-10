"""Frozen-cohort domain shift, vector ambiguity and transfer experiments."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from ..feature_analysis.sets import expensive
from .benchmark import choose_threshold, fit_model, matrix, model_factories, scores, validate_splits
from .data import FAMILIES, file_hash, load
from .robustness import MODELS


def collisions(frame, y):
    """Exact observed vectors (including equal missingness); no label-based fitting."""
    if not frame.index.equals(y.index) or not frame.index.is_unique:
        raise ValueError("Unaligned collision cohort")
    # Factorize each column without numeric rounding or hashing whole vectors.
    codes = pd.DataFrame({name: pd.factorize(frame[name])[0] for name in frame},
                         index=frame.index)
    groups = codes.groupby(list(codes), sort=False, dropna=False).ngroup()
    members = pd.DataFrame(dict(vector=groups, label=y))
    counts = members.groupby("vector").label.agg(["size", "sum"])
    mixed = counts[(counts["sum"] > 0) & (counts["sum"] < counts["size"])]
    members = members[members.vector.isin(mixed.index)].copy()
    members["positives"] = members.vector.map(mixed["sum"])
    members["controls"] = members.vector.map(mixed["size"] - mixed["sum"])
    minimum = int(np.minimum(mixed["sum"], mixed["size"] - mixed["sum"]).sum())
    return dict(objects=len(y), positives=int(y.sum()), positive_fraction=float(y.mean()),
                unique_vectors=len(counts), mixed_vectors=len(mixed),
                ambiguous_objects=len(members), ambiguous_fraction=len(members)/len(y),
                minimum_errors=minimum, empirical_accuracy_ceiling=1-minimum/len(y)), members


def common_names(names, trains, excluded):
    """Conservative shared support defined only from source training data."""
    return [n for n in names if n not in excluded
            and all(frame[n].notna().all() for frame in trains)]


def comparison(real, synthetic):
    r = pd.to_numeric(real.dropna()).to_numpy(dtype=float)
    s = pd.to_numeric(synthetic.dropna()).to_numpy(dtype=float)
    result = dict(real_objects=len(real), synthetic_objects=len(synthetic),
                  real_available=len(r), synthetic_available=len(s),
                  real_coverage=len(r)/len(real) if len(real) else np.nan,
                  synthetic_coverage=len(s)/len(synthetic) if len(synthetic) else np.nan,
                  ks=float(ks_2samp(r, s, method="asymp").statistic)
                  if len(r) and len(s) else np.nan)
    for name, values in (("real", r), ("synthetic", s)):
        for key, q in (("q25", .25), ("median", .5), ("q75", .75)):
            result[name+"_"+key] = float(np.quantile(values, q)) if len(values) else np.nan
        result[name+"_distinct"] = len(np.unique(values))
    return result


# Restrict strict controls to fields derived from compiled transaction/instruction
# records, not decoded transfers, authority changes, swap events or full graph topology.
STRICT_BASE = {"base_fee_atoms", "base_account_count", "base_signer_count",
               "base_outer_count", "base_inner_count", "base_program_count",
               "base_instruction_count"}
STRICT_GRAPH = {"hetero_max_in_invokes", "hetero_edges_parent_cpi",
                "hetero_max_in_parent_cpi", "hetero_max_out_parent_cpi",
                "hetero_edges_instruction_operand", "hetero_max_in_instruction_operand",
                "hetero_max_out_instruction_operand", "hetero_program_hhi"}
TRANSFER_SETS = {"common_baseline", "common_graph", "strict_baseline", "strict_graph",
                 "shared_dedup_graph", "strict_dedup_graph"}


def duplicate_pairs(domains, base, graph):
    """Nonconstant exact empirical baseline copies in any source training cohort."""
    pairs = []
    for domain, splits in domains.items():
        frame = splits["train"][0]
        for b in base:
            if frame[b].nunique(dropna=False) <= 1:
                continue
            for g in graph:
                a, c = frame[b], frame[g]
                if (a.isna().eq(c.isna()).all()
                        and a[a.notna()].eq(c[a.notna()]).all()):
                    pairs.append(dict(domain=domain, baseline=b, graph=g))
    return pairs


def make_sets(frozen, domains, risk):
    trains = [splits["train"][0] for splits in domains.values()]
    real_train = trains[0]
    base = frozen["baseline"]
    reduced = frozen["combined_without_redundancy"]
    # Keep identical baseline columns when measuring incremental graph contribution.
    reduced_base = [n for n in base if n in reduced]
    reduced_graph = [n for n in reduced if n in frozen["graph_only"]]
    clean_base = common_names(reduced_base, [real_train], risk)
    clean_graph = common_names(reduced_graph, [real_train], risk)
    common_base = common_names(reduced_base, trains, risk)
    common_graph = common_names(reduced_graph, trains, risk)
    strict_base = [n for n in common_base if n in STRICT_BASE]
    strict_graph = [n for n in common_graph if n in STRICT_GRAPH]
    duplicates = {r["graph"] for r in duplicate_pairs(domains, common_base, common_graph)}
    strict_duplicates = {r["graph"] for r in duplicate_pairs(domains, strict_base, strict_graph)}
    sets = dict(baseline=base, combined=frozen["combined"],
                reduced_baseline=reduced_base, reduced_combined=reduced_base+reduced_graph,
                clean_baseline=clean_base, clean_graph=clean_base+clean_graph,
                common_baseline=common_base, common_graph=common_base+common_graph,
                strict_baseline=strict_base, strict_graph=strict_base+strict_graph,
                shared_dedup_graph=common_base+[n for n in common_graph if n not in duplicates],
                strict_dedup_graph=strict_base+[n for n in strict_graph if n not in strict_duplicates])
    if not all(sets.values()) or not strict_graph or not common_graph:
        raise ValueError("Empty comparable feature group")
    return sets


def real_family(frame, y, labels, family):
    """Other labeled families are excluded, not relabeled as controls."""
    family_labels = labels.loc[y.index, "family"]
    keep = (y == 0) | ((y == 1) & family_labels.eq(family))
    return frame.loc[keep], y.loc[keep]


def target_cohorts(source, target):
    if target != "real":
        return ("all",)
    if source == "real":
        return ("all", *FAMILIES)
    return ("all", source.removeprefix("synthetic_"))


def collision_sets(frame, sets, catalog):
    observed = list(frame.columns)
    specs = catalog.to_dict("index")
    return {"all_observed": observed,
            "without_temporal": [n for n in observed if catalog.loc[n, "group"] != "temporal"],
            "without_expensive": [n for n in observed if not expensive(n, specs)],
            **sets}


def run(root, out):
    domains, frozen, fingerprint, protocol = load(root)
    for splits in domains.values():
        validate_splits({key: y for key, (_, y) in splits.items()})
    analysis = root / "results/feature_analysis"
    risk_path = analysis / "missingness_analysis.csv"
    catalog_path = root / "results/features/feature_catalog.csv"
    source_path = analysis / "source_missingness.csv"
    old_path = root / "results/models/metrics.csv"
    overlap_path = analysis / "split_overlap.csv"
    prior_predictions = root / "results/models/predictions.parquet"
    for p in (risk_path, catalog_path, source_path, old_path, overlap_path, prior_predictions):
        fingerprint[p.relative_to(root).as_posix()] = file_hash(p)
    risk_table = pd.read_csv(risk_path)
    risk = set(risk_table.loc[risk_table.high_risk, "feature"])
    sets = make_sets(frozen, domains, risk)
    labels = pd.read_parquet(analysis / "splits.parquet").set_index("tx_id", verify_integrity=True)
    catalog = pd.read_csv(catalog_path).set_index("name", verify_integrity=True)
    old = pd.read_csv(old_path, float_precision="round_trip")
    factories = model_factories()
    if not set(MODELS) <= factories.keys():
        raise RuntimeError("Required model unavailable")
    out.mkdir(parents=True, exist_ok=True)
    pairs = []
    for prefix in ("common", "strict"):
        base = sets[prefix+"_baseline"]
        graph = [n for n in sets[prefix+"_graph"] if n not in base]
        pairs.extend(dict(scope=prefix, **r) for r in duplicate_pairs(domains, base, graph))
    pd.DataFrame(pairs, columns=["scope", "domain", "baseline", "graph"]).to_csv(
        out / "training_duplicates.csv", index=False)
    # Exact raw vector collisions: all stored transaction predictors (including
    # unavailable/expensive observations) plus each operational feature set.
    collision_rows, collision_members, shifts, within = [], [], [], []
    for domain, splits in domains.items():
        for split, (frame, y) in splits.items():
            groups = collision_sets(frame, sets, catalog)
            for name, cols in groups.items():
                summary, members = collisions(frame[cols], y)
                key = dict(domain=domain, split=split, feature_set=name)
                collision_rows.append(dict(**key, features=len(cols), **summary))
                if len(members):
                    collision_members.append(members.reset_index(names="tx_id").assign(**key))
            if domain == "real":
                continue
            family = domain.removeprefix("synthetic_")
            real_split = "test" if split == "held_out" else split
            rframe, ry = real_family(*domains["real"][real_split], labels, family)
            for name in frame.columns:
                # Class-conditional domain shift avoids the prevalence confound.
                for label in (0, 1):
                    shifts.append(dict(family=family, split=split, real_split=real_split,
                                       label=label, feature=name, group=catalog.loc[name, "group"],
                                       **comparison(rframe.loc[ry == label, name],
                                                    frame.loc[y == label, name])))
                for side, data, target in (("synthetic", frame, y), ("real", rframe, ry)):
                    separation = comparison(data.loc[target == 0, name],
                                            data.loc[target == 1, name])
                    separation = {k.replace("real_", "control_").replace(
                        "synthetic_", "positive_"): v for k, v in separation.items()}
                    within.append(dict(family=family, split=split, real_split=real_split,
                                       domain=side, feature=name, group=catalog.loc[name, "group"],
                                       **separation))
    pd.DataFrame(collision_rows).to_csv(out / "collisions.csv", index=False)
    if collision_members:
        pd.concat(collision_members, ignore_index=True).to_parquet(
            out / "collision_members.parquet", index=False)
    pd.DataFrame(shifts).to_csv(out / "domain_shift.csv", index=False)
    pd.DataFrame(within).to_csv(out / "class_separation.csv", index=False)
    # Only common or strict feature sets are used for cross-domain predictions.
    rows, predictions, fits = [], [], []
    for source, splits in domains.items():
        train, yt = splits["train"]
        val, yv = splits["validation"]
        for fs, names in sets.items():
            if source != "real" and fs not in TRANSFER_SETS:
                continue
            for model in MODELS:
                pipeline, status = fit_model(model, factories[model], matrix(train, names), yt)
                val_p = pipeline.predict_proba(matrix(val, names))[:, 1]
                threshold = choose_threshold(yv, val_p)
                origin = "source_validation"
                if source == "real" and fs in ("baseline", "combined"):
                    prior = old[(old.domain == source) & (old.model == model)
                                & (old.feature_set == fs) & (old.split == "validation")]
                    saved = prior.threshold.item()
                    if not np.isclose(threshold, saved, atol=1e-10, rtol=0):
                        raise ValueError("Frozen threshold mismatch")
                    threshold, origin = saved, "previous_validation"
                fit = dict(source=source, feature_set=fs, model=model, fit_status=status,
                           threshold=threshold, threshold_origin=origin, features=len(names))
                fits.append(fit)
                for target, target_splits in domains.items():
                    if target != source and (fs not in TRANSFER_SETS
                            or (source != "real" and target != "real")):
                        continue
                    for split, (frame, y) in target_splits.items():
                        if split == "train" or (split == "validation" and target != source):
                            continue
                        for cohort in target_cohorts(source, target):
                            x, yy = ((frame, y) if cohort == "all"
                                     else real_family(frame, y, labels, cohort))
                            p = pipeline.predict_proba(matrix(x, names))[:, 1]
                            key = dict(source=source, target=target, split=split,
                                       cohort=cohort, model=model, feature_set=fs)
                            result = scores(yy, p, threshold)
                            rows.append(dict(**key, fit_status=status, **result,
                                             positive_fraction=float(yy.mean()),
                                             alert_fraction=float((p >= threshold).mean())))
                            predictions.append(pd.DataFrame(dict(**key, tx_id=yy.index,
                                label=yy.to_numpy(), probability=p, prediction=p >= threshold,
                                threshold=threshold)))
        print(f"{source}: source fits complete", flush=True)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(fits).to_csv(out / "fit_log.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(out / "predictions.parquet", index=False)
    audit = {n: dict(group=catalog.loc[n, "group"], high_risk=n in risk,
                     train_coverage={d: float(s["train"][0][n].notna().mean())
                                     for d, s in domains.items()},
                     included=[k for k, v in sets.items() if n in v])
             for n in frozen["combined"]}
    if not all(file_hash(root / path) == digest for path, digest in fingerprint.items()):
        raise ValueError("Frozen input changed")
    manifest = dict(feature_sets=sets, risk_features=sorted(risk), feature_decisions=audit,
                    input_sha256=fingerprint, split_protocol=protocol,
                    fits=len(fits), metric_rows=len(metrics), collision_rows=len(collision_rows),
                    domain_shift_rows=len(shifts), class_separation_rows=len(within),
                    selection="frozen real-train sets; full availability on train only; strict semantic allowlist; shared dedup sensitivity removes nonconstant exact baseline copies in any domain train",
                    thresholds="previous validation for original real baseline/combined; source validation F1 otherwise",
                    real_labels="publisher positive labels vs unlabeled controls; controls shared across families",
                    real_split_overlap=pd.read_csv(overlap_path).to_dict("records"),
                    strict_limitation="compiled graph still depends on observed endpoints and source coverage",
                    collision_limitation="empirical ceiling only for each observed cohort, not a population bound")
    (out / "validation.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/transferability"))
    args = parser.parse_args()
    run(args.root, args.output)


if __name__ == "__main__":
    main()
