"""Exact redundancy checks and training-only feature-set definitions."""
import pandas as pd
import networkx as nx

from .statistics import describe

TECHNICAL_PROXIES = {"base_op_unknown", "fin_unknown_asset_events",
                     "fin_native_unknown_count"}

DIRECT = {
    "hetero_edges_contains": "base_instruction_count",
    "hetero_max_out_contains": "base_instruction_count",
    "hetero_nodes_account": "base_account_count",  # only if verified; operands may add accounts
    "hetero_edges_participates": "base_account_count",
    "hetero_max_in_participates": "base_account_count",
    "hetero_nodes_program": "base_program_count",
    "fin_native_event_count": "base_native_events",
    "fin_native_known_volume_atoms": "base_native_known_atoms",
    "fin_native_volume_atoms": "base_native_total_atoms",
    "conn_max_radius1": "struct_max_neighbors",
}
# Conditional or deterministic formula, not necessarily duplicate.
FORMULAS = {
    "struct_nodes": ("sum typed node counts", lambda f: f.filter(regex="^hetero_nodes_").sum(axis=1)),
    "struct_edges": ("sum typed relation counts", lambda f: f.filter(regex="^hetero_edges_").sum(axis=1)),
    "struct_density": ("pairs / (n*(n-1))",
                       lambda f: f.struct_pairs/(f.struct_nodes*(f.struct_nodes-1)).replace(0,float("nan"))),
    "base_instruction_count": ("outer + inner", lambda f: f.base_outer_count+f.base_inner_count),
    "fin_native_event_count": ("known + unknown count",
                               lambda f: f.fin_native_known_count+f.fin_native_unknown_count),
}
EXPENSIVE = {"temporal", "motifs", "spectral"}
PATHS = {"conn_reachable_fraction", "conn_mean_reachable_distance",
         "conn_max_radius1", "conn_max_radius2"}


def expensive(name, catalog):
    return catalog[name]["group"] in EXPENSIVE or name in PATHS


def exact(a,b):
    mask = a.notna() & b.notna()
    equal = a[mask].eq(b[mask])
    return dict(paired=int(mask.sum()), mismatches=int((~equal).sum()),
                missing_disagreements=int((a.isna()!=b.isna()).sum()))


def redundancy(frame, domain):
    rows = []
    for a,b in DIRECT.items():
        result = exact(frame[a],frame[b])
        rows.append(dict(domain=domain, feature=a, relation="candidate_duplicate",
                         reference=b, **result,
                         confirmed=bool(result["paired"] and not result["mismatches"]
                                        and not result["missing_disagreements"])))
    for a,(formula,calc) in FORMULAS.items():
        b = calc(frame)
        result = exact(frame[a],b)
        if a=="struct_density":
            mask=frame[a].notna() & b.notna()
            result["mismatches"]=int(((frame[a][mask]-b[mask]).abs()>1e-12).sum())
        rows.append(dict(domain=domain,feature=a,relation="deterministic",
                         reference=formula,**result,
                         confirmed=bool(result["paired"] and not result["mismatches"]
                                        and not result["missing_disagreements"])))
    return rows


def empirical_duplicates(frame, dependence, domain):
    """Only exact observed equality; a high rank correlation is not identity."""
    rows=[]
    subset=dependence[(dependence["domain"]==domain) &
                      (dependence["method"]=="spearman") &
                      (dependence["correlation"]>=1-1e-10)]
    for row in subset.itertuples(index=False):
        result=exact(frame[row.feature],frame[row.other])
        if result["paired"] and not result["mismatches"] and not result["missing_disagreements"]:
            rows.append(dict(domain=domain,feature=row.feature,reference=row.other,
                relation="empirical_exact_train",confirmed=True,**result,
                interpretation="Equal on this training cohort, not a universal mathematical identity"))
    return rows


def feature_sets(train, catalog, redundancy_rows, leakage):
    # Fixed training-only eligibility, not tuned using effects or test.
    confirmed = {r["feature"]:r["reference"] for r in redundancy_rows
                 if r["domain"]=="real_train" and r["relation"]=="candidate_duplicate"
                 and r["confirmed"]}
    # Known graph radius one is a copy when computed, even though its sampling differs.
    confirmed["conn_max_radius1"] = "struct_max_neighbors"
    # Counts with matching semantics must not be marketed as independent graph-only evidence.
    known_baseline = {k for k,v in DIRECT.items() if v.startswith("base_")
                      and k!="hetero_nodes_account"}
    empirical=nx.Graph()
    empirical.add_edges_from((r["feature"],r["reference"]) for r in redundancy_rows
        if r["domain"]=="real_train" and r["relation"]=="empirical_exact_train"
        and r["confirmed"])
    empirical_baseline={n for component in nx.connected_components(empirical)
                        if any(v.startswith("base_") for v in component)
                        for n in component if not n.startswith("base_")}
    leakage = set(leakage) | TECHNICAL_PROXIES
    result = {k:[] for k in ("baseline","graph_only","combined","combined_without_redundancy",
                              "topology_only","financial_graph","heterogeneous_graph",
                              "experimental_expensive","missingness_diagnostic")}
    decisions = []
    for name in train:
        spec = catalog[name]
        q = describe(train[name])
        group = spec["group"]
        reasons = []
        if expensive(name,catalog):
            reasons.append("expensive; separate hash-selected common-object experiment")
            if (q["distinct"]>1 and q["available"]>=20 and name not in confirmed
                    and name not in leakage):
                result["experimental_expensive"].append(name)
        elif q["coverage"] < .8:
            reasons.append("training coverage below 80%")
        elif q["almost_constant"]:
            reasons.append("training dominant value at least 99%")
        elif name in leakage:
            reasons.append("technical decoding proxy or class-dependent availability >= 0.20; "
                           "quarantine for diagnostics")
        else:
            if group=="baseline":
                result["baseline"].append(name)
            elif name not in known_baseline and name not in empirical_baseline and not (
                    name in confirmed and confirmed[name].startswith("base_")):
                result["graph_only"].append(name)
                for key,groups in (("topology_only",("structural","connectivity")),
                                   ("financial_graph",("financial",)),
                                   ("heterogeneous_graph",("heterogeneous",))):
                    if group in groups:
                        result[key].append(name)
            else:
                reasons.append("baseline-equivalent or empirically exact training copy; "
                               "excluded from graph-only")
            # Combined intentionally retains eligible duplicates for explicit ablation.
            result["combined"].append(name)
            if name not in confirmed:
                result["combined_without_redundancy"].append(name)
            else:
                reasons.append("duplicate of "+confirmed[name])
        if not expensive(name,catalog) and (0<q["coverage"]<1 or name in TECHNICAL_PROXIES):
            result["missingness_diagnostic"].append(name)
        included = [key for key,values in result.items() if name in values]
        decisions.append(dict(feature=name,group=group,coverage=q["coverage"],
                              distinct=q["distinct"],included=included,
                              reason="; ".join(reasons) or "eligible by fixed training rules"))
    # Keep one representative of exact observed duplicate components; preserve
    # the unreduced combined set and do not claim empirical identities outside training.
    reduced=result["combined_without_redundancy"]
    for component in nx.connected_components(empirical):
        members=[n for n in reduced if n in component]
        if len(members)>1:
            keep=min(members,key=lambda n:(not n.startswith("base_"), list(train).index(n)))
            for name in members:
                if name==keep:
                    continue
                reduced.remove(name)
                decision=next(r for r in decisions if r["feature"]==name)
                decision["included"].remove("combined_without_redundancy")
                decision["reason"] += "; empirically exact training duplicate of "+keep
    # Remove confirmed deterministic formulas only when all their operands survive.
    dependencies = {
        "struct_nodes": [n for n in train if n.startswith("hetero_nodes_")],
        "struct_edges": [n for n in train if n.startswith("hetero_edges_")],
        "struct_density": ["struct_pairs","struct_nodes"],
        "base_instruction_count": ["base_outer_count","base_inner_count"],
        "fin_native_event_count": ["fin_native_known_count","fin_native_unknown_count"],
    }
    deterministic = {r["feature"] for r in redundancy_rows
                     if r["domain"]=="real_train" and r["relation"]=="deterministic"
                     and r["confirmed"]}
    reduced=result["combined_without_redundancy"]
    for name,deps in dependencies.items():
        if name in deterministic and name in reduced and all(n in reduced for n in deps):
            reduced.remove(name)
            decision=next(r for r in decisions if r["feature"]==name)
            decision["included"].remove("combined_without_redundancy")
            decision["reason"] += "; deterministic from retained operands: "+", ".join(deps)
    return dict(sets=result,decisions=decisions,policy=dict(min_coverage=.8,
                max_dominant_fraction=.99,missingness_gap=.2,
                experimental="Same hash-selected transactions for cheap and expensive ablations; "
                             "restrict to pairwise available values for each statistic. "
                             "No technical skip indicators as predictors.",
                missingness="Diagnostic-only missing indicators and explicit technical proxies; not trained.",
                financial="Native transaction predictors only; asset-specific tables separate. "
                          "If main-cohort financial graph is empty, report a separate conditional cohort."))
