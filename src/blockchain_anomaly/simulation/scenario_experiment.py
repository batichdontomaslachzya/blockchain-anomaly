"""Controlled dataset construction, separated truth, validation and reporting."""
import argparse
import csv
import json
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from blockchain_anomaly.normalization.schema import OBSERVED, SCHEMA

from .configuration import Config
from .experiment import manifest
from .export import json_file, run
from .observations import make_variants
from .scenarios import ControlledSource, ScenarioConfig, FAMILIES
from .scenario_statistics import compare, corrected_normal_plots, describe_corpus, render


def write_rows(path, rows):
    pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd", compression_level=3)


def validate_membership(source, report, full):
    tx = pq.read_table(full/"observed/transactions.parquet").to_pylist()
    observed = {row["tx_id"]: row for row in tx}
    members = source.members
    assert len(members) == len(observed) == report["transactions"]
    assert {row["tx_id"] for row in members} == set(observed)
    assert len({row["tx_id"] for row in members}) == len(members)
    by_scenario = defaultdict(list)
    positions = {}
    previous = (-1,-1)
    for index,row in enumerate(members):
        positions[row["tx_id"]] = index
        x = observed[row["tx_id"]]
        row["network"] = x["network"]
        assert row["execution_outcome"] == x["execution_status"]
        assert (row["slot"],row["tx_index"]) == (x["slot"],x["tx_index"])
        assert (row["slot"],row["tx_index"]) > previous
        previous = row["slot"],row["tx_index"]
        if row["scenario_id"] is not None:
            by_scenario[row["scenario_id"]].append(row)
        else:
            assert row["experimental_label"] == "background_normal"
    assert set(by_scenario) == {s["scenario_id"] for s in source.scenarios}
    assert len(by_scenario) == len(source.scenarios)
    for s in source.scenarios:
        group = by_scenario[s["scenario_id"]]
        assert len(group) == s["transaction_count"] == FAMILIES.get(s["scenario_family"],2)
        assert [positions[row["tx_id"]] for row in group] == list(range(
            positions[group[0]["tx_id"]],positions[group[-1]["tx_id"]]+1))
        assert all(row["scenario_family"] == s["scenario_family"]
                   and row["experimental_label"] == s["experimental_label"]
                   and row["episode_id"] == s["episode_id"]
                   and row["corpus_id"] == s["corpus_id"] for row in group)
        assert sum(row["execution_outcome"] == "success" for row in group) == s["successful"]
        assert (group[0]["slot"],group[0]["tx_index"]) == (s["start_slot"],s["start_position"])
        assert (group[-1]["slot"],group[-1]["tx_index"]) == (s["end_slot"],s["end_position"])
    for name in OBSERVED:
        table = pq.ParquetFile(full/"observed"/f"{name}.parquet")
        assert table.schema_arrow.equals(SCHEMA[name].arrow)
        assert set(table.schema_arrow.names).isdisjoint({
            "scenario_id","corpus_id","scenario_family","experimental_label","episode_id",
            "template_variant","seed","split","behavior"})
    # Every instruction type and program used by a labelled fixture must also occur
    # among the explicitly matched controls of that family.
    with duckdb.connect() as db:
        db.read_parquet(str(full/"observed/instructions.parquet")).create_view("ins")
        ins=db.execute("select tx_id,operation,program_id from ins").fetchall()
    lookup={row["tx_id"]:row for row in members}
    kinds=defaultdict(set)
    for txid,op,program in ins:
        member=lookup[txid]
        kinds[member["scenario_family"],member["experimental_label"]].add((op,program))
    for family in FAMILIES:
        assert kinds[family,"anomaly"] <= kinds[family,"control"]
    return dict(membership=True, boundaries=True, isolated_schema=True, causal_order=True,
                shared_instruction_forms=True)


def variant_coverage(root, members, scenarios, variants):
    by_scenario = defaultdict(list)
    for row in members:
        if row["scenario_id"] is not None:
            by_scenario[row["scenario_id"]].append(row["tx_id"])
    grouped = defaultdict(list)
    for row in members:
        grouped[row["experimental_label"],row["scenario_family"]].append(row["tx_id"])
    result = []
    for variant in variants:
        mode,rate = variant["mode"],variant["rate"]
        metadata = root/f"{mode}-{rate}"/"metadata"
        mask = set(pq.read_table(metadata/"masked_transactions.parquet")["tx_id"].to_pylist())
        statuses = []
        for s in scenarios:
            ids = by_scenario[s["scenario_id"]]
            affected = sum(t in mask for t in ids)
            status = ("complete" if affected == 0 else
                      "unobserved" if mode == "events" and affected == len(ids) else
                      "partial_events" if mode == "events" else "partial_fields")
            statuses.append(dict(corpus_id=s["corpus_id"], scenario_id=s["scenario_id"],
                                 episode_id=s["episode_id"], observation_status=status,
                                 expected_transactions=len(ids),
                                 observed_transactions=len(ids)-affected if mode=="events"
                                 else len(ids), masked_transactions=affected))
        write_rows(metadata/"scenario_coverage.parquet",statuses)
        result.append(dict(**variant, experimental_label="all", scenario_family="all",
                           complete_scenarios=sum(s["observation_status"]=="complete"
                                                  for s in statuses),
                           partial_scenarios=sum(s["observation_status"].startswith("partial")
                                                 for s in statuses),
                           unobserved_scenarios=sum(s["observation_status"]=="unobserved"
                                                    for s in statuses)))
        for (label,family),ids in sorted(grouped.items()):
            affected = sum(t in mask for t in ids)
            result.append(dict(mode=mode,rate=rate,masked_transactions=affected,
                               observed_transactions=len(ids)-affected if mode=="events"
                               else len(ids),total_transactions=len(ids),
                               eligible_nonnull_fields=None,removed_nonnull_fields=None,
                               observed_field_fraction=None,observed_rows=None,
                               experimental_label=label,scenario_family=family,
                               complete_scenarios=None,partial_scenarios=None,
                               unobserved_scenarios=None))
    return result


def build_corpus(config, root, *, variants=True):
    root = Path(root)
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    full = root/"full"
    source = ControlledSource(config)
    report = run(config.base, full, receipt_source=source)
    assertions = validate_membership(source, report, full)
    gt = full/"ground_truth"
    gt.mkdir()
    json_file(gt/"experiment_configuration.json",asdict(config))
    # Economic effects are known only in the synthetic world; never in observed tables.
    json_file(gt/"scenarios.json",source.scenarios)
    write_rows(gt/"membership.parquet",source.members)
    counts = Counter(m["experimental_label"] for m in source.members)
    families = Counter(s["scenario_family"] for s in source.scenarios)
    assert counts["anomaly"] == config.count*7
    assert counts["control"] == config.count*9
    assert counts["background_normal"] == config.base.transactions-config.count*16
    assert len(source.scenarios) == config.count*9
    mask_rows = []
    if variants:
        before = manifest(full)
        mask_rows = make_variants(full, root/"observations", config.base.seed)
        coverage = variant_coverage(root/"observations",source.members,source.scenarios,mask_rows)
        assert manifest(full) == before
    else:
        coverage = []
    return dict(**{k:report[k] for k in ("network","transactions","initial_accounts",
                                         "final_accounts","status","swap_count","checks",
                                         "validation","reconciliation","table_statistics")},
                corpus_id=config.corpus_id, split=config.split, behavior=config.behavior,
                seed=config.base.seed, scenario_count=len(source.scenarios),
                episode_count=sum(s["episode_id"] is not None for s in source.scenarios),
                anomaly_transactions=counts["anomaly"],control_transactions=counts["control"],
                background_transactions=counts["background_normal"],family_counts=dict(families),
                scenarios=source.scenarios, mask_checks=mask_rows, coverage=coverage,
                membership_checks=assertions)


def configurations(base, seeds, pairs, fraction):
    if len(seeds) != 6 or len(set(seeds)) != 6:
        raise ValueError("The pilot requires six independent seeds")
    groups = ("training","training","training","validation","testing","held_out")
    profiles = (
        ("standard",{}),
        ("frequent",dict(activity_sigma=1.5,mean_gap_ms=110,affinity=0.8)),
        ("sparse",dict(activity_sigma=0.8,mean_gap_ms=250,affinity=0.45)),
        ("standard",{}),("frequent",dict(activity_sigma=1.5,mean_gap_ms=110,affinity=0.8)),
        ("reserved",dict(activity_sigma=2.0,mean_gap_ms=80,affinity=0.9,
                         burst_factor=7,amount_sigma=1.8)),
    )
    return [ScenarioConfig(replace(base,seed=seed,**overrides),pairs,fraction,split,name)
            for seed,split,(name,overrides) in zip(seeds,groups,profiles,strict=True)]


def csv_file(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def verify_disjoint(roots, results, references=()):
    networks, txids, accounts, scenarios = set(),set(),set(),set()
    for root,r in zip(roots,results,strict=True):
        assert r["network"] not in networks
        networks.add(r["network"])
        observed = root/"full/observed"
        ids = set(pq.read_table(observed/"transactions.parquet")["tx_id"].to_pylist())
        assert not ids & txids
        txids.update(ids)
        table = pq.read_table(observed/"accounts.parquet",columns=["account_id","account_type"])
        ids = {x["account_id"] for x in table.to_pylist() if x["account_type"]!="program"}
        assert not ids & accounts
        accounts.update(ids)
        ids = {s["scenario_id"] for s in r["scenarios"]}
        assert not ids & scenarios
        scenarios.update(ids)
    for reference in references:
        table=pq.read_table(reference/"transactions.parquet",columns=["network","tx_id"])
        assert not networks & set(table["network"].to_pylist())
        assert not txids & set(table["tx_id"].to_pylist())
        table=pq.read_table(reference/"accounts.parquet",columns=["account_id","account_type"])
        ids={x["account_id"] for x in table.to_pylist() if x["account_type"]!="program"}
        assert not ids & accounts
    assert len({r["corpus_id"] for r in results}) == len(results)
    assert {r["split"] for r in results} == {"training","validation","testing","held_out"}
    assert not {r["behavior"] for r in results if r["split"]=="training"} & {
        r["behavior"] for r in results if r["split"]=="held_out"}
    return dict(unique_networks=len(networks),unique_transactions=len(txids),
                unique_nonprogram_accounts=len(accounts),unique_scenarios=len(scenarios),
                splits_disjoint=True,held_out_behavior=True,reference_corpora=len(references))


def pilot(configs, output, reports, real, *, repeat=True,
          normal_root=Path("data/synthetic")):
    output,reports,real = Path(output),Path(reports),Path(real)
    normal_root=Path(normal_root)
    if output.resolve()==reports.resolve() or output.resolve() in reports.resolve().parents:
        raise ValueError("Data and reports must be separate")
    if reports.resolve() in output.resolve().parents:
        raise ValueError("Data and reports must be separate")
    for p in (output,reports):
        if p.exists():
            raise FileExistsError(p)
        p.parent.mkdir(parents=True,exist_ok=True)
    if not real.is_dir():
        raise FileNotFoundError(real)
    results,roots,statistics,distributions,coverage = [],[],[],[],[]
    summaries,scenario_rows,validation = [],[],[]
    with tempfile.TemporaryDirectory(prefix="scenario-data-",dir=output.parent) as tmp:
        stage=Path(tmp)/"data"
        stage.mkdir()
        with tempfile.TemporaryDirectory(prefix="scenario-reports-",dir=reports.parent) as rt:
            report_stage=Path(rt)/"reports"
            report_stage.mkdir()
            for cfg in configs:
                root=stage/cfg.corpus_id
                start=perf_counter()
                r=build_corpus(cfg,root)
                seconds=perf_counter()-start
                digest=manifest(root)
                reproduced=0
                if repeat:
                    with tempfile.TemporaryDirectory(prefix="scenario-replay-",dir=tmp) as replay:
                        second=Path(replay)/"corpus"
                        build_corpus(cfg,second)
                        if manifest(second)!=digest:
                            raise AssertionError(f"Non-reproducible corpus: {cfg.corpus_id}")
                        reproduced=len(digest)
                # Reuse full exported observations for comparisons; never use labels as input.
                stats=describe_corpus(root/"full",r)
                statistics.extend(stats)
                counts=Counter((s["scenario_family"],s["experimental_label"])
                               for s in r["scenarios"])
                for (family,label),count in sorted(counts.items()):
                    selected=[s for s in r["scenarios"] if s["scenario_family"]==family
                              and s["experimental_label"]==label]
                    distributions.append(dict(corpus_id=r["corpus_id"],split=r["split"],
                                              family=family,label=label,scenarios=count,
                                              transactions=sum(s["transaction_count"]
                                                               for s in selected),
                                              episodes=sum(s["episode_id"] is not None
                                                           for s in selected)))
                for s in r["scenarios"]:
                    effects=s["economic_effects"]
                    positive=(s["scenario_family"]=="cross_pool"
                              and s["settled_swaps"]==2
                              and len(effects)==2
                              and all(e["delta_atoms"]>=0 for e in effects)
                              and any(e["delta_atoms"]>0 for e in effects))
                    scenario_rows.append(dict(**{k:v for k,v in s.items()
                                                 if k!="economic_effects"},split=r["split"],
                                              cross_pool_positive_assets=positive))
                coverage.extend(dict(corpus_id=r["corpus_id"],split=r["split"],**row)
                                for row in r["coverage"])
                summary={k:r[k] for k in ("corpus_id","network","seed","split","behavior",
                                         "transactions","initial_accounts","final_accounts",
                                         "scenario_count","episode_count","anomaly_transactions",
                                         "control_transactions","background_transactions")}
                summary.update(successful=r["status"].get("success",0),
                               failed=r["status"].get("failed",0),settled_swaps=r["swap_count"],
                               seconds=round(seconds,3),reproduced_files=reproduced,
                               output_bytes=sum(f.stat().st_size for f in root.rglob("*")
                                                if f.is_file()))
                summaries.append(summary)
                validation.append(dict(corpus_id=r["corpus_id"],seed=r["seed"],
                                       membership=r["membership_checks"],runtime=r["checks"],
                                       normalization=r["validation"],
                                       reconciliation=r["reconciliation"],
                                       masks=r["mask_checks"],files_sha256=digest,
                                       reproduced_files=reproduced))
                results.append(r)
                roots.append(root)
                print(summary,flush=True)
            references=[real,*(normal_root/f"seed-{seed}/observed" for seed in (11,23,37))]
            isolation=verify_disjoint(roots,results,references)
            real_rows=compare(real,roots,results)
            split_rows=[]
            for split in ("training","validation","testing","held_out"):
                group=[s for s in summaries if s["split"]==split]
                split_rows.append(dict(split=split,corpora=len(group),
                                       corpus_ids=";".join(s["corpus_id"] for s in group),
                                       transactions=sum(s["transactions"] for s in group),
                                       scenarios=sum(s["scenario_count"] for s in group),
                                       anomaly_transactions=sum(s["anomaly_transactions"]
                                                                for s in group),
                                       episodes=sum(s["episode_count"] for s in group)))
            for name,rows in (("scenario_summary",scenario_rows),
                              ("scenario_distribution",distributions),("corpus_summary",summaries),
                              ("split_summary",split_rows),("observation_coverage",coverage),
                              ("real_synthetic_comparison",real_rows),
                              ("background_comparability",statistics)):
                csv_file(report_stage/f"{name}.csv",rows)
            corrected=corrected_normal_plots(normal_root,report_stage)
            json_file(report_stage/"scenario_validation.json",
                      dict(corpora=validation,isolation=isolation,
                           normal_pilot_zero_activity=corrected,
                           excluded_predictors=["identities","global_lifetimes","ground_truth",
                                                "generation_metadata","synthetic_provenance"]))
            render(report_stage,summaries,distributions,scenario_rows,statistics,real_rows,coverage)
            stage.rename(output)
            report_stage.rename(reports)
    return summaries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs=6,default=[101,103,107,109,113,127])
    parser.add_argument("--transactions",type=int,default=10000)
    parser.add_argument("--wallets",type=int,default=245)
    parser.add_argument("--tokens",type=int,default=3)
    parser.add_argument("--pools",type=int,default=5)
    parser.add_argument("--pairs",type=int)
    parser.add_argument("--fraction",type=float,default=0.07)
    parser.add_argument("--output",type=Path,default=Path("data/synthetic/scenarios"))
    parser.add_argument("--reports",type=Path,default=Path("results/simulation/anomalies"))
    parser.add_argument("--real",type=Path,default=Path("data/processed/research"))
    parser.add_argument("--normal-root",type=Path,default=Path("data/synthetic"))
    parser.add_argument("--no-repeat",action="store_true")
    args=parser.parse_args()
    base=Config(transactions=args.transactions,wallets=args.wallets,tokens=args.tokens,
                pools=args.pools)
    configs=configurations(base,args.seeds,args.pairs,args.fraction)
    pilot(configs,args.output,args.reports,args.real,repeat=not args.no_repeat,
          normal_root=args.normal_root)


if __name__=="__main__":
    main()
