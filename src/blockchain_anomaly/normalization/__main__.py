"""Incremental, read-only-source normalization of local Solana RPC evidence."""

import argparse
import csv
import json
import tempfile
from pathlib import Path

import duckdb

from blockchain_anomaly.config import data_root

from .inputs import normalize_rpc
from .merge import attach, export_group, legacy_registry, merge_observed
from .schema import METADATA, OBSERVED, QUARANTINE, schema_catalog
from .validation import dex_coverage, rows, scalar, validate


def csv_file(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def json_file(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                               default=str) + "\n", encoding="utf-8")


def summary_rows(db, stats, dex):
    result = []
    def add(scope, metric, value):
        result.append(dict(scope=scope, metric=metric, value=value))
    for scope, counts in stats.items():
        for key, value in sorted(counts.items()):
            add(scope, key, value)
    for row in rows(db, """
        select label_kind, count(*) subjects, count(observed_tx_id) observed
        from research_labels group by label_kind order by label_kind
    """):
        add("research", row["label_kind"] + "_subjects", row["subjects"])
        add("research", row["label_kind"] + "_observed", row["observed"])
    for row in rows(db, """
        select coverage_status,count(*) episodes from research_episodes
        group by coverage_status order by coverage_status
    """):
        add("research", "episodes_" + row["coverage_status"], row["episodes"])
    add("quarantine", "episodes", scalar(db, "select count(*) from quarantine_check_episodes"))
    add("research", "unique_observed_episode_legs", scalar(db, """
        select count(distinct observed_tx_id) from research_episode_transactions
    """))
    add("research", "dex_review_episodes", len(dex))
    add("research", "dex_review_all_legs_verified_actual",
        sum(r["legs"] == r["legs_with_verified_actual"] for r in dex))
    add("cross_corpus", "signature_overlap", scalar(db, """
        select count(*) from research_transactions a join independent_transactions b
        using(network,tx_id)
    """))
    return result


def run(root, legacy, output, reports):
    root, legacy, output, reports = (p.resolve() for p in (root, legacy, output, reports))
    if (not legacy.is_relative_to(root) or output.is_relative_to(root)
            or reports.is_relative_to(root) or output == reports
            or output.is_relative_to(reports) or reports.is_relative_to(output)):
        raise ValueError("Invalid input/output separation")
    for path in (output, reports):
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise FileExistsError(f"Output already exists: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
    research_paths = sorted((root / "raw/blockchain").rglob("rpc*.sqlite"))
    independent_paths = sorted((root / "independent_test").rglob("rpc*.sqlite"))
    if not research_paths or not independent_paths:
        raise FileNotFoundError("Expected research and independent RPC caches")
    source_paths = [*research_paths, *independent_paths, *legacy.glob("*/*.parquet")]
    input_metadata = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in source_paths}
    with tempfile.TemporaryDirectory(prefix="normalize-", dir=output.parent) as temp:
        scratch = Path(temp)
        normalized = scratch / "normalized"
        report_dir = scratch / "reports"
        report_dir.mkdir()
        stats, quality, tables = {}, {}, []
        db = duckdb.connect(str(scratch / "scratch.duckdb"))
        try:
            db.execute("set memory_limit='2GB'; set threads=2; set preserve_insertion_order=false")
            db.execute("set timezone='UTC'")
            attach(db, legacy / "main", "old_")
            attach(db, legacy / "quarantine", "rejected_")
            existing, repair = legacy_registry(db)
            print(f"Legacy transactions: {len(existing)}; targeted CPI repairs: {len(repair)}",
                  flush=True)
            refs, stats["research"] = normalize_rpc(
                research_paths, root, scratch / "increment", existing, repair)
            db.register("current_refs", refs)
            attach(db, scratch / "increment", "new_")
            merge_observed(db, "new_", old=True)
            export_group(db, normalized / "research", (*OBSERVED, *METADATA))
            export_group(db, normalized / "quarantine", QUARANTINE, "quarantine_")
            result, quality["research"] = validate(
                db, normalized / "research", "research", "research_")
            tables.extend(result)
            result, quality["quarantine"] = validate(
                db, normalized / "quarantine", "quarantine", "quarantine_check_", "research_")
            tables.extend(result)
            dex = dex_coverage(db, "research_")
            db.unregister("current_refs")
            refs, stats["independent"] = normalize_rpc(
                independent_paths, root, scratch / "independent_increment")
            db.register("current_refs", refs)
            attach(db, scratch / "independent_increment", "ind_")
            merge_observed(db, "ind_")
            export_group(db, normalized / "independent",
                         (*OBSERVED, "observation_coverage", "provenance"))
            result, quality["independent"] = validate(
                db, normalized / "independent", "independent", "independent_")
            tables.extend(result)
            summary = summary_rows(db, stats, dex)
            for scope in ("research", "independent"):
                n = scalar(db, f"select count(*) from {scope}_transactions")
                if n != stats[scope]["unique"]:
                    raise ValueError(f"{scope}: source/normalized transaction count mismatch")
            quality["source_comparison"] = {
                "research_rpc_files": len(research_paths),
                "independent_rpc_files": len(independent_paths),
                "rpc_stats": stats,
                "legacy_transactions": len(existing),
                "targeted_reparse": len(repair),
                "previous_full_episodes_reviewed": len(dex),
                "counts": {f"{r['scope']}/{r['metric']}": r["value"] for r in summary},
                "scope": "RPC research, independent RPC, publisher order quarantine",
                "excluded": "Meteora and SolArchive remain separate legacy background archives",
                "conflicts": "Flagged in observation_coverage; exclude from predictive views",
                "dimensions": "Global evidence and lifetimes are not causal predictors",
                "dex": "Actual amounts absent unless unambiguously attributed to swap execution",
                "labels": "Controls are unverified; publisher roles are metadata only",
            }
            quality["source_metadata_unchanged"] = all(
                (p.stat().st_size, p.stat().st_mtime_ns) == state
                for p, state in input_metadata.items())
            if not quality["source_metadata_unchanged"]:
                raise ValueError("Source file metadata changed")
            csv_file(report_dir / "normalization_summary.csv", summary)
            csv_file(report_dir / "table_statistics.csv", tables)
            csv_file(report_dir / "dex_coverage.csv", dex)
            json_file(report_dir / "schema_catalog.json", schema_catalog())
            json_file(report_dir / "normalization_quality.json", quality)
            failures = {scope: result["errors"] for scope, result in quality.items()
                        if isinstance(result, dict) and result.get("errors")}
            if failures:
                raise ValueError(f"Integrity checks failed: {failures}")
        finally:
            db.close()
        if output.exists():
            output.rmdir()
        if reports.exists():
            reports.rmdir()
        normalized.rename(output)
        report_dir.rename(reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", required=True, help="Existing normalized path under data root")
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--reports", type=Path, default=Path("results/normalization"))
    args = parser.parse_args()
    root = data_root()
    run(root, root / args.legacy, args.output, args.reports)


if __name__ == "__main__":
    main()
