"""Run the data audit without changing the source directory."""

import argparse
import csv
import importlib.metadata
import json
import platform
import tempfile
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

from blockchain_anomaly.config import data_root

from . import metrics
from .plots import charts
from .storage import (
    attach_normalized,
    decode_signature,
    fingerprint,
    load_controls,
    load_phishing,
    load_rpc,
    load_sandwich,
    valid_address,
)


def run(root, normalized, controls, output):
    root, normalized, controls, output = (
        p.resolve() for p in (root, normalized, controls, output)
    )
    if (
        output.is_relative_to(root)
        or not normalized.is_relative_to(root)
        or not controls.is_relative_to(root)
    ):
        raise ValueError("Inputs must be under the data root; outputs must be outside it.")
    phishing = root / "raw/phishing/SolPhishHunter/final_results.csv"
    parts = sorted((root / "raw/sandwich/data_v3").glob("part-*.bin"))
    if not parts:
        raise FileNotFoundError("No sandwich parts found")
    manifest = root / "raw/sandwich/data_v3/MANIFEST.tsv"
    control_files = [controls / f"{family}.jsonl" for family in ("phishing", "sandwich")]
    rpc_files = sorted((root / "raw/blockchain").rglob("rpc*.sqlite"))
    independent = root / "independent_test"
    if independent.is_dir():
        rpc_files += sorted(independent.rglob("rpc*.sqlite"))
    parquet = sorted(normalized.glob("*/*.parquet"))
    archive_files = sorted((root / "raw/blockchain/solarchive").rglob("*.parquet"))
    meteora_files = sorted((root / "raw/controls/meteora").glob("*.csv"))
    files = [phishing, manifest, *parts, *control_files, *rpc_files, *parquet,
             *archive_files, *meteora_files]
    before = fingerprint(files, root)
    with manifest.open(encoding="utf-8", newline="") as stream:
        hashes = {r["file"]: r for r in csv.DictReader(stream, delimiter="\t")}
    manifest_errors = [
        path.name for path in parts
        if path.name not in hashes
        or hashes[path.name]["sha256"] != before[path.relative_to(root).as_posix()]["sha256"]
        or int(hashes[path.name]["bytes"]) != path.stat().st_size
    ]
    if manifest_errors:
        raise ValueError(f"Sandwich manifest mismatch: {manifest_errors}")
    output.mkdir(parents=True, exist_ok=True)
    # Temporary database is disposable, not a copied dataset or a tracked artifact.
    with tempfile.TemporaryDirectory(prefix="analysis-", dir=output) as temp:
        db = duckdb.connect(str(Path(temp) / "scratch.duckdb"))
        try:
            db.execute("set memory_limit='1GB'; set threads=2; set preserve_insertion_order=false")
            db.execute("set timezone='UTC'")
            db.create_function("valid_address", valid_address, ["VARCHAR"], "BOOLEAN")
            db.create_function(
                "decode_signature", decode_signature, ["VARCHAR"], "BLOB", null_handling="special"
            )
            load_phishing(db, phishing)
            load_sandwich(db, parts)
            load_controls(db, control_files)
            rpc_stats = load_rpc(db, rpc_files, root)
            attach_normalized(db, normalized)
            print("Aggregating evidence", flush=True)
            metrics.prepare(db)
            datasets = metrics.dataset_summary(db)
            labels = metrics.label_distribution(db)
            fields = metrics.field_coverage(db)
            rpc = metrics.rpc_coverage(db)
            episodes = metrics.episode_completeness(db)
            graph = metrics.graph_readiness(db)
            quality = metrics.quality(db)
        finally:
            db.close()
    quality["rpc_sources"] = rpc_stats
    quality["raw_archive"] = [
        {"path": f.relative_to(root).as_posix(), "rows": pq.ParquetFile(f).metadata.num_rows,
         "fields": pq.ParquetFile(f).schema_arrow.names}
        for f in archive_files
    ]
    quality["raw_meteora"] = []
    for path in meteora_files:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            fields_csv = next(reader)
            n = sum(1 for _ in reader)
        quality["raw_meteora"].append(
            {"path": path.relative_to(root).as_posix(), "rows": n, "fields": fields_csv}
        )
    quality["source_fingerprints"] = before
    quality["manifest"] = {"local_parts": len(parts), "published_parts": len(hashes),
                           "all_local_hashes_match": not manifest_errors}
    quality["environment"] = {"python": platform.python_version(),
                              **{name: importlib.metadata.version(name)
                                 for name in ("duckdb", "pyarrow", "matplotlib")}}
    if fingerprint(files, root) != before:
        raise RuntimeError("Source file contents or metadata changed during analysis")
    quality["source_integrity_verified"] = True
    for name, rows in (
        ("dataset_summary", datasets), ("label_distribution", labels),
        ("field_coverage", fields), ("rpc_coverage", rpc),
        ("episode_completeness", episodes), ("graph_readiness", graph),
    ):
        metrics.save_csv(output / f"{name}.csv", rows)
    (output / "data_quality.json").write_text(
        json.dumps(quality, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    charts(output, labels, fields, episodes)
    print("Wrote six CSV files, one JSON and four charts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalized", type=Path, required=True,
                        help="Directory containing main, quarantine, meteora and solarchive")
    parser.add_argument("--controls", type=Path, required=True,
                        help="Directory containing matched phishing.jsonl and sandwich.jsonl")
    parser.add_argument("--output", type=Path, default=Path("results/data_analysis"))
    args = parser.parse_args()
    root = data_root()
    run(root, root / args.normalized, root / args.controls, args.output)


if __name__ == "__main__":
    main()
