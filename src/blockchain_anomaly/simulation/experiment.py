"""Bounded multi-seed pilot, reproducibility checks and compact research artifacts."""
import csv
import hashlib
import tempfile
import threading
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from .export import json_file, run


def manifest(directory):
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            with path.open("rb") as stream:
                result[path.relative_to(directory).as_posix()] = (
                    hashlib.file_digest(stream, "sha256").hexdigest())
    return result


def measured_run(cfg, directory):
    # psutil is optional; the local pilot uses process working-set sampling.
    try:
        import psutil
        process = psutil.Process()
    except ImportError:
        process = None
    samples = []
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            samples.append(process.memory_info().rss)
            stop.wait(0.025)

    thread = None
    if process is not None:
        samples.append(process.memory_info().rss)
        thread = threading.Thread(target=sample, daemon=True)
        thread.start()
    start = perf_counter()
    try:
        report = run(cfg, directory)
    finally:
        elapsed = perf_counter() - start
        stop.set()
        if thread is not None:
            thread.join()
            samples.append(process.memory_info().rss)
    return report, dict(seconds=elapsed, transactions_per_second=cfg.transactions/elapsed,
                        rss_baseline_bytes=samples[0] if samples else None,
                        rss_peak_sampled_bytes=max(samples) if samples else None,
                        rss_method="25ms process RSS samples" if samples else "unavailable")


def csv_file(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pilot(base, seeds, output, reports, *, repeat=True):
    output, reports = Path(output), Path(reports)
    if output.resolve() == reports.resolve() or output.resolve() in reports.resolve().parents:
        raise ValueError("Data and reports must be separate")
    if reports.resolve() in output.resolve().parents:
        raise ValueError("Data and reports must be separate")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be unique")
    for path in (output, reports):
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)

    summaries, distributions, metrics, invariants, plots = [], [], [], [], []
    with tempfile.TemporaryDirectory(prefix="simulation-pilot-", dir=output.parent) as tmp:
        stage = Path(tmp)/"data"
        stage.mkdir()
        with tempfile.TemporaryDirectory(prefix="simulation-reports-", dir=reports.parent) as rtmp:
            report_stage = Path(rtmp)/"results"
            report_stage.mkdir()
            for seed in seeds:
                cfg = replace(base, seed=seed)
                directory = stage/f"seed-{seed}"
                result, cost = measured_run(cfg, directory)
                hashes = manifest(directory)
                if repeat:
                    with tempfile.TemporaryDirectory(prefix="replay-", dir=tmp) as replay:
                        run(cfg, Path(replay))
                        if manifest(Path(replay)) != hashes:
                            raise AssertionError(f"Non-reproducible output for seed {seed}")
                summary = dict(seed=seed, network=result["network"],
                               initial_accounts=result["initial_accounts"],
                               final_accounts=result["final_accounts"],
                               wallets=result["wallets"], tokens=result["assets"],
                               pools=result["pools"], transactions=result["transactions"],
                               successful=result["status"].get("success", 0),
                               failed=result["status"].get("failed", 0),
                               settled_swaps=result["swap_count"],
                               instructions=sum(r["count"] for r in result["operation_counts"]),
                               slots=result["slot_count"], virtual_ms=result["virtual_ms"],
                               seconds=round(cost["seconds"], 3),
                               tx_per_second=round(cost["transactions_per_second"], 2),
                               peak_rss_bytes=cost["rss_peak_sampled_bytes"],
                               output_bytes=sum(f.stat().st_size for f in directory.rglob("*")
                                                if f.is_file()),
                               reproduced_files=len(hashes) if repeat else 0)
                summaries.append(summary)
                distributions.extend(dict(seed=seed, **r) for r in result["operation_counts"])
                metrics.append(dict(seed=seed, **cost,
                                    failure_reasons=result["failure_reasons"],
                                    table_statistics=result["table_statistics"],
                                    sha256=hashes, bytes=summary["output_bytes"],
                                    activity_min=min(result["account_activity"]),
                                    activity_max=max(result["account_activity"])))
                invariants.append(dict(seed=seed, runtime=result["checks"],
                                       normalization=result["validation"],
                                       reconciliation=result["reconciliation"],
                                       identical_files=len(hashes) if repeat else None))
                plots.append(result)
                print(summary, flush=True)
            from .plots import render
            render(plots, report_stage)
            csv_file(report_stage/"simulation_summary.csv", summaries)
            csv_file(report_stage/"operation_distribution.csv", distributions)
            json_file(report_stage/"invariant_checks.json", invariants)
            json_file(report_stage/"simulation_metrics.json", metrics)
            if output.exists():
                output.rmdir()
            if reports.exists():
                reports.rmdir()
            stage.rename(output)
            report_stage.rename(reports)
    return summaries
