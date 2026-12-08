"""Non-interactive charts of aggregate evidence, with explicit denominators."""

from datetime import datetime

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt  # noqa: E402


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=140, metadata={"Software": "blockchain-anomaly"})
    plt.close(fig)


def charts(output, labels, fields, episodes):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, dataset, dimension in (
        (axes[0], "phishing", "publisher_type"),
        (axes[1], "sandwich", "category"),
    ):
        rows = [r for r in labels if r["dataset"] == dataset and r["dimension"] == dimension]
        ax.bar([r["value"] for r in rows], [r["n"] for r in rows])
        ax.set_title(f"{dataset.capitalize()}: publisher labels")
        ax.set_ylabel("Records")
        ax.tick_params(axis="x", labelrotation=25)
    save(fig, output / "class_distribution.png")

    fig, ax = plt.subplots(figsize=(12, 5))
    for dataset in ("phishing", "sandwich", "phishing_control", "sandwich_control",
                    "meteora", "solarchive"):
        rows = [r for r in labels if r["dataset"] == dataset
                and r["dimension"] == "month" and r["value"]]
        ax.scatter([datetime.strptime(r["value"], "%Y-%m") for r in rows],
                   [r["n"] for r in rows], s=18, label=dataset)
    ax.set_yscale("log")
    ax.set_ylabel("Records per month (log scale; zero months omitted)")
    ax.set_title("Temporal coverage: source timestamps / UTC RPC")
    ax.legend(ncol=2)
    fig.autofmt_xdate()
    save(fig, output / "temporal_coverage.png")

    chosen = ("block_time", "transaction_index", "account_participation",
              "program_call", "decoded_instruction", "paired_balances",
              "settled_transfer_edge", "settled_authority_edge", "settled_pool_edge",
              "actual_swap_amounts")
    cohorts = ("phishing", "phishing_control", "sandwich_control", "sandwich_leg")
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    for ax, table, title in (
        (axes[0], "all_labeled_or_control_subjects", "All source subjects"),
        (axes[1], "observed_transactions", "Conditioned on normalized RPC observation"),
    ):
        lookup = {(r["dataset"], r["field"]): r["present_pct"] for r in fields
                  if r["table"] == table}
        values = [[100 - lookup[(c, f)] if lookup.get((c, f)) is not None
                   else float("nan") for f in chosen] for c in cohorts]
        plot = ax.imshow(values, aspect="auto", vmin=0, vmax=100)
        ax.set_xticks(range(len(chosen)), chosen, rotation=60, ha="right")
        ax.set_yticks(range(len(cohorts)), cohorts)
        ax.set_title(title)
    fig.subplots_adjust(left=0.15, bottom=0.35, wspace=0.12, right=0.88)
    color_axis = fig.add_axes([0.91, 0.35, 0.015, 0.53])
    fig.colorbar(plot, cax=color_axis, label="Missing / no observed evidence (%)")
    fig.savefig(output / "field_missingness.png", dpi=140,
                metadata={"Software": "blockchain-anomaly"})
    plt.close(fig)

    chosen = ("publisher_records", "strict_publisher_order", "at_least_one_rpc_leg",
              "all_rpc_legs", "all_rpc_slots_positions_agree", "structural_graph_ready",
              "structural_graph_ready_all_successful")
    lookup = {r["criterion"]: r["episodes"] for r in episodes}
    values = [lookup[k] for k in chosen]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh([k.replace("_", " ") for k in chosen], values)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("Episodes (symmetric log scale)")
    ax.set_title("Sandwich: publisher records versus observed evidence")
    for y, value in enumerate(values):
        ax.annotate(f"{value:,}", (value, y), xytext=(5, 0), textcoords="offset points")
    ax.invert_yaxis()
    save(fig, output / "sandwich_completeness.png")
