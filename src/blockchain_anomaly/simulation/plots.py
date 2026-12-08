"""Pilot diagnostics: separate assets and seed populations."""
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render(results, path):
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(path/name, dpi=140)
        plt.close(fig)

    n = len(results)
    fig, axes = plt.subplots(n, 1, figsize=(11, 3.8*n), squeeze=False)
    for result, ax in zip(results, axes[:, 0], strict=True):
        counts = {(r["operation"], r["outcome"]): r["count"]
                  for r in result["operation_counts"]}
        kinds = sorted({key[0] for key in counts})
        bottom = [0]*len(kinds)
        for outcome in ("settled", "attempted", "rolled_back", "not_reached"):
            values = [counts.get((kind, outcome), 0) for kind in kinds]
            ax.bar(kinds, values, bottom=bottom, label=outcome)
            bottom = [a+b for a,b in zip(bottom, values, strict=True)]
        ax.tick_params(axis="x", labelrotation=25)
        ax.set(title=f"Seed {result['seed']}", ylabel="Instructions")
        ax.legend(fontsize=8)
    save(fig, "operation_types.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    for result in results:
        arrivals = dict(result["arrivals"])
        bins = range(max(arrivals)+1)
        ax.plot([k*10 for k in bins], [arrivals.get(k, 0) for k in bins],
                label=f"Seed {result['seed']}", alpha=0.8)
    ax.set(xlabel="Virtual time (seconds)", ylabel="Transactions per 10 seconds",
           title="Arrival process")
    ax.legend()
    save(fig, "transaction_dynamics.png")

    columns = max(1, max(len(r["amounts"]) for r in results))
    fig, axes = plt.subplots(n, columns, figsize=(3.8*columns, 3*n), squeeze=False)
    for result, axs in zip(results, axes, strict=True):
        for ax, (asset, amounts) in zip(axs, sorted(result["amounts"].items())):
            ax.hist([math.log10(v+1) for v in amounts], bins=25)
            ax.set(title=f"Seed {result['seed']} / {asset[:8]}",
                   xlabel="log10(atomic units + 1)", ylabel="Settled transfer events")
        if not result["amounts"]:
            axs[0].text(0.5, 0.5, "No settled transfers", ha="center")
        for ax in axs[max(1, len(result["amounts"])):]:
            ax.set_visible(False)
    save(fig, "transfer_amounts.png")

    columns = max(len(r["reserves"]) for r in results)
    fig, axes = plt.subplots(n, columns, figsize=(3.4*columns, 3*n), squeeze=False)
    for result, axs in zip(results, axes, strict=True):
        for ax, (pool, trace) in zip(axs, sorted(result["reserves"].items())):
            x, a, b = zip(*trace, strict=True)
            ax.plot(x, [v/a[0] for v in a], label="Reserve A / initial")
            ax.plot(x, [v/b[0] for v in b], label="Reserve B / initial")
            ax.set(title=f"Seed {result['seed']} / {pool[:8]}",
                   xlabel="Transaction index", ylabel="Relative reserve")
            ax.legend(fontsize=7)
        for ax in axs[len(result["reserves"]):]:
            ax.set_visible(False)
    save(fig, "amm_reserves.png")

    render_population_status(results, path)


def render_population_status(results, path, *, activity_name="account_activity.png",
                             status_name="execution_status.png"):
    """Consistent status colors and a zero-inclusive participation ECDF."""
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(path/name, dpi=140)
        plt.close(fig)

    n = len(results)
    fig, ax = plt.subplots(figsize=(9, 5))
    for result in results:
        values = sorted(result["account_participation"])
        zero = sum(v == 0 for v in values)
        # Start at the origin and preserve inactive accounts in the denominator.
        ax.step([0, *values], [0, *((i+1)/len(values) for i in range(len(values)))],
                where="post", label=f"Seed {result['seed']} (zero: {zero}/{len(values)})")
    ax.set(xscale="symlog", xlabel="Transactions involving an account (excluding fee treasury)",
           ylabel="Empirical cumulative fraction", title="Account activity")
    ax.legend()
    save(fig, activity_name)

    fig, ax = plt.subplots(figsize=(8, 5))
    for index, result in enumerate(results):
        success = result["status"].get("success", 0)
        failed = result["status"].get("failed", 0)
        ax.bar(index, success, color="#55A868", label="Success" if index == 0 else None)
        ax.bar(index, failed, bottom=success, color="#C44E52",
               label="Failed" if index == 0 else None)
        ax.text(index, success+failed, f"{100*failed/(success+failed):.2f}% failed",
                ha="center", va="bottom")
    ax.set_xticks(range(n), [str(r["seed"]) for r in results])
    ax.set(xlabel="Seed", ylabel="Transactions", title="Execution status")
    ax.legend()
    save(fig, status_name)
