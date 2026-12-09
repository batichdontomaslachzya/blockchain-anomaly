"""Visualize frozen feature-group contributions and observation loss."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .robustness import MODELS

SETS = ("baseline", "baseline_structural", "baseline_connectivity",
        "baseline_heterogeneous", "combined")
LABELS = ("Baseline", "+ Structural", "+ Connectivity", "+ Heterogeneous", "Combined")
METRICS = ("average_precision", "recall", "f1", "mcc", "end_to_end_recall")
TITLES = ("AP", "Recall (observed)", "F1 (observed)", "MCC (observed)", "Recall (all)")


def save(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def run(out):
    m = pd.read_csv(out / "metrics.csv")
    a = pd.read_csv(out / "ablation.csv")
    plots = out / "plots"
    plots.mkdir(exist_ok=True)
    for split in ("test", "held_out"):
        part = a[a.split.eq(split)]
        # Separate real and synthetic panels; shared symmetric scale for each metric.
        for metric in ("average_precision", "recall", "f1", "mcc"):
            domains = list(part.domain.unique())
            vmax = max(.01, part["delta_" + metric].abs().max())
            fig, axes = plt.subplots(1, len(domains), figsize=(4.5*len(domains), 4.1),
                                     squeeze=False, layout="constrained")
            for ax, domain in zip(axes.flat, domains):
                grid = part[part.domain.eq(domain)].pivot(
                    index="model", columns="feature_set", values="delta_" + metric)
                grid = grid.reindex(index=MODELS, columns=SETS[1:])
                im = ax.imshow(grid, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
                for i, j in np.ndindex(grid.shape):
                    ax.text(j, i, f"{grid.iloc[i,j]:+.3f}", ha="center", va="center",
                            fontsize=9, color="white" if abs(grid.iloc[i,j])>.65*vmax else "black")
                ax.set(xticks=range(4), xticklabels=LABELS[1:], yticks=range(3),
                       yticklabels=["LR", "RF", "CatBoost"], title=domain)
                ax.tick_params(axis="x", rotation=35)
            fig.colorbar(im, ax=axes.ravel().tolist(), fraction=.025, label="Delta vs baseline")
            fig.suptitle(f"{split}: {metric} contribution on full observations")
            save(fig, plots / f"ablation_{split}_{metric}")
    for domain in m.domain.unique():
        if domain == "real":
            continue
        for split in ("test", "held_out"):
            part = m[(m.domain == domain) & (m.split == split)]
            for kind in ("events", "fields"):
                modes = ["full", *(f"{kind}-{level}" for level in (10, 25, 50))]
                fig, axes = plt.subplots(3, 5, figsize=(18, 9), layout="constrained")
                for i, model in enumerate(MODELS):
                    for j, (metric, title) in enumerate(zip(METRICS, TITLES)):
                        ax = axes[i, j]
                        for fs, label in zip(SETS, LABELS):
                            series = part[(part.model == model) & (part.feature_set == fs)]
                            values = series.set_index("mode").reindex(modes)[metric]
                            ax.plot([0,10,25,50], values, marker="o", label=label)
                        ax.set(xticks=[0,10,25,50], ylim=(-1.05,1.05) if metric=="mcc"
                               else (-.03,1.03), title=title if i==0 else "")
                        if j==0:
                            ax.set_ylabel(model)
                        if i==2:
                            ax.set_xlabel("Nominal mask (%)")
                        ax.grid(alpha=.2)
                handles, labels = axes[0,0].get_legend_handles_labels()
                fig.legend(handles, labels, loc="outside lower center", ncols=5)
                fig.suptitle(f"{domain} / {split} / {kind}: fixed thresholds")
                save(fig, plots / f"{domain}_{split}_{kind}_quality")
            fig, axes = plt.subplots(1, 2, figsize=(10,4), layout="constrained")
            subset = part[(part.model == MODELS[0]) & (part.feature_set == "baseline")]
            for ax, kind in zip(axes, ("events", "fields")):
                modes = ["full", *(f"{kind}-{level}" for level in (10,25,50))]
                subset_ordered = subset.set_index("mode").reindex(modes)
                for col,label in (("coverage","All"),("positive_coverage","Positive"),
                                  ("control_coverage","Control")):
                    ax.plot([0,10,25,50], subset_ordered[col], marker="o", label=label)
                ax.set(title=kind, xticks=[0,10,25,50], xlabel="Nominal mask (%)",
                       ylim=(-.03,1.03), ylabel="Object coverage")
                ax.legend()
                ax.grid(alpha=.2)
            fig.suptitle(f"{domain} / {split}: surviving objects")
            save(fig, plots / f"{domain}_{split}_coverage")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/robustness"))
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
