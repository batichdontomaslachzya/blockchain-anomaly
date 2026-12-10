"""Comparative charts from saved metrics and raw WL distinguishability."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd

APPROACHES = ("baseline", "graph_only", "combined", "wl_svm", "wl_logistic_regression",
              "wl_catboost", "combined_wl")
LABELS = ("Baseline", "Graph features", "Combined features", "WL SVM", "WL LR",
          "WL CatBoost", "Combined + WL")


def selected_comparison(metrics):
    table = metrics.copy()
    table["comparison"] = table.approach
    mask = table.approach.eq("wl")
    table.loc[mask, "comparison"] = "wl_" + table.loc[mask, "model"]
    keys = ["domain", "comparison", "model", "representation", "depth"]
    val = table[table.split.eq("validation")].sort_values(
        ["average_precision", "f1", "model", "depth", "representation"],
        ascending=[False, False, True, True, True])
    best = val.drop_duplicates(["domain", "comparison"])[keys]
    return table.merge(best, on=keys, validate="many_to_one")


def make_plots(out):
    metrics = selected_comparison(pd.read_csv(out / "metrics.csv"))
    metrics.to_csv(out / "comparison.csv", index=False)
    evaluation = metrics[~metrics.split.eq("validation")]
    cohorts = list(evaluation.groupby(["domain", "split"], sort=False))
    fig, axes = plt.subplots(3, 3, figsize=(16, 13), sharey=True, layout="constrained")
    for ax, ((domain, split), table) in zip(axes.flat, cohorts):
        table = table.set_index("comparison").reindex(APPROACHES)
        pos = range(len(APPROACHES))
        ax.bar([p-.18 for p in pos], table.average_precision, .36, label="AP")
        ax.bar([p+.18 for p in pos], table.f1, .36, label="F1")
        ax.set_xticks(list(pos), LABELS, rotation=50, ha="right", fontsize=8)
        label = split.replace("unseen_train_validation_signers", "unseen train+val signers")
        label = label.replace("unseen_train_signers", "unseen train signers")
        ax.set_title(f"{domain} / {label}", fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=.2)
    for ax in list(axes.flat)[len(cohorts):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right")
    fig.suptitle("Validation-selected models on reused exploratory cohorts")
    fig.savefig(out / "quality.png", dpi=160)
    plt.close(fig)
    collision = pd.read_csv(out / "distinguishability.csv")
    data = collision[(collision.split == "all_research") & (collision.view == "raw_wl")]
    fig, axes = plt.subplots(3, 3, figsize=(13, 11), layout="constrained")
    fields = ("accuracy_upper_bound", "unique_representations", "mixed_label_groups")
    for i, (domain, table) in enumerate(data.groupby("domain", sort=True)):
        for j, field in enumerate(fields):
            ax = axes[i, j]
            for offset, (rep, part) in zip(
                (-.09, 0, .09), table.groupby("representation", sort=False), strict=True
            ):
                ax.plot(part.depth + offset, part[field], marker="o", label=rep)
            ax.set_title(f"{domain} / {field.replace('_', ' ')}", fontsize=9)
            ax.set_xlabel("WL iterations")
            ax.set_xticks([1, 2, 3, 5])
            if j == 0:
                ax.set_ylim(0.45, 1.02)
            else:
                ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Raw WL histogram distinguishability (pooled retrospective cohorts; markers offset for visibility)")
    fig.savefig(out / "distinguishability.png", dpi=160)
    plt.close(fig)
