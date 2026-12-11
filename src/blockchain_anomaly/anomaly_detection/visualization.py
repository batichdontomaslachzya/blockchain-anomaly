"""Visualize evaluation cohorts without selecting models on evaluation labels."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

DISPLAY = {"isolation_forest": "Isolation Forest", "local_outlier_factor": "LOF",
           "one_class_svm": "One-Class SVM", "elliptic_envelope": "Elliptic Envelope",
           "pca_reconstruction": "PCA error"}


def label(row):
    model = DISPLAY.get(row.model, row.model)
    return f"{row.source}: {model} / {row.feature_set}"


def quality(figure_path, table, title):
    fig, axes = plt.subplots(1, 2, figsize=(13, max(4.5, .39*len(table)+1.5)),
                             sharey=True, layout="constrained")
    names = [label(r) for r in table.itertuples()]
    colors = table.source.map({"control_trained": "#247a85", "prior_ml": "#8b6f47",
                               "prior_wl": "#6c5495"}).tolist()
    for ax, metric, name in zip(axes, ("average_precision", "f1"), ("AP", "F1")):
        values = table[metric].to_numpy()
        ax.barh(np.arange(len(table)), np.nan_to_num(values), color=colors)
        ax.set_xlim(0, 1.13)
        ax.set_title(name)
        ax.grid(axis="x", alpha=.2)
        for i, value in enumerate(values):
            ax.text((value if np.isfinite(value) else 0)+.012, i,
                    f"{value:.3f}" if np.isfinite(value) else "N/A", va="center", fontsize=8)
    axes[0].set_yticks(np.arange(len(names)), names, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle(title)
    fig.savefig(figure_path, dpi=140)
    plt.close(fig)


def curves(path, chosen, pred, title):
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    prevalence = None
    for row in chosen.itertuples():
        p = pred[(pred.source == row.source) & (pred.model == row.model) &
                 (pred.feature_set == row.feature_set)]
        if row.source != "control_trained":
            p = p[(p.representation == row.representation) & (p.depth == row.depth)]
        if len(p) != row.objects or len(set(p.label)) != 2:
            raise ValueError("Invalid PR cohort")
        precision, recall, _ = precision_recall_curve(p.label, p.score)
        ax.step(recall, precision, where="post", linewidth=1.3,
                label=f"{label(row)} (AP {row.average_precision:.3f})")
        prevalence = p.label.mean()
    ax.axhline(prevalence, color="gray", ls=":", label="positive prevalence")
    ax.set(xlim=(0, 1.01), ylim=(0, 1.03), xlabel="Recall", ylabel="Precision",
           title=title)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def distributions(path, selected, pred, title):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, row in zip(axes.ravel(), selected.itertuples()):
        p = pred[(pred.model == row.model) & (pred.feature_set == row.feature_set)]
        for target, name, color in ((0, "control (proxy if real)", "#247a85"),
                                    (1, "positive", "#b25840")):
            values = np.sort(p.loc[p.label.eq(target), "score"].to_numpy())
            if len(values):
                ax.step(values, np.arange(1, len(values)+1)/len(values), where="post",
                        color=color, label=f"{name} (n={len(values)})")
        ax.axvline(row.threshold, color="black", linestyle="--", label="validation threshold")
        if np.ptp(p.score) > 1000:
            # Monotonic symmetric log scaling retains extreme novelty scores.
            scale = max(float(np.quantile(np.abs(p.score), .1)), 1e-9)
            ax.set_xscale("symlog", linthresh=scale)
        ax.set(title=f"{DISPLAY.get(row.model, row.model)} / {row.feature_set}",
               xlabel="Raw anomaly score", ylabel="Empirical CDF", ylim=(0, 1.04))
        ax.legend(fontsize=7)
        ax.grid(alpha=.15)
    for ax in axes.ravel()[len(selected):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run(out):
    metrics = pd.read_csv(out/"metrics.csv")
    selected = pd.read_csv(out/"comparison.csv")
    pred = pd.read_parquet(out/"predictions.parquet")
    prior = pd.read_parquet(out/"prior_predictions.parquet")
    all_pred = pd.concat([pred, prior], ignore_index=True)
    plots = out/"plots"
    plots.mkdir(exist_ok=True)
    for (domain, split), frame in selected.groupby(["domain", "split"]):
        if split == "validation":
            continue
        title = f"{domain} / {split} (exploratory)"
        stem = f"{domain}_{split}"
        quality(plots/f"{stem}_comparison.png", frame, title + " | validation-selected")
        all_new = metrics[(metrics.domain == domain) & (metrics.split == split)]
        quality(plots/f"{stem}_feature_sets.png", all_new, title + " | all feature sets")
        p = all_pred[(all_pred.domain == domain) & (all_pred.split == split)]
        if frame.positives.lt(frame.objects).all() and frame.positives.gt(0).all():
            curves(plots/f"{stem}_pr.png", frame, p, title)
        new = frame[frame.source.eq("control_trained")]
        distributions(plots/f"{stem}_scores.png", new, p[p.source.eq("control_trained")],
                      title + " | raw anomaly score distributions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/anomaly_detection"))
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
