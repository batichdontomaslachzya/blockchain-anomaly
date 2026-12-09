"""Evaluation plots using only validation-selected configurations."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from .data import SETS


def save(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=160, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def run(out):
    table = pd.read_csv(out / "metrics.csv")
    pred = pd.read_parquet(out / "predictions.parquet")
    selection = pd.read_csv(out / "validation_selection.csv")
    importance = pd.read_csv(out / "feature_importance.csv")
    plots = out / "plots"
    plots.mkdir(exist_ok=True)
    for (domain, split), rows in table[table.split.ne("validation")].groupby(
            ["domain", "split"], sort=True):
        chosen = selection[(selection.domain == domain) & (selection.scope != "overall")]
        prefix = domain + "_" + split
        p = pred[(pred.domain == domain) & (pred.split == split)]
        fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
        fig_roc, roc_ax = plt.subplots(figsize=(8, 6), layout="constrained")
        prevalence = rows.iloc[0].positives / rows.iloc[0].objects
        ax.axhline(prevalence, linestyle="--", color="gray", label="Observed prevalence")
        roc_ax.plot([0, 1], [0, 1], "--", color="gray", label="Chance")
        fig_cm, axes = plt.subplots(2, 4, figsize=(13, 7), layout="constrained")
        for index, pick in enumerate(chosen.itertuples(index=False)):
            sample = p[(p.feature_set == pick.feature_set) & (p.model == pick.model)]
            metric = rows[(rows.feature_set == pick.feature_set) &
                          (rows.model == pick.model)].iloc[0]
            precision, recall, _ = precision_recall_curve(sample.label, sample.probability)
            fpr, tpr, _ = roc_curve(sample.label, sample.probability)
            label = f"{pick.feature_set}: {pick.model}"
            ax.step(recall, precision, where="post",
                    label=f"{label} ({metric.average_precision:.3f})")
            roc_ax.plot(fpr, tpr, label=f"{label} ({metric.roc_auc:.3f})")
            cm = np.array([[metric.tn, metric.fp], [metric.fn, metric.tp]], dtype=int)
            a = axes.flat[index]
            a.imshow(cm, cmap="Blues", vmin=0)
            for i, j in np.ndindex(cm.shape):
                a.text(j, i, str(cm[i, j]), ha="center", va="center",
                       color="white" if cm[i, j] > cm.max()/2 else "black")
            a.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="Observed label",
                  title=f"{pick.feature_set}\n{pick.model}", aspect="equal")
        for a in list(axes.flat)[len(chosen):]:
            a.axis("off")
        fig_cm.suptitle(f"{domain} | {split} | validation-selected models and thresholds")
        for a, x, y, metric in ((ax, "Recall", "Precision", "AP"),
                                 (roc_ax, "False positive rate", "True positive rate", "AUC")):
            a.set(xlim=(0, 1), ylim=(0, 1.02), xlabel=x, ylabel=y,
                  title=f"{domain} | {split} | validation-selected models ({metric})")
            a.legend(fontsize=7, loc="best")
            a.grid(alpha=.2)
        save(fig, plots / (prefix + "_pr"))
        save(fig_roc, plots / (prefix + "_roc"))
        save(fig_cm, plots / (prefix + "_confusion"))
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
        for a, measure in zip(axes.flat, ("average_precision", "roc_auc", "f1", "mcc"),
                              strict=True):
            grid = rows.pivot(index="feature_set", columns="model", values=measure)
            grid = grid.reindex([s for s in SETS if s in grid.index])
            im = a.imshow(grid, cmap="viridis", vmin=-1 if measure == "mcc" else 0, vmax=1,
                          aspect="auto")
            for i, j in np.ndindex(grid.shape):
                value = grid.iloc[i, j]
                a.text(j, i, f"{value:.3f}", ha="center", va="center",
                       color="white" if value < .5 else "black", fontsize=8)
            a.set(xticks=range(len(grid.columns)), xticklabels=grid.columns,
                  yticks=range(len(grid)), yticklabels=grid.index, title=measure)
            a.tick_params(axis="x", labelrotation=25)
            fig.colorbar(im, ax=a, fraction=.04)
        fig.suptitle(f"{domain} | {split} | all fixed configurations")
        save(fig, plots / (prefix + "_comparison"))
    for domain, rows in importance.groupby("domain"):
        top = rows.nlargest(15, "importance").sort_values("importance")
        fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
        ax.barh(top.feature, top.importance)
        first = top.iloc[0]
        ax.set(title=f"{domain} | validation winner: {first.model} / {first.feature_set}",
               xlabel=first.method.replace("_", " "))
        save(fig, plots / (domain + "_importance"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/models"))
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
