"""Rendering and verification of publication figures from frozen artifacts."""
import hashlib
import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageDraw

BLUE = "#27658A"
TEAL = "#268477"
ORANGE = "#B66A2B"
RED = "#A53D45"
GRAY = "#65717A"
INK = "#263846"
PALE = "#EFF4F7"
COLORS = [BLUE, TEAL, ORANGE, RED, "#695A94", GRAY]
MODEL = {
    "lightgbm": "LightGBM", "catboost": "CatBoost", "xgboost": "XGBoost",
    "random_forest": "Случайный лес", "logistic_regression": "Логистическая регрессия",
    "svm": "SVM", "isolation_forest": "Isolation Forest",
    "local_outlier_factor": "LOF", "one_class_svm": "One-Class SVM",
    "pca_reconstruction": "PCA (остаток)", "outer_signer_overlap": "Общий подписант",
    "rule_outer_signer": "Правило подписанта", "rule_direction": "Правило направления",
}
FEATURE = {
    "baseline": "Базовые", "graph_only": "Графовые", "combined": "Объединённые",
    "baseline_structural": "+ структура", "baseline_connectivity": "+ связность",
    "baseline_heterogeneous": "+ типы связей", "combined_without_redundancy": "Без дублей",
    "heterogeneous_graph": "Разнородные", "topology_only": "Топология",
    "missingness_diagnostic": "Пропуски", "common_baseline": "Общие базовые",
    "common_graph": "Общие графовые", "strict_baseline": "Строгие базовые",
    "strict_graph": "Строгие графовые", "shared_dedup_graph": "Общие графовые без дублей",
    "strict_dedup_graph": "Строгие графовые без дублей", "structural_rule": "Правило",
}
METRIC = {
    "accounts": "Аккаунты", "fee_atoms": "Комиссия", "inner_instructions": "Внутренние инструкции",
    "instructions": "Инструкции", "operand_count": "Операнды", "payer_repeat": "Повтор плательщика",
    "programs": "Программы", "readonly": "Только чтение", "same_slot": "Тот же слот",
    "signers": "Подписанты", "slot_gap": "Интервал слотов", "writable": "Доступ на запись",
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
    "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#BAC5CD", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white", "svg.fonttype": "path",
    "legend.frameon": False, "axes.unicode_minus": True, "mathtext.fontset": "dejavusans",
})


def label(row):
    name = MODEL[row.model]
    if row.method == "wl":
        return ("Объединённые + WL / " if row.features.startswith("combined") else "WL / ") + name
    return name + (" / " + FEATURE[row.features] if row.method == "supervised_ml" else "")


def row_label(row):
    return MODEL[row.model] + (" / " + FEATURE[row.feature_set] if row.feature_set != "structural_rule" else "")


def setup(title, subtitle, size=(10, 5)):
    fig = plt.figure(figsize=size, layout="constrained")
    fig.suptitle(title, fontsize=16, fontweight="bold")
    fig.text(.5, .012, subtitle, ha="center", va="bottom", fontsize=9, color=GRAY)
    fig.get_layout_engine().set(rect=(0.025, .055, .95, .90))
    return fig


def grid(ax, axis="x"):
    ax.grid(axis=axis, color="#DCE3E8", linewidth=.7)
    ax.set_axisbelow(True)


def diagram(title, subtitle, size=(11, 5.5)):
    fig = setup(title, subtitle, size)
    ax = fig.add_subplot()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, body="", color=BLUE, fs=11):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.55,rounding_size=1.6",
                                facecolor=PALE, edgecolor=color, linewidth=1.45))
    if body:
        ax.text(x+w/2, y+h*.75, title, ha="center", va="center", fontsize=fs, fontweight="bold")
        ax.text(x+w/2, y+h*.31, body, ha="center", va="center", fontsize=fs-1, linespacing=1.3)
    else:
        ax.text(x+w/2, y+h/2, title, ha="center", va="center", fontsize=fs)


def arrow(ax, a, b, color=GRAY, text=None, offset=(0, 0), rad=0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, linewidth=1.4,
                                color=color, connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))
    if text:
        ax.text((a[0]+b[0])/2+offset[0], (a[1]+b[1])/2+offset[1], text,
                ha="center", va="center", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.1))


def note(ax, x, y, text, fs=10):
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=GRAY, linespacing=1.35)


def heat(ax, values, names_x, names_y, *, center=False, title="", annotations=None):
    vals = np.asarray(values, dtype=float)
    cmap = plt.get_cmap("RdBu" if center else "Blues").copy()
    cmap.set_bad("#E8E8E8")
    lim = max(.01, np.nanmax(np.abs(vals))) if center else 1
    im = ax.imshow(np.ma.masked_invalid(vals), cmap=cmap, vmin=-lim if center else 0,
                   vmax=lim, aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            val = vals[i,j]
            msg = (annotations[i][j] if annotations is not None else
                   (f"{val:+.3f}" if center else f"{val:.3f}")) if np.isfinite(val) else "н/о"
            color = "white" if np.isfinite(val) and (abs(val)>lim*.68 if center else val>.68) else INK
            ax.text(j,i,msg,ha="center",va="center",fontsize=9,color=color)
    ax.set_xticks(range(len(names_x)), names_x, rotation=25, ha="right", fontsize=9)
    ax.set_yticks(range(len(names_y)), names_y, fontsize=9)
    ax.set_title(title); ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    return im


class Publication:
    def __init__(self, root, out):
        self.root, self.out = Path(root), Path(out)
        self.records = []
        self.inputs = {}

    def track(self, name):
        path = self.root / name
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if name in self.inputs and self.inputs[name] != digest:
            raise ValueError(f"Input changed: {name}")
        self.inputs[name] = digest
        return path

    def read(self, name):
        path = self.track(name)
        return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)

    def table(self, name):
        return self.read("results/comparison/" + name + ".csv")

    def save(self, fig, name, title, sources, explanation, limits):
        for source in sources: self.track(source)
        png = self.out / (name + ".png")
        svg = self.out / (name + ".svg")
        fig.savefig(png, dpi=300)
        fig.savefig(svg, format="svg", metadata={"Date": None})
        plt.close(fig)
        self.records.append(dict(figure=name, title=title, data_source="; ".join(sources),
                                 explanation=explanation, limitations=limits,
                                 png=png.name, svg=svg.name))

    def finish(self, checks):
        catalog = pd.DataFrame(self.records)
        assert catalog.figure.is_unique
        catalog.to_csv(self.out/"figure_catalog.csv", index=False, encoding="utf-8-sig")
        for name, digest in self.inputs.items():
            with (self.root/name).open("rb") as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()==digest
        files = []
        for r in self.records:
            png = self.out/r["png"]; svg = self.out/r["svg"]
            with Image.open(png) as im:
                assert im.format=="PNG" and min(im.size)>1000 and all(abs(x-300)<.1 for x in im.info["dpi"])
                im.verify()
            assert ElementTree.parse(svg).getroot().tag.endswith("svg")
            files.extend([png,svg])
        archive = self.out/"publication_figures.zip"
        with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
            for f in [*files,self.out/"figure_catalog.csv"]: z.write(f,arcname=f.name)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None and len(z.namelist())==2*len(self.records)+1
        (self.out/"validation.json").write_text(json.dumps({
            "figures":len(self.records),"png_dpi":300,"png_svg_pairs":len(self.records),
            "zip_entries":2*len(self.records)+1,"input_sha256":self.inputs,
            "exact_cohort_checks":int(checks.exact_match.sum())},indent=2)+"\n",encoding="utf-8")
        qa = self.out/"visual_check"; qa.mkdir()
        for offset in range(0,len(self.records),4):
            page = Image.new("RGB",(1800,1400),"white")
            draw = ImageDraw.Draw(page)
            for j,r in enumerate(self.records[offset:offset+4]):
                with Image.open(self.out/r["png"]) as im:
                    thumb = ImageOps.contain(im.convert("RGB"),(880,655))
                x=(j%2)*900; y=(j//2)*700
                page.paste(thumb,(x+(900-thumb.width)//2,y+25+(655-thumb.height)//2))
                draw.text((x+10,y+5),r["figure"],fill="black")
            page.save(qa/f"sheet-{offset//4+1}.png")
        print(f"Generated {len(self.records)} PNG/SVG pairs; ZIP contains {2*len(self.records)+1} files")
