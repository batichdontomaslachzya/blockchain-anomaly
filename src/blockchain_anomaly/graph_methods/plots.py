"""Publication-ready diagrams of synthetic graph structures."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from .examples import heterogeneous_graph, temporal_events, transfer_graph, window_events

ACCOUNT = "#DCECF8"
TRANSACTION = "#F5DFA6"
INSTRUCTION = "#E8DFF5"
PROGRAM = "#CDE9DC"
NEUTRAL = "#ECEEF0"
INK = "#26354A"
BLUE = "#2473A6"
GREEN = "#227B63"
PURPLE = "#8056A3"
GRAY = "#727D89"


def canvas(title, caption, size=(7.4, 4.5)):
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=0.07, right=0.93, top=0.82, bottom=0.20)
    fig.suptitle(title, fontsize=15, fontweight="semibold", y=0.96, color=INK)
    fig.text(0.5, 0.055, caption, ha="center", va="center", fontsize=9, color=INK)
    ax.set_axis_off()
    return fig, ax


def nodes(ax, graph, pos, colors=None, size=1100):
    nx.draw_networkx_nodes(
        graph, pos, ax=ax, node_size=size, node_color=colors or ACCOUNT,
        edgecolors=INK, linewidths=1.2,
    )
    nx.draw_networkx_labels(graph, pos, ax=ax, font_size=11, font_color=INK)


def edges(ax, graph, pos, edgelist=None, color=BLUE, rad=0, size=1100):
    options = dict(arrowstyle="-|>", arrowsize=17, connectionstyle=f"arc3,rad={rad}")
    nx.draw_networkx_edges(
        graph, pos, ax=ax, edgelist=edgelist, edge_color=color, width=1.7,
        arrows=graph.is_directed(), node_size=size,
        **(options if graph.is_directed() else {}),
    )


def label(ax, x, y, value, color=INK):
    ax.text(x, y, value, ha="center", va="center", fontsize=9, color=color,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none"))


def legend(ax, entries):
    handles = [
        Line2D([], [], marker="o", linestyle="none", markerfacecolor=c,
               markeredgecolor=INK, markersize=8, label=name)
        for name, c in entries
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02),
              frameon=False, ncol=len(entries), fontsize=8)


def limits(ax, x=(-0.5, 4.5), y=(-0.6, 2.5)):
    ax.set_xlim(*x)
    ax.set_ylim(*y)
    ax.set_axis_off()


def heterogeneous():
    fig, ax = canvas(
        "Typed heterogeneous graph",
        "Node types and observed relations; no publisher labels or attack roles.",
    )
    graph = heterogeneous_graph()
    pos = {"A": (0, 1.8), "B": (0, 0), "T": (1.7, 0.9),
           "I": (3.3, 0.9), "P": (4.8, 0.9)}
    palette = {"account": ACCOUNT, "transaction": TRANSACTION,
               "instruction": INSTRUCTION, "program": PROGRAM}
    nodes(ax, graph, pos, [palette[graph.nodes[v]["kind"]] for v in graph])
    for u, v, data in graph.edges(data=True):
        color = GREEN if data["relation"] == "transfer" else BLUE
        edges(ax, graph, pos, [(u, v)], color=color)
    label(ax, 0.83, 1.48, "participates")
    label(ax, 0.83, 0.33, "participates")
    label(ax, 2.5, 1.18, "contains")
    label(ax, 4.05, 1.18, "invokes")
    label(ax, -0.24, 0.9, "transfer: 2", GREEN)
    legend(ax, list(palette.items()))
    limits(ax, (-0.65, 5.4), (-0.5, 2.3))
    return fig


def transfers():
    fig, ax = canvas(
        "Directed weighted multigraph",
        "Single mint; amounts in atoms. Parallel events and zero weights are retained.",
    )
    graph = transfer_graph()
    pos = {"A": (0, 1.1), "B": (1.7, 1.1), "C": (3.3, 1.1),
           "D": (4.8, 1.1), "E": (3.3, -0.2)}
    nodes(ax, graph, pos, [NEUTRAL if v == "E" else ACCOUNT for v in graph])
    for u, v, key, rad in (
        ("A", "B", "e1", 0.38), ("A", "B", "e2", -0.25), ("B", "A", "e3", 0),
        ("B", "C", "e4", 0), ("C", "D", "e5", 0),
    ):
        edges(ax, graph, pos, [(u, v, key)], color=GRAY if key == "e4" else BLUE,
              rad=rad)
    label(ax, 0.85, 0.72, "e1: 2")
    label(ax, 0.85, 1.48, "e2: 3")
    label(ax, 0.85, 1.1, "e3: 1")
    label(ax, 2.5, 1.35, "e4: 0", GRAY)
    label(ax, 4.05, 1.35, "e5: 4")
    label(ax, 3.3, -0.65, "observed isolate")
    limits(ax, (-0.6, 5.4), (-0.95, 2.0))
    return fig


def bipartite():
    fig, ax = canvas(
        "Account–transaction bipartite graph",
        "Edges indicate observed participation, not financial transfers or shared ownership.",
    )
    graph = nx.Graph([("A", "T1"), ("B", "T1"), ("B", "T2"), ("C", "T2")])
    pos = {"A": (0, 2), "B": (0, 1), "C": (0, 0), "T1": (3, 1.7), "T2": (3, 0.3)}
    nodes(ax, graph, pos, [ACCOUNT if v in "ABC" else TRANSACTION for v in graph])
    edges(ax, graph, pos)
    label(ax, 0, 2.47, "U: accounts")
    label(ax, 3, 2.47, "W: transactions")
    label(ax, 1.5, 2.05, "participates")
    label(ax, 1.5, 0.0, "participates")
    legend(ax, [("account", ACCOUNT), ("transaction", TRANSACTION)])
    limits(ax, (-0.65, 3.65), (-0.45, 2.7))
    return fig


def local():
    fig, ax = canvas(
        "Local induced subgraph",
        "Radius 1 in an undirected neighborhood; retain original arc direction inside.",
    )
    graph = nx.DiGraph([("A", "B"), ("B", "C"), ("C", "A"), ("C", "D"),
                        ("E", "D")])
    # Select neighborhood in the undirected projection, then induce the directed graph.
    neighborhood = nx.ego_graph(graph.to_undirected(), "B", radius=1)
    sub = graph.subgraph(neighborhood.nodes)
    pos = {"A": (0, 1.8), "B": (1.2, 0.7), "C": (2.4, 1.8),
           "D": (3.8, 1.0), "E": (3.8, -0.1)}
    nodes(ax, graph, pos, [TRANSACTION if v == "B" else
                           ACCOUNT if v in sub else NEUTRAL for v in graph])
    edges(ax, graph, pos, [e for e in graph.edges if e not in sub.edges], color=GRAY)
    edges(ax, graph, pos, list(sub.edges), color=BLUE)
    label(ax, 1.2, 2.2, "induced: A, B, C")
    label(ax, 3.8, 1.65, "outside radius")
    legend(ax, [("center v", TRANSACTION), ("neighbor", ACCOUNT), ("outside", NEUTRAL)])
    limits(ax, (-0.6, 4.5), (-0.65, 2.55))
    return fig


def motifs():
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.6))
    fig.subplots_adjust(left=0.035, right=0.965, top=0.72, bottom=0.23, wspace=0.28)
    fig.suptitle("Induced directed triad classes", fontsize=15, fontweight="semibold",
                 y=0.94, color=INK)
    fig.text(0.5, 0.07, "Each panel: one induced triple; motif significance needs a null model.",
             ha="center", fontsize=9, color=INK)
    pos = {"A": (0, 1.2), "B": (-0.8, 0), "C": (0.8, 0)}
    for ax, title, arc_list in zip(
        axes, ("021D: fan-out", "021C: chain", "030C: cycle"),
        ([("A", "B"), ("A", "C")], [("A", "B"), ("B", "C")],
         [("A", "B"), ("B", "C"), ("C", "A")]), strict=True,
    ):
        graph = nx.DiGraph(arc_list)
        nodes(ax, graph, pos, size=750)
        edges(ax, graph, pos, size=750)
        ax.set_title(title, fontsize=11, color=INK)
        limits(ax, (-1.25, 1.25), (-0.42, 1.65))
    return fig


def temporal():
    fig, ax = canvas(
        "Causal trailing window",
        "Open left boundary, closed ledger cutoff; later positions at equal time are excluded.",
        size=(8.2, 4.3),
    )
    events = temporal_events()
    chosen = window_events(events, (3, 1), 2)
    ax.axvspan(1, 3, color=ACCOUNT, alpha=0.8)
    ax.axvline(1, linestyle="--", color=GRAY, linewidth=1)
    ax.axvline(3, color=INK, linewidth=1.2)
    ax.hlines(0, 0.45, 5.55, color=INK, linewidth=1)
    for event in events:
        time, index, u, v = event
        y = 0.5 + (index * 0.62 if time == 3 else 0)
        color = BLUE if event in chosen else GRAY
        ax.plot([time, time], [0, y], color=color, linewidth=1)
        ax.scatter(time, y, s=90, color=color, edgecolor=INK, zorder=3)
        ax.text(time + 0.12, y, f"{u}→{v}  ({time},{index})", fontsize=9,
                va="center", color=color)
    for t in (1, 3, 5):
        ax.text(t, -0.15, f"t={t}", ha="center", color=INK, fontsize=9)
    ax.text(1.05, 2.05, "window (1,3]", color=BLUE, fontsize=10)
    ax.text(3.08, 2.05, "cutoff (3,1)", color=INK, fontsize=10)
    ax.text(4.0, 1.6, "future", color=GRAY, fontsize=10)
    limits(ax, (0.35, 5.8), (-0.35, 2.35))
    return fig


def write_diagrams(output):
    """Fixed layouts and metadata make PNG/SVG output deterministic."""
    with plt.rc_context({"svg.hashsalt": "blockchain-anomaly-graph-methods",
                         "font.family": "DejaVu Sans", "svg.fonttype": "path"}):
        for name, builder in (
            ("heterogeneous_graph", heterogeneous), ("directed_transfers", transfers),
            ("bipartite_graph", bipartite), ("local_subgraph", local),
            ("directed_triads", motifs), ("temporal_window", temporal),
        ):
            fig = builder()
            try:
                fig.savefig(output / f"{name}.png", dpi=300, facecolor="white")
                fig.savefig(output / f"{name}.svg", facecolor="white",
                            metadata={"Date": None})
            finally:
                plt.close(fig)
