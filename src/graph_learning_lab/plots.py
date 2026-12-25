"""A small, consistent plot vocabulary for the notebooks and benchmark report."""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.colors import ListedColormap

INK = "#182f40"
TEAL = "#007d74"
GOLD = "#c8751a"
BLUE = "#4b64cc"
RED = "#bf4760"
COLORS = [TEAL, GOLD, BLUE]
CMAP = ListedColormap(COLORS)


def style():
    plt.rcParams.update(
        {
            "figure.figsize": (8.8, 3.55),
            "figure.dpi": 120,
            "figure.facecolor": "white",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#e3e9ed",
            "axes.prop_cycle": plt.cycler(color=[TEAL, GOLD, BLUE, RED, "#73538f"]),
            "xtick.color": "#41596b",
            "ytick.color": "#41596b",
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "figure.constrained_layout.use": True,
            "image.cmap": "viridis",
        }
    )


def draw(ax, a, labels, title="", *, pos=None, seed=13, highlight=(), numbers=False):
    graph = nx.from_numpy_array(a)
    if pos is None:
        pos = nx.spring_layout(graph, seed=seed, iterations=130)
        if numbers:
            # Leave enough room for two-digit node labels on small notebook panels.
            xy = np.array([pos[i] for i in graph])
            xy = (xy - xy.min(0)) / np.maximum(np.ptp(xy, axis=0), 1e-8)
            for _ in range(80):
                gap = xy[:, None, :] - xy[None, :, :]
                distance = np.maximum(np.linalg.norm(gap, axis=2), 1e-8)
                push = np.maximum(0.115 - distance, 0)
                xy += 0.43 * ((push / distance)[:, :, None] * gap).sum(1)
                xy = xy.clip(0, 1)
            pos = dict(enumerate(xy))
    ax.set_title(title)
    nx.draw_networkx_edges(graph, pos, ax=ax, edge_color="#a3b4bf", alpha=0.52, width=0.8)
    colors = [COLORS[int(i) % 3] if i >= 0 else "#8799a9" for i in labels]
    nx.draw_networkx_nodes(
        graph,
        pos,
        node_color=colors,
        ax=ax,
        edgecolors=["#142637" if i in highlight else "white" for i in graph],
        linewidths=[2.1 if i in highlight else 0.75 for i in graph],
        node_size=177 if numbers else 51,
    )
    if numbers:
        nx.draw_networkx_labels(graph, pos, font_size=6.3, font_color="white", ax=ax)
    ax.margins(0.09)
    ax.set_axis_off()
    return pos


def losses(ax, history, title):
    x = np.arange(1, len(history) + 1)
    ax.plot(x, history[:, 0], label="Train")
    ax.plot(x, history[:, 1], label="Validation")
    j = int(history[:, 1].argmin())
    ax.scatter(j + 1, history[j, 1], color=GOLD, s=52, zorder=4, edgecolor="white")
    ax.set(xlabel="Epoch", ylabel="Loss")
    ax.set_title(title)
    ax.legend()
