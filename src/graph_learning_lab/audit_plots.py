"""Paired comparisons and a geometric explanation of the link prediction control."""

from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from .matching import ring_positions
from .plots import BLUE, GOLD, INK, TEAL


def paired_auc(ax, seeds, degree, strict):
    """Join the two repeat-averaged Campus-8 GAE results for each seed."""
    ax.set_title("Campus-8  /  Graph autoencoder")
    if not len(seeds):
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No matched comparisons", ha="center")
        return
    x = np.arange(len(seeds))
    ax.grid(axis="x", visible=False)
    ax.axhline(0.5, color=INK, linewidth=1, linestyle="--", label="Chance (0.5)")
    ax.vlines(x, degree, strict, color="#a9bac4", linewidth=2.5)
    ax.scatter(x, degree, color=BLUE, label="Degree", s=42, zorder=3)
    ax.scatter(x, strict, color=TEAL, label="Degree + component", s=36, marker="D", zorder=3)
    ticks = x[:: max(1, int(np.ceil(len(x) / 20)))]
    ax.set_xticks(ticks, np.asarray(seeds)[ticks])
    ax.set(xlabel="Seed", ylabel="Mean ROC AUC", ylim=(0, 1.02))
    ax.legend(loc="lower center", ncols=3)


def _examples(observed, pairs, position):
    degree = observed.sum(axis=1).astype(int)
    groups = defaultdict(lambda: ([], []))
    for (u, v), label in zip(pairs.ids, pairs.labels, strict=True):
        gap = abs(position[u] - position[v])
        key = tuple(sorted((degree[u], degree[v])))
        groups[key][int(label)].append((min(gap, len(position) - gap), u, v))

    def priority(group):
        negatives, _ = groups[group]
        return len(negatives) < 2, min(negatives)[0], -max(negatives)[0]

    matched = [key for key, (no, yes) in groups.items() if no and yes]
    if not matched:
        return None, []
    key = min(matched, key=priority)
    negatives, positives = groups[key]
    examples = [min(positives), min(negatives)]
    if len(negatives) > 1:
        examples.append(max(negatives))
    return key, examples


def lattice_example(observed, strict, seed):
    """Explain one strict draw using the ring order only after evaluation.

    Prefer a degree pair with at least two negatives, then the nearest nonedge,
    breaking ties by the farthest. Show the closest held-out edge in that group
    and the two extremes among its sampled nonedges. No model scores enter selection.
    """
    n = len(observed)
    position = ring_positions(seed)
    key, examples = _examples(observed, strict, position)
    if not examples:
        fig, ax = plt.subplots(figsize=(8, 1.5))
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No matched pairs in this draw", ha="center")
        return fig

    fig, axes = plt.subplots(
        1, len(examples), figsize=(3.1 * len(examples), 4.3), layout="constrained"
    )
    fig.suptitle(
        f"Ring lattice  /  Observed degrees {key[0]} and {key[1]}", fontsize=13, weight="bold"
    )
    for i, (ax, (steps, u, v)) in enumerate(zip(axes, examples, strict=True)):
        # Rotate the drawing so the first endpoint is always at twelve o'clock.
        angle = 2 * np.pi * (position - position[u]) / n
        x, y = np.sin(angle), np.cos(angle)
        contacts = observed[[u, v]].sum(axis=0)
        shared = int((contacts == 2).sum())
        ax.scatter(x, y, c="#dce5eb", s=14)
        for idx, color, label, marker in [
            ([u, v], INK, "Pair under test", "s"),
            (contacts == 1, GOLD, "Neighbor of one", "o"),
            (contacts == 2, TEAL, "Neighbor of both", "o"),
        ]:
            ax.scatter(x[idx], y[idx], c=color, s=36, marker=marker, label=label)

        kind = "Hidden edge" if i == 0 else "Nonedge"
        ax.set_title(f"{kind}  ·  {u}–{v}", loc="center", fontsize=11)
        ax.text(0, 0.18, str(shared), color=TEAL, fontsize=24, weight="bold", ha="center")
        ax.text(0, -0.05, "shared contact" if shared == 1 else "shared contacts", ha="center")
        ax.text(0, -0.38, f"Ring distance {steps}", ha="center", fontsize=9)
        ax.set_aspect("equal")
        ax.set_axis_off()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return fig
