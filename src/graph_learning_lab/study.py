"""Reproduce the four benchmarks. Write tidy results and reloadable GCN weights."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import graphs, links, recommend, walks
from .data import TEST, TRAIN, campus, club
from .diffusion import propagate
from .models import ARCHITECTURES, accuracy, fit_node, save_gcn, tensor


def node_cases(seed):
    yield "club", club(seed)
    for k in (0, 2, 4, 6, 8):
        yield f"campus-{k}", campus(seed, k)


def node_scores(seed, quick, folder, writer):
    for name, g in node_cases(seed):
        if quick and name not in ("club", "campus-6"):
            continue
        known = np.where(g.split == TRAIN, g.y, -1)
        for method in ("diffusion", *ARCHITECTURES):
            if method == "diffusion":
                p = propagate(g.a, known)
                epoch = ""
            else:
                fit = fit_node(g, method, seed=seed, epochs=10 if quick else 140)
                p, epoch = fit.predict(g), fit.epoch
                if method == "gcn":
                    save_gcn(folder / f"{name}-{seed}.npz", fit.model)
            for i in np.flatnonzero(g.split == TEST):
                guess = int(p[i].argmax())
                writer.writerow(
                    [name, seed, method, i, g.y[i], guess, float(p[i, guess]), epoch]
                )
            yield "nodes", name, method, {"accuracy": accuracy(p, g)}


def link_settings(quick):
    """Shared overrides to the walk, skip-gram and autoencoder defaults."""
    return dict(walk_q=2, node2vec_epochs=2 if quick else 8, gae_epochs=10 if quick else 100)


def link_matrices(split, seed, quick=False):
    """Fit the benchmark scorers once, before selecting any test candidates."""
    settings = link_settings(quick)
    a = split.observed
    paths = walks.walks(a, seed=seed, q=settings["walk_q"])
    z, _ = walks.skipgram(paths, len(a), seed=seed, epochs=settings["node2vec_epochs"])
    scores, _ = links.autoencode(split, seed=seed, epochs=settings["gae_epochs"])
    return {
        **links.local_scores(a),
        "node2vec": walks.cosine(z),
        "gae": scores,
    }


def link_scores(seed, quick):
    split = links.split_links(campus(seed, 6).a, seed)
    test = split.parts[TEST]
    for name, matrix in link_matrices(split, seed, quick).items():
        yield "links", "campus-6", name, links.ranking(test.labels, test.select(matrix))


def graph_scores(seed, quick):
    data = graphs.rings(seed, repetitions=2 if quick else 10)
    model, _ = graphs.fit_gin(data, seed, epochs=10 if quick else 100)
    idx = data.split == TEST
    a, y = data.a[idx], data.y[idx]
    with torch.no_grad():
        pred = model(tensor(a)).argmax(1).numpy()
    triangles = np.trace(a @ a @ a, axis1=1, axis2=2) / 6
    for name, guess in (
        ("constant", np.zeros_like(y)),
        ("gin", pred),
        ("triangle_rule", triangles > 0),
    ):
        yield "graphs", "rings", name, {"accuracy": float((guess == y).mean())}


def recommend_scores(seed, quick):
    data = recommend.reading_club(seed)
    pop = np.broadcast_to(data.train.sum(0), data.train.shape)
    yield "ranking", "articles", "popularity", recommend.evaluate(data, pop)
    for depth, method in [(0, "factorization"), (2, "lightgcn")]:
        scores, _ = recommend.lightgcn(
            data.train, layers=depth, seed=seed, epochs=10 if quick else 90
        )
        yield "ranking", "articles", method, recommend.evaluate(data, scores)


def summarize(rows):
    grouped = defaultdict(list)
    for task, data, method, metric, _seed, value in rows:
        grouped[(task, data, method, metric)].append(value)
    return [
        (
            *key,
            len(values),
            float(np.mean(values)),
            float(np.std(values, ddof=1)) if len(values) > 1 else "",
        )
        for key, values in grouped.items()
    ]


def overview(rows, path):
    from matplotlib.figure import Figure

    from .plots import BLUE, GOLD, INK, RED, TEAL, style

    style()
    fig = Figure(figsize=(10, 4.5), dpi=155, layout="constrained")
    left, right = fig.subplots(1, 2, width_ratios=(1.15, 1))
    fig.suptitle(
        "When does graph structure help?", x=0.015, ha="left", fontsize=17, weight="bold"
    )
    data = defaultdict(list)
    for task, case, method, key, _, value in rows:
        data[(task, case, method, key)].append(value)
    xs = sorted(
        int(case.split("-")[1])
        for task, case, _, _ in data
        if task == "nodes" and case.startswith("campus")
    )
    for method, label, marker, color in [
        ("diffusion", "Diffusion", "D", "#8a658c"),
        ("mlp", "Features only", "s", GOLD),
        ("gcn", "GCN", "o", TEAL),
        ("sage", "GraphSAGE", "^", BLUE),
        ("gat", "GAT", "x", RED),
    ]:
        ys = [np.mean(data["nodes", f"campus-{x}", method, "accuracy"]) for x in xs]
        left.plot(xs, ys, label=label, marker=marker, linewidth=2, color=color)
    left.set(
        ylim=(0, 1.05),
        xticks=xs,
        xlabel="Same-group contacts out of eight",
        ylabel="Mean test accuracy",
    )
    left.set_title("Node classification  /  Campus")
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8.5)
    names = ["Popularity", "Factorization", "LightGCN"]
    for j, method in enumerate(["popularity", "factorization", "lightgcn"]):
        vals = data["ranking", "articles", method, "recall@5"]
        avg = np.mean(vals)
        right.bar(j, avg, color=[GOLD, BLUE, TEAL][j], width=0.62, alpha=0.87)
        right.scatter(
            np.linspace(j - 0.09, j + 0.09, len(vals)) if len(vals) > 1 else [j],
            vals,
            color=INK,
            s=33,
            edgecolor="white",
            linewidth=0.9,
            zorder=3,
        )
        right.text(j, max(vals) + 0.025, f"{avg:.1%}", ha="center", weight="bold")
    right.set(
        ylim=(
            0,
            min(1.16, max(0.6, max(v for t, d, m, k, s, v in rows if k == "recall@5") + 0.12)),
        ),
        xticks=range(3),
        xticklabels=names,
        ylabel="Recall at five",
        xlabel="Dots show individual runs",
    )
    right.set_title("Held-out article  /  Reading club")
    fig.savefig(path, bbox_inches="tight")


def run(folder, seeds=(7, 19, 41), quick=False):
    """Require a fresh destination so previous reference outputs stay intact."""
    folder = Path(folder)
    seeds = tuple(seeds)
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct nonnegative seeds")
    folder.mkdir(parents=True, exist_ok=False)
    weights = folder / "weights"
    weights.mkdir()
    rows = []
    with (folder / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["dataset", "seed", "model", "node", "actual", "predicted", "confidence", "epoch"]
        )
        for seed in seeds:
            print(f"Seed {seed}  |  nodes, links, graphs, ranking", flush=True)
            for stream in (
                node_scores(seed, quick, weights, writer),
                link_scores(seed, quick),
                graph_scores(seed, quick),
                recommend_scores(seed, quick),
            ):
                for task, dataset, method, metrics in stream:
                    rows.extend(
                        (task, dataset, method, key, seed, val) for key, val in metrics.items()
                    )
    for name, extra, contents in [
        ("metrics", ["seed", "value"], rows),
        ("summary", ["runs", "mean", "sample_sd"], summarize(rows)),
    ]:
        with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["task", "dataset", "model", "metric", *extra])
            writer.writerows(contents)
    overview(rows, folder / "comparison.png")
    (folder / "settings.txt").write_text(
        f"seeds = {list(seeds)}\nquick = {quick}\n", encoding="utf-8"
    )
    return rows
