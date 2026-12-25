"""Embed weights, graphs and a sensitivity example in one offline HTML file."""

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import torch

from graph_learning_lab.data import TEST
from graph_learning_lab.models import load_gcn, tensor
from graph_learning_lab.study import node_cases

ROOT = Path(__file__).resolve().parents[1]


def layout(a):
    """Force layout using only edges. Separate overlapping node labels."""
    raw = nx.spring_layout(nx.from_numpy_array(a), seed=73, iterations=180)
    xy = np.array([raw[i] for i in range(len(a))])
    if np.ptp(xy[:, 1]) > np.ptp(xy[:, 0]):
        xy = xy[:, ::-1]
    xy = 35 + (xy - xy.min(0)) / np.ptp(xy, axis=0) * [610, 360]
    for _ in range(120):
        gap = xy[:, None] - xy[None, :]
        d = np.linalg.norm(gap, axis=2).clip(min=0.1)
        push = ((46 if len(a) < 40 else 35) - d).clip(min=0)
        xy += 0.42 * (gap * (push / d)[:, :, None]).sum(1)
        xy = np.clip(xy, [30, 30], [650, 400])
    return np.round(xy, 2).tolist()


@torch.no_grad()
def example(model, g):
    """Pick a test node and edge with a large probability change, ignoring label values."""
    x = tensor(g.x)
    base = model(x, tensor(g.a)).softmax(-1)
    best = (-1.0, 0, 1)
    for u in np.flatnonzero(g.split == TEST):
        v = np.delete(np.arange(len(g.a)), u)
        b = tensor(np.repeat(g.a[None], len(v), axis=0))
        i = np.arange(len(v))
        b[i, u, v] = b[i, v, u] = 1 - b[i, u, v]
        changed = model(x, b)[:, u].softmax(-1)
        diff = (changed - base[u]).abs().sum(1)
        k = int(diff.argmax())
        best = max(best, (float(diff[k]), int(u), int(v[k])))
    return best[1:]


def build(folder, output):
    torch.set_num_threads(1)
    cases = {}
    for seed in (7, 19, 41):
        for name, g in node_cases(seed):
            model = load_gcn(folder / "weights" / f"{name}-{seed}.npz")
            cases[f"{name}_{seed}"] = dict(
                xy=layout(g.a),
                x=g.x.tolist(),
                edges=np.argwhere(np.triu(g.a, 1)).tolist(),
                y=g.y.tolist(),
                split=g.split.tolist(),
                example=example(model, g),
                weights={k: v.tolist() for k, v in model.state_dict().items()},
            )
    template = Path(__file__).with_name("explorer.template.html").read_text(encoding="utf-8")
    assert template.count("__GRAPH_DATA__") == 1
    payload = json.dumps(cases, allow_nan=False, separators=(",", ":"))
    output.write_text(template.replace("__GRAPH_DATA__", payload), encoding="utf-8")
    print(f"Wrote {len(cases)} graphs to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=ROOT / "docs/reference")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/explorer.html")
    args = parser.parse_args()
    build(args.reference, args.out)
