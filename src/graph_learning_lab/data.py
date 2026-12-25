"""Small, reproducible datasets. Entry A[i,j] sends information from j to i."""

import csv
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np

TRAIN, VALID, TEST = range(3)


def check_graph(a):
    """Validate an unweighted simple undirected graph, allowing isolated vertices."""
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not len(a):
        raise ValueError("Expected a nonempty square adjacency matrix")
    if not np.array_equal(a, a.T) or np.any(a.diagonal()) or not np.isin(a, [0, 1]).all():
        raise ValueError("Expected symmetric binary adjacency with zero diagonal")
    return a


@dataclass(frozen=True)
class Nodes:
    a: np.ndarray
    x: np.ndarray
    y: np.ndarray
    split: np.ndarray

    def __post_init__(self):
        n = len(check_graph(self.a))
        if self.x.ndim != 2 or self.x.shape[0] != n or not np.isfinite(self.x).all():
            raise ValueError("Need one finite feature vector per node")
        if self.y.shape != (n,) or not np.issubdtype(self.y.dtype, np.integer):
            raise ValueError("Need one integer class per node")
        if self.split.shape != (n,) or set(self.split.tolist()) != {TRAIN, VALID, TEST}:
            raise ValueError("Need three nonempty splits")
        if (
            set(self.y[self.split == TRAIN].tolist()) != set(range(int(self.y.max()) + 1))
            or self.y.min() < 0
        ):
            raise ValueError("Every class from 0 through max(y) must occur in training")


def stratified(y, train, valid, rng):
    """Counts are per class. All remaining examples go into the test split."""
    if min(train, valid) < 1:
        raise ValueError("Each class needs training and validation examples")
    split = np.full(len(y), TEST)
    for label in np.unique(y):
        ids = rng.permutation(np.flatnonzero(y == label))
        if len(ids) <= train + valid:
            raise ValueError("Leave at least one test example per class")
        split[ids[:train]] = TRAIN
        split[ids[train : train + valid]] = VALID
    return split


def club(seed=7):
    """Zachary's karate club from NetworkX. Discard edge weights, keep club labels."""
    graph = nx.karate_club_graph()
    y = np.array([int(graph.nodes[i]["club"] == "Officer") for i in range(len(graph))])
    a = nx.to_numpy_array(graph, nodelist=range(len(graph)), weight=None)
    return Nodes(a, np.eye(len(y)), y, stratified(y, 3, 3, np.random.default_rng(seed)))


def campus(seed=7, within=6, size=24, signal=1.15):
    """Three fictional clubs, each with size members and eight contacts per member.

    Keep attributes, splits, degrees and node order fixed when changing within.
    Each club pair uses distinct cyclic matchings of two random permutations.
    """
    if within not in (0, 2, 4, 6, 8) or size < 12 or not np.isfinite(signal) or signal < 0:
        raise ValueError("Use within in {0,2,4,6,8}, size >= 12, signal >= 0")
    attrs, links = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    y = np.repeat(np.arange(3), size)
    x = attrs.normal(size=(len(y), 6))
    x[np.arange(len(y)), y] += signal
    split = stratified(y, 4, 4, attrs)
    order = attrs.permutation(len(y))
    a = np.zeros((len(y), len(y)))
    blocks = np.arange(len(y)).reshape(3, size)
    for ids in blocks:
        graph = nx.random_regular_graph(within, size, seed=int(links.integers(2**31)))
        a[np.ix_(ids, ids)] = nx.to_numpy_array(graph, nodelist=range(size))
    for left, right in [(0, 1), (0, 2), (1, 2)]:
        u, v = links.permutation(blocks[left]), links.permutation(blocks[right])
        for shift in range((8 - within) // 2):
            j = np.roll(v, shift)
            a[u, j] = a[j, u] = 1
    return Nodes(a[np.ix_(order, order)], x[order], y[order], split[order])


def edge_csv(path: str | Path, limit=1500):
    """Read source,target rows. Collapse duplicate edges and retain original IDs."""
    edges, nodes = set(), set()
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        if next(reader, None) != ["source", "target"]:
            raise ValueError("Expected CSV header source,target")
        for row in reader:
            if len(row) != 2 or not all(item.strip() for item in row):
                raise ValueError(f"Two nonempty IDs required at line {reader.line_num}")
            u, v = (item.strip() for item in row)
            if u == v:
                raise ValueError(f"Self loop at line {reader.line_num}")
            nodes.update((u, v))
            if len(nodes) > limit:
                raise ValueError(f"This dense lab accepts at most {limit} nodes")
            edges.add(tuple(sorted((u, v))))
    if not edges:
        raise ValueError("Empty edge list")
    labels = sorted(nodes)
    graph = nx.Graph()
    graph.add_edges_from(sorted(edges))
    return labels, nx.to_numpy_array(graph, nodelist=labels)
