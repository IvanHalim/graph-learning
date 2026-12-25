"""Leakage-aware link prediction with a connectivity-preserving holdout."""

from dataclasses import dataclass

import networkx as nx
import numpy as np
import torch
from torch.nn import functional as F

from .data import TRAIN, VALID, check_graph
from .models import GCN, tensor


@dataclass(frozen=True)
class Pairs:
    ids: np.ndarray
    labels: np.ndarray

    def select(self, matrix):
        u, v = self.ids.T
        return matrix[u, v]


@dataclass(frozen=True)
class LinkSplit:
    observed: np.ndarray
    parts: tuple[Pairs, Pairs, Pairs]


def split_links(a, seed=7, *, fraction=0.15):
    """Keep a randomized spanning forest in training. Sample unique true nonedges."""
    a = check_graph(a)
    if not 0 < fraction < 0.5:
        raise ValueError("Use a positive holdout fraction smaller than .5")
    rng = np.random.default_rng(seed)
    pos = rng.permutation(np.argwhere(np.triu(a, 1)))
    neg = np.argwhere(np.triu(1 - a, 1))
    count = max(1, int(fraction * len(pos)))
    if len(neg) < len(pos):
        raise ValueError("Need at least as many true nonedges as edges")
    forest = nx.utils.UnionFind(range(len(a)))
    fixed, free = [], []
    for u, v in pos:
        if forest[u] != forest[v]:
            forest.union(u, v)
            fixed.append((u, v))
        else:
            free.append((u, v))
    if len(free) < 2 * count:
        raise ValueError("Too few non-forest edges. Try a denser graph or smaller fraction")
    positives = np.array(fixed + free)
    negatives = rng.permutation(neg)[: len(pos)]
    cuts = [len(pos) - 2 * count, len(pos) - count]
    parts = []
    for yes, no in zip(np.split(positives, cuts), np.split(negatives, cuts), strict=True):
        ids = np.vstack([yes, no])
        labels = np.repeat([1, 0], len(yes))
        order = rng.permutation(len(ids))
        parts.append(Pairs(ids[order], labels[order]))
    observed = np.zeros_like(a)
    u, v = positives[: cuts[0]].T
    observed[u, v] = observed[v, u] = 1
    return LinkSplit(observed, tuple(parts))


def local_scores(a):
    """Compare shared counts, overlap ratios and degree-discounted witnesses."""
    a = check_graph(a)
    degree = a.sum(0)
    shared = a @ a
    union = degree[:, None] + degree[None, :] - shared
    discount = np.zeros(len(a))
    keep = degree > 1
    discount[keep] = 1.0 / np.log(degree[keep])
    return {
        "common": shared,
        "jaccard": np.divide(shared, union, out=np.zeros_like(a), where=union > 0),
        "adamic_adar": (a * discount) @ a,
    }


def ranking(labels, scores):
    """ROC area by tied ranks and average precision by distinct score thresholds."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    if (
        labels.ndim != 1
        or scores.shape != labels.shape
        or set(labels) != {0, 1}
        or not np.isfinite(scores).all()
    ):
        raise ValueError(
            "Supply aligned finite scores and binary labels containing both classes"
        )
    order = np.argsort(scores)[::-1]
    last = np.r_[np.flatnonzero(np.diff(scores[order]) != 0), len(scores) - 1]
    tp = np.cumsum(labels[order], dtype=float)[last]
    fp = last + 1 - tp
    dt, df = np.diff(np.r_[0, tp]), np.diff(np.r_[0, fp])
    area = ((tp - 0.5 * dt) * df).sum() / (tp[-1] * fp[-1])
    ap = (dt * tp / (tp + fp)).sum() / tp[-1]
    return {"auc": float(area), "ap": float(ap)}


def autoencode(split: LinkSplit, *, seed=7, epochs=100, width=12):
    """GCN encoder with identity features and an inner-product decoder.

    Only the observed adjacency enters the encoder. Validation loss selects an epoch.
    """
    if epochs < 1 or width < 1:
        raise ValueError("Use positive width and epoch count")
    a = tensor(split.observed)
    x = torch.eye(len(a))
    train, valid = split.parts[TRAIN], split.parts[VALID]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        encoder = GCN(len(a), 32, width)
    opt = torch.optim.Adam(encoder.parameters(), lr=0.015)
    best = np.inf
    history = []

    def loss(pairs, logits):
        return F.binary_cross_entropy_with_logits(pairs.select(logits), tensor(pairs.labels))

    for _ in range(epochs):
        opt.zero_grad()
        z = encoder(x, a)
        value = loss(train, z @ z.T)
        value.backward()
        opt.step()
        with torch.no_grad():
            z = encoder(x, a)
            scores = z @ z.T
            val = loss(valid, scores).item()
            history.append([loss(train, scores).item(), val])
            if val < best:
                best, chosen = val, scores.numpy().copy()
    return chosen, np.array(history)
