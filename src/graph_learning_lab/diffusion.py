"""Classical graph operators, implemented explicitly on dense arrays."""

import numpy as np

from .data import check_graph


def normalize(a, *, loops=True, symmetric=True):
    """Return D^(-1/2) A D^(-1/2) or D^(-1) A after optionally adding I."""
    b = check_graph(a)
    if loops:
        b = b + np.eye(len(b))
    degree = b.sum(axis=1)
    inv = np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)
    if symmetric:
        root = np.sqrt(inv)
        return root[:, None] * b * root[None, :]
    return inv[:, None] * b


def pagerank(a, damping=0.85, preference=None, tol=1e-12, steps=1000):
    """Power iteration. A dangling node redistributes its mass by preference."""
    p = normalize(a, loops=False, symmetric=False)
    n = len(p)
    v = np.ones(n) if preference is None else np.asarray(preference, dtype=float)
    if v.shape != (n,) or np.any(v < 0) or not np.isfinite(v).all() or v.sum() <= 0:
        raise ValueError("Expected a nonnegative preference vector with positive mass")
    if not 0 <= damping < 1 or tol <= 0:
        raise ValueError("Use 0 <= damping < 1 and positive tolerance")
    v = v / v.sum()
    p[p.sum(1) == 0] = v
    rank = v
    for _ in range(steps):
        new = damping * (p.T @ rank) + (1 - damping) * v
        if np.abs(new - rank).sum() < tol:
            return new
        rank = new
    raise RuntimeError("PageRank failed to converge within the step budget")


def conductance(a, group):
    a = check_graph(a)
    group = np.asarray(group, dtype=bool)
    if group.shape != (len(a),):
        raise ValueError("Supply a Boolean node mask")
    small = min(a[group].sum(), a[~group].sum())
    if small == 0:
        raise ValueError("Both sides of the cut need positive volume")
    return float(a[group][:, ~group].sum() / small)


def spectral_cut(a):
    """Sweep a normalized Laplacian eigenvector and minimize conductance."""
    s = normalize(a, loops=False)
    values, vectors = np.linalg.eigh(np.eye(len(a)) - s)
    if len(a) < 2 or values[1] < 1e-10 or np.any(s.sum(1) == 0):
        raise ValueError("Use a connected graph with at least two nodes")
    coord = vectors[:, 1] / np.sqrt(np.sum(a, axis=1))
    order = coord.argsort()
    b = np.asarray(a)[np.ix_(order, order)]
    vol = b.sum(1).cumsum()[:-1]
    internal = np.tril(b).sum(1).cumsum()[:-1] * 2
    costs = (vol - internal) / np.minimum(vol, b.sum() - vol)
    chosen = np.zeros(len(a), dtype=bool)
    chosen[order[: costs.argmin() + 1]] = True
    return chosen, coord, values


def propagate(a, labels, *, steps=50):
    """Clamped label propagation. Use -1 for unknown labels.

    Unknown components with zero evidence stay at the uniform distribution.
    """
    p = normalize(a, symmetric=False)
    labels = np.asarray(labels)
    if (
        labels.shape != (len(a),)
        or labels.min() < -1
        or labels.max() < 0
        or not np.issubdtype(labels.dtype, np.integer)
        or steps < 0
    ):
        raise ValueError("Supply integer labels, -1 for unknown and at least one seed")
    known = labels >= 0
    k = int(labels.max() + 1)
    seed = np.eye(k)[labels[known]]
    scores = np.full((len(a), k), 1 / k)
    scores[known] = seed
    for _ in range(steps):
        scores = p @ scores
        scores[known] = seed
    return scores


def energy(a, features):
    """Mean squared feature gap over unordered edges."""
    i, j = np.nonzero(np.triu(check_graph(a), 1))
    if not len(i):
        raise ValueError("Energy needs at least one edge")
    return float(np.mean(np.sum((features[i] - features[j]) ** 2, axis=1)))
