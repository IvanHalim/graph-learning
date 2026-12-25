"""Second-order walks and explicit skip-gram learning with negative sampling."""

import numpy as np
import torch
from torch.nn import functional as F

from .data import check_graph


def transition(a, previous, current, p=1.0, q=1.0):
    """Nonzero next nodes and probabilities, given the last directed step."""
    if not (np.isfinite(p) and p > 0 and np.isfinite(q) and q > 0):
        raise ValueError("p and q must be positive and finite")
    candidates = np.flatnonzero(a[current])
    if not len(candidates):
        return candidates, np.array([])
    if previous is None:
        weight = np.ones(len(candidates))
    else:
        if not a[previous, current]:
            raise ValueError("The previous and current nodes must be adjacent")
        weight = np.where(
            candidates == previous, 1 / p, np.where(a[previous, candidates] > 0, 1.0, 1 / q)
        )
    return candidates, weight / weight.sum()


def walks(a, *, repeats=6, length=12, p=1.0, q=1.0, seed=7):
    """Each node starts one walk per round. Isolates produce singletons."""
    a = check_graph(a)
    if repeats < 1 or length < 1:
        raise ValueError("Use positive repeats and length")
    rng = np.random.default_rng(seed)
    cache = {}
    paths = []
    for _ in range(repeats):
        for node in rng.permutation(len(a)):
            path = [int(node)]
            for _ in range(length - 1):
                key = (path[-2] if len(path) > 1 else None, path[-1])
                if key not in cache:
                    nbr, prob = transition(a, *key, p=p, q=q)
                    cache[key] = nbr, prob.cumsum()
                nbr, cdf = cache[key]
                if not len(nbr):
                    break
                k = min(int(np.searchsorted(cdf, rng.random())), len(nbr) - 1)
                path.append(int(nbr[k]))
            paths.append(path)
    return paths


def contexts(paths, window):
    if window < 1:
        raise ValueError("The context radius must be positive")
    return np.asarray(
        [
            (u, path[j])
            for path in paths
            for i, u in enumerate(path)
            for j in range(max(0, i - window), min(i + window + 1, len(path)))
            if j != i
        ],
        dtype=int,
    ).reshape(-1, 2)


def skipgram(paths, n, *, width=16, window=2, negative=4, epochs=8, seed=7):
    """Learn center and context tables. Return the center vectors and epoch losses."""
    pairs = torch.as_tensor(contexts(paths, window), dtype=torch.long)
    if (
        not len(pairs)
        or min(width, negative, epochs, n) < 1
        or pairs.min() < 0
        or pairs.max() >= n
    ):
        raise ValueError("Check walk indices, dimensions and number of training pairs")
    generator = torch.Generator().manual_seed(seed)
    counts = torch.bincount(pairs[:, 1], minlength=n).float().pow(0.75)
    center = torch.nn.Parameter(torch.randn(n, width, generator=generator) * 0.1)
    other = torch.nn.Parameter(torch.zeros(n, width))
    opt = torch.optim.Adam([center, other], lr=0.035)
    loss_log = []
    for _ in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(pairs), generator=generator).split(512):
            source, target = pairs[idx].T
            noise = torch.multinomial(
                counts, len(idx) * negative, replacement=True, generator=generator
            ).view(len(idx), negative)
            v = center[source]
            pos = (v * other[target]).sum(1)
            neg = (v[:, None, :] * other[noise]).sum(-1)
            loss = -(F.logsigmoid(pos) + F.logsigmoid(-neg).sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        loss_log.append(total / len(pairs))
    return center.detach().numpy(), np.array(loss_log)


def cosine(z):
    normed = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    return normed @ normed.T
