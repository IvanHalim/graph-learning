"""Implicit-feedback recommendation as bipartite graph learning."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .models import support, tensor


@dataclass(frozen=True)
class Interactions:
    train: np.ndarray
    target: np.ndarray


def reading_club(seed=7):
    """Each reader chooses nine distinct articles, eight visible and one held out.

    Three topics are equally common. Some articles are broadly popular.
    """
    rng = np.random.default_rng(seed)
    users, items = 90, 60
    interest = np.arange(users) % 3
    topic = rng.permutation(np.arange(items) % 3)
    popularity = rng.lognormal(0, 0.6, items)
    train = np.zeros((users, items))
    target = np.zeros(users, dtype=int)
    for u, t in enumerate(interest):
        weights = popularity * np.where(topic == t, 25.0, 1.0)
        chosen = rng.choice(items, size=9, replace=False, p=weights / weights.sum())
        rng.shuffle(chosen)
        train[u, chosen[1:]] = 1
        target[u] = chosen[0]
    return Interactions(train, target)


def bipartite(matrix):
    users, items = matrix.shape
    a = np.zeros((users + items, users + items))
    a[:users, users:] = matrix
    a[users:, :users] = matrix.T
    return a


def lightgcn(train, *, layers=2, width=16, epochs=90, seed=7):
    """Optimize a pairwise BPR objective with uniform unobserved alternatives.

    Only the training matrix enters optimization. Depth zero is matrix factorization.
    """
    if (
        train.ndim != 2
        or not np.isin(train, [0, 1]).all()
        or np.any(train.sum(1) == train.shape[1])
        or not train.any()
    ):
        raise ValueError(
            "Use binary observations with positives and some unseen items per reader"
        )
    if layers < 0 or min(epochs, width) < 1:
        raise ValueError("Check depth, epochs and width")
    generator = torch.Generator().manual_seed(seed)
    s = support(tensor(bipartite(train)), self_loops=False)
    initial = torch.nn.Parameter(0.1 * torch.randn(len(s), width, generator=generator))
    opt = torch.optim.Adam([initial], lr=0.04)
    count = len(train)
    u, i = torch.nonzero(tensor(train), as_tuple=True)
    missing = tensor(1 - train)[u]

    def scores():
        z = [initial]
        for _ in range(layers):
            z.append(s @ z[-1])
        pooled = torch.stack(z).mean(0)
        return pooled[:count] @ pooled[count:].T

    history = []
    for _ in range(epochs):
        j = torch.multinomial(missing, 1, generator=generator).flatten()
        affinity = scores()
        loss = (
            F.softplus(affinity[u, j] - affinity[u, i]).mean() + 1e-3 * initial.square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(loss.item())
    return scores().detach().numpy(), np.array(history)


def rank_items(train, scores, k=5):
    if train.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Need a finite score for each reader and item")
    if k < 1 or k > (train == 0).sum(1).min():
        raise ValueError("k must fit within every unseen candidate set")
    masked = np.where(train > 0, -np.inf, scores)
    return np.argsort(-masked, axis=1, kind="stable")[:, :k]


def evaluate(data: Interactions, scores, k=5):
    if data.train[np.arange(len(data.train)), data.target].any():
        raise ValueError("Held-out items cannot be visible during training")
    recs = rank_items(data.train, scores, k)
    hits = recs == data.target[:, None]
    gain = hits / np.log2(np.arange(2, k + 2))
    return {f"recall@{k}": float(hits.any(1).mean()), f"ndcg@{k}": float(gain.sum(1).mean())}
