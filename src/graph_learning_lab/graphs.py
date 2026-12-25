"""Graph-level classification with matched degree sequences and sum pooling."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import TEST, TRAIN, VALID
from .models import tensor


def chord(n, short):
    """A ring plus one chord. A short chord closes a triangle."""
    if n < 8:
        raise ValueError("Use at least eight vertices")
    a = np.zeros((n, n))
    i = np.arange(n)
    a[i, (i + 1) % n] = a[(i + 1) % n, i] = 1
    j = 2 if short else n // 2
    a[0, j] = a[j, 0] = 1
    return a


@dataclass(frozen=True)
class Rings:
    a: np.ndarray
    y: np.ndarray
    split: np.ndarray


def rings(seed=7, n=16, repetitions=10):
    """Balanced pairs per split. Vary background chords and hold out entire backgrounds.

    Match the degree sequence by choosing all chord endpoints without replacement.
    Background chords connect vertices at least three ring steps apart.
    """
    if n < 14 or repetitions < 1:
        raise ValueError("Use n >= 14 and positive repetitions")
    rng = np.random.default_rng(seed)
    graphs, labels, split = [], [], []
    # The (unlabelled) isomorphism check prevents the same graph from crossing splits.
    import networkx as nx

    seen = {0: [], 1: []}
    targets = [TRAIN] * (3 * repetitions) + [VALID] * repetitions + [TEST] * repetitions
    for part in targets:
        for _ in range(2000):
            nodes = rng.choice(np.setdiff1d(np.arange(n), [0, 2, n // 2]), 4, replace=False)
            u, v = nodes[:2], nodes[2:]
            gap = np.abs(u - v)
            if np.min(np.minimum(gap, n - gap)) < 3:
                continue
            pair = []
            for label in (0, 1):
                a = chord(n, label)
                a[u, v] = a[v, u] = 1
                pair.append(a)
            objects = [nx.from_numpy_array(a) for a in pair]
            if any(
                any(nx.is_isomorphic(graph, prior) for prior in seen[label])
                for label, graph in enumerate(objects)
            ):
                continue
            for label, a in enumerate(pair):
                seen[label].append(objects[label])
                p = rng.permutation(n)
                graphs.append(a[np.ix_(p, p)])
                labels.append(label)
                split.append(part)
            break
        else:
            raise ValueError("Exhausted distinct graphs. Increase n or reduce repetitions")
    order = rng.permutation(len(labels))
    return Rings(np.array(graphs)[order], np.array(labels)[order], np.array(split)[order])


class GIN(nn.Module):
    """Graph isomorphism network with learnable self weight and layer-wise sum readout."""

    def __init__(self, width=24, layers=3):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(layers))
        self.blocks = nn.ModuleList()
        for i in range(layers):
            self.blocks.append(
                nn.Sequential(
                    nn.Linear(width if i else 2, width),
                    nn.ReLU(),
                    nn.Linear(width, width),
                    nn.BatchNorm1d(width),
                    nn.ReLU(),
                )
            )
        self.out = nn.Linear(width * layers, 2)

    def forward(self, a):
        # In this task all degrees are two or three. Keep one constant channel.
        degree = a.sum(-1)
        h = torch.stack([torch.ones_like(degree), degree - 2], -1)
        pooled = []
        for i, block in enumerate(self.blocks):
            m = (1 + self.eps[i]) * h + a @ h
            h = block(m.flatten(0, 1)).reshape(*degree.shape, -1)
            pooled.append(h.sum(1))
        return self.out(torch.cat(pooled, -1))


def fit_gin(data, seed=7, epochs=100):
    """Batch statistics use only training graphs. Restore the lowest validation loss."""
    from copy import deepcopy

    if epochs < 1:
        raise ValueError("Train for at least one epoch")
    a, y = tensor(data.a), torch.as_tensor(data.y, dtype=torch.long)
    train, val = data.split == TRAIN, data.split == VALID
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = GIN()
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)
    history = []
    best = np.inf
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(a[train]), y[train])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            valid = F.cross_entropy(model(a[val]), y[val]).item()
            history.append([loss.item(), valid])
            if valid < best:
                best, state = valid, deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model, np.array(history)
