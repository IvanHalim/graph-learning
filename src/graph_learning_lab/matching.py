"""Observed-graph baselines and controlled candidate sets for link evaluation."""

from collections import Counter, defaultdict

import networkx as nx
import numpy as np

from .data import TEST, TRAIN, VALID, check_graph
from .links import LinkSplit, Pairs


def ring_positions(seed):
    """Positions indexed by node ID, for construction and illustration only."""
    return np.random.default_rng([seed, 927]).permutation(72)


def ring_lattice(seed):
    """Join each node to its four neighbors on either side of a shuffled ring."""
    position = ring_positions(seed)
    distance = np.abs(position[:, None] - position)
    distance = np.minimum(distance, len(position) - distance)
    return ((distance > 0) & (distance <= 4)).astype(float)


def structure(observed):
    """Observed degrees and component IDs ordered by each component's smallest node."""
    a = check_graph(observed)
    groups = nx.connected_components(nx.from_numpy_array(a))
    component = np.empty(len(a), dtype=int)
    for i, members in enumerate(sorted(groups, key=min)):
        component[list(members)] = i
    return a.sum(axis=1, dtype=int), component


def baselines(observed, degree=8):
    """Use the public regular degree and the connectivity preserved by the holdout."""
    d, component = structure(observed)
    missing = degree - d
    return {
        "shortfall": np.outer(missing, missing).astype(float),
        "component": np.equal.outer(component, component).astype(float),
    }


class MatchingPool:
    """Index test positives and eligible nonedges once per graph, for evaluation only."""

    def __init__(self, full, split: LinkSplit):
        allowed = np.triu(check_graph(full) == 0, 1)
        for part in (split.parts[TRAIN], split.parts[VALID]):
            allowed[tuple(part.ids.T)] = False
        # Enumerate lexicographically, keeping the original test negatives eligible.
        self.eligible = np.argwhere(allowed)
        degree, component = structure(split.observed)
        self.positives = defaultdict(list)
        self.within = defaultdict(list)
        self.by_degree = defaultdict(list)
        test = split.parts[TEST]
        for u, v in test.ids[test.labels == 1]:
            key = (component[u], *sorted((degree[u], degree[v])))
            self.positives[key].append((u, v))
        for u, v in self.eligible:
            degrees = tuple(sorted((degree[u], degree[v])))
            self.by_degree[degrees].append((u, v))
            if component[u] == component[v]:
                self.within[(component[u], *degrees)].append((u, v))

    def draw(self, seed, repeat):
        """Match strictly first. Reuse the retained positives for two wider comparisons.

        If no positive can be matched, all three Pairs are empty. Keep the counts
        to show exactly which strata ran out of alternatives.
        """
        rng = np.random.default_rng([seed, 4589, repeat])
        counts, positives, strict = [], [], []
        histogram = Counter()

        def sample(group, n):
            return [group[i] for i in rng.permutation(len(group))[:n]]

        for key in sorted(self.positives):
            yes, no = self.positives[key], self.within.get(key, [])
            n = min(len(yes), len(no))
            component, low, high = map(int, key)
            counts.append(
                dict(
                    component=component,
                    low=low,
                    high=high,
                    positives=len(yes),
                    available=len(no),
                    retained=n,
                    dropped=len(yes) - n,
                )
            )
            if n:
                positives.extend(sample(yes, n))
                strict.extend(sample(no, n))
                histogram[low, high] += n

        uniform = sample(self.eligible, len(positives))
        degree = []
        # Each degree group contains all its strict matches, so it always has enough.
        for key, n in sorted(histogram.items()):
            degree.extend(sample(self.by_degree[key], n))

        conditions = {}
        for name, negatives in [("uniform", uniform), ("degree", degree), ("strict", strict)]:
            ids = np.asarray(positives + negatives, dtype=int).reshape(-1, 2)
            conditions[name] = Pairs(ids, np.repeat([1, 0], len(positives)))
        return conditions, counts
