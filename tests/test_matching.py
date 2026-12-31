from collections import Counter
from itertools import combinations

import networkx as nx
import numpy as np
import pytest

from graph_learning_lab.data import TEST, TRAIN, VALID, campus
from graph_learning_lab.links import LinkSplit, Pairs, ranking, split_links
from graph_learning_lab.matching import MatchingPool, baselines, ring_lattice, structure


def hand_split():
    """A cubic bipartite graph and a four-clique, reduced to a path and a cycle."""

    def pairs(yes, no):
        assert len(yes) == len(no)
        return Pairs(np.array(yes + no), np.repeat([1, 0], len(yes)))

    path = [(i, i + 1) for i in range(5)]
    cycle = [(6, 7), (7, 8), (8, 9), (6, 9)]
    train = pairs(path + cycle, [(0, 2), (0, 4), (1, 6)] + [(i, 7) for i in range(6)])
    valid = pairs([(0, 5), (6, 8), (7, 9)], [(1, 5), (0, 8), (0, 9)])
    test = pairs([(0, 3), (2, 5), (1, 4)], [(3, 5), (1, 3), (0, 6)])
    full = np.zeros((10, 10))
    for part in (train, valid, test):
        u, v = part.ids[part.labels == 1].T
        full[u, v] = full[v, u] = 1
        if part is train:
            observed = full.copy()
    return full, LinkSplit(observed, (train, valid, test))


def test_shortage_and_ties_by_hand():
    full, split = hand_split()
    assert np.all(full.sum(1) == 3)
    degree, component = structure(split.observed)
    np.testing.assert_array_equal(degree, [1, 2, 2, 2, 2, 1, 2, 2, 2, 2])
    np.testing.assert_array_equal(component, [0] * 6 + [1] * 4)
    scores = baselines(split.observed, degree=3)
    test = split.parts[TEST]
    np.testing.assert_array_equal(test.select(scores["shortfall"]), [2, 2, 1, 2, 1, 2])
    np.testing.assert_array_equal(test.select(scores["component"]), [1, 1, 1, 1, 1, 0])
    # Each positive beats the cross-component negative and ties the other two.
    result = ranking(test.labels, test.select(scores["component"]))
    assert result == pytest.approx({"auc": (1 + 0.5 * 2) / 3, "ap": 3 / 5})

    conditions, counts = MatchingPool(full, split).draw(seed=101, repeat=0)
    assert counts == [
        dict(component=0, low=1, high=2, positives=2, available=1, retained=1, dropped=1),
        dict(component=0, low=2, high=2, positives=1, available=2, retained=1, dropped=0),
    ]
    # Only one eligible (1, 2) nonedge remains, an original test negative.
    assert (3, 5) in map(tuple, conditions["strict"].ids[2:])
    for name, pairs in conditions.items():
        assert pairs.labels.tolist() == [1, 1, 0, 0]
        np.testing.assert_array_equal(pairs.ids[:2], conditions["strict"].ids[:2])
        for method, matrix in scores.items():
            if name == "strict" or (name == "degree" and method == "shortfall"):
                assert ranking(pairs.labels, pairs.select(matrix)) == {"auc": 0.5, "ap": 0.5}


def test_exhausted_strict_pool_keeps_counts_and_returns_empty_pairs():
    full = nx.to_numpy_array(nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3)))
    split = split_links(full, seed=2)
    conditions, counts = MatchingPool(full, split).draw(seed=2, repeat=0)
    assert len(counts) == 1
    assert counts[0]["dropped"] == 1 and counts[0]["retained"] == 0
    for pairs in conditions.values():
        assert pairs.ids.shape == (0, 2) and pairs.labels.shape == (0,)
        assert pairs.select(full).size == 0


def test_ring_positions_and_wraparound():
    position = np.random.default_rng([101, 927]).permutation(72)
    a = ring_lattice(101)
    assert np.all(a.sum(1) == 8)
    for u, v in combinations(range(72), 2):
        distance = (position[u] - position[v]) % 72
        assert a[u, v] == a[v, u] == (distance <= 4 or distance >= 68)
    assert not np.array_equal(a, ring_lattice(102))


@pytest.mark.parametrize("full", [campus(101, 6).a, campus(101, 8).a, ring_lattice(101)])
def test_matching_separation_histograms_and_repeatability(full):
    split = split_links(full, seed=101)
    degree, component = structure(split.observed)
    scores = baselines(split.observed)
    pool = MatchingPool(full, split)
    test = split.parts[TEST]
    excluded = {tuple(p) for i in (TRAIN, VALID) for p in split.parts[i].ids}
    eligible = [
        (u, v)
        for u, v in combinations(range(len(full)), 2)
        if not full[u, v] and (u, v) not in excluded
    ]
    np.testing.assert_array_equal(pool.eligible, eligible)

    def histogram(ids, strict=False):
        return Counter(
            (component[u] if strict else None, *sorted((degree[u], degree[v]))) for u, v in ids
        )

    conditions, counts = pool.draw(101, 0)
    assert set(conditions) == {"uniform", "degree", "strict"}
    other, _ = pool.draw(101, 1)
    assert not np.array_equal(other["uniform"].ids, conditions["uniform"].ids)
    again, recount = pool.draw(101, 0)
    assert counts == recount
    n = sum(row["retained"] for row in counts)
    assert n > 0 and n + sum(row["dropped"] for row in counts) == sum(test.labels)
    for name, pairs in conditions.items():
        np.testing.assert_array_equal(pairs.ids, again[name].ids)
        np.testing.assert_array_equal(pairs.select(full), pairs.labels)
        np.testing.assert_array_equal(pairs.labels, np.repeat([1, 0], n))
        assert np.all(pairs.ids[:, 0] < pairs.ids[:, 1])
        assert len(set(map(tuple, pairs.ids))) == 2 * n
        assert excluded.isdisjoint(map(tuple, pairs.ids))
        yes, no = np.split(pairs.ids, 2)
        np.testing.assert_array_equal(yes, conditions["uniform"].ids[:n])
        assert set(map(tuple, yes)) <= set(map(tuple, test.ids[test.labels == 1]))
        if name != "uniform":
            assert histogram(yes) == histogram(no)
            assert ranking(pairs.labels, pairs.select(scores["shortfall"]))["auc"] == 0.5
        if name == "strict":
            assert histogram(yes, True) == histogram(no, True)
        same = pairs.select(scores["component"])
        assert same[:n].all()
        q = np.mean(same[n:] == 0)
        assert ranking(pairs.labels, same)["auc"] == pytest.approx(q + (1 - q) / 2)
        if name == "strict":
            assert q == 0
