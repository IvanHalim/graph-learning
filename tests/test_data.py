from dataclasses import replace

import networkx as nx
import numpy as np
import pytest

from graph_learning_lab.data import (
    TEST,
    TRAIN,
    VALID,
    campus,
    check_graph,
    club,
    edge_csv,
    stratified,
)
from graph_learning_lab.diffusion import (
    conductance,
    energy,
    normalize,
    pagerank,
    propagate,
    spectral_cut,
)


@pytest.mark.parametrize("k", [0, 2, 4, 6, 8])
def test_campus_is_a_matched_design(k):
    g = campus(within=k)
    original = campus(within=6)
    for field in ["x", "y", "split"]:
        np.testing.assert_array_equal(getattr(original, field), getattr(g, field))
    assert (g.a.sum(0) == 8).all()
    same = g.y[:, None] == g.y[None, :]
    assert ((g.a * same).sum(1) == k).all()
    for group in range(3):
        assert (g.a[g.y != group][:, g.y == group].sum(1) == (8 - k) // 2).all()
    assert np.array_equal(np.bincount(g.split), [12, 12, 48])


def test_club_identity_and_masks():
    g = club(41)
    assert g.a.sum() == 156
    np.testing.assert_array_equal(g.x, np.eye(34))
    assert np.array_equal(np.bincount(g.split), [6, 6, 22])
    for part in [TRAIN, VALID, TEST]:
        assert set(g.y[g.split == part]) == {0, 1}
    assert not np.array_equal(g.split, club(19).split)


@pytest.mark.parametrize(
    "a",
    [
        [],
        np.zeros((3, 2)),
        np.eye(3),
        [[0, 1], [0, 0]],
        [[0, 2], [2, 0]],
        [[0, np.nan], [np.nan, 0]],
    ],
)
def test_invalid_adjacency(a):
    with pytest.raises(ValueError):
        check_graph(a)


def test_split_and_feature_guards():
    g = club()
    with pytest.raises(ValueError):
        replace(g, x=g.x[:-1])
    with pytest.raises(ValueError):
        replace(g, split=np.zeros(len(g.y)))
    with pytest.raises(ValueError):
        stratified(g.y, 13, 4, np.random.default_rng(0))
    with pytest.raises(ValueError):
        campus(within=3)


def test_csv_collapse_and_limit(tmp_path):
    path = tmp_path / "edges.csv"
    path.write_text('source,target\n"Arc, A",B\nB,"Arc, A"\nB,C\n', encoding="utf-8")
    names, a = edge_csv(path)
    assert names == ["Arc, A", "B", "C"] and a.sum() == 4
    with pytest.raises(ValueError, match="at most"):
        edge_csv(path, limit=2)


@pytest.mark.parametrize(
    "content", ["a,b\n1,2", "source,target\n1,", "source,target\nX,X", "source,target\n"]
)
def test_csv_malformed(tmp_path, content):
    file = tmp_path / "bad.csv"
    file.write_text(content)
    with pytest.raises(ValueError):
        edge_csv(file)


def test_pagerank_personalized_with_isolate():
    a = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
    v = np.array([0.2, 0.3, 0.5])
    p = normalize(a, loops=False, symmetric=False)
    assert not p[2].any()
    p[2] = v
    answer = np.linalg.solve(np.eye(3) - 0.85 * p.T, 0.15 * v)
    np.testing.assert_allclose(pagerank(a, preference=v), answer)
    np.testing.assert_allclose(pagerank(a, 0, v), v)
    with pytest.raises(ValueError):
        pagerank(a, preference=[0, 0, 0])
    with pytest.raises(RuntimeError):
        pagerank(a, steps=1)


def test_spectral_cut_two_triangles():
    a = nx.to_numpy_array(nx.barbell_graph(3, 0))
    mask, _, eig = spectral_cut(a)
    assert mask[:3].all() != mask[3:].all()
    assert mask.sum() == 3 and abs(eig[0]) < 1e-8
    assert conductance(a, mask) == pytest.approx(1 / 7)
    with pytest.raises(ValueError):
        spectral_cut(np.zeros((3, 3)))


def test_diffusion_boundary_conditions():
    a = nx.to_numpy_array(nx.path_graph(3))
    a = np.pad(a, ((0, 1), (0, 1)))
    s = normalize(a)
    np.testing.assert_allclose(s, s.T)
    assert s[3, 3] == 1
    p = propagate(a, [0, -1, 1, -1])
    np.testing.assert_allclose(p, [[1, 0], [0.5, 0.5], [0, 1], [0.5, 0.5]])
    assert energy(a, np.ones((4, 2))) == 0
    with pytest.raises(ValueError):
        propagate(a, [-1] * 4)
