import networkx as nx
import numpy as np
import pytest

from graph_learning_lab.data import TEST, TRAIN, campus, club
from graph_learning_lab.links import autoencode, local_scores, ranking, split_links
from graph_learning_lab.walks import contexts, cosine, skipgram, transition, walks


def test_biased_walk_probabilities():
    a = np.array([[0, 1, 1, 0], [1, 0, 1, 1], [1, 1, 0, 0], [0, 1, 0, 0]])
    nodes, prob = transition(a, 0, 1, p=2, q=4)
    np.testing.assert_array_equal(nodes, [0, 2, 3])
    np.testing.assert_allclose(prob, [2 / 7, 4 / 7, 1 / 7])
    np.testing.assert_allclose(transition(a, None, 1, p=2, q=4)[1], np.full(3, 1 / 3))
    with pytest.raises(ValueError):
        transition(a, 0, 1, p=0)


def test_walks_are_reproducible_and_obey_observed_edges():
    a = np.pad(club().a, ((0, 1), (0, 1)))
    paths = walks(a, repeats=2, length=6, seed=114)
    assert paths == walks(a, repeats=2, length=6, seed=114)
    assert paths.count([34]) == 2
    for path in paths:
        assert all(a[u, v] for u, v in zip(path[:-1], path[1:], strict=True))
    np.testing.assert_array_equal(contexts([[0, 1, 2]], 1), [[0, 1], [1, 0], [1, 2], [2, 1]])


def test_skipgram_training_and_cosine():
    paths = walks(club().a, repeats=2, length=7)
    z, h = skipgram(paths, 34, width=8, epochs=4)
    assert np.isfinite(h).all() and h[-1] < h[0]
    np.testing.assert_array_equal(z, skipgram(paths, 34, width=8, epochs=4)[0])
    similarity = cosine(z)
    np.testing.assert_allclose(similarity, similarity.T)
    np.testing.assert_allclose(similarity.diagonal(), 1, atol=1e-6)
    with pytest.raises(ValueError):
        skipgram([[1]], 2)


@pytest.mark.parametrize("g", [club(), campus(7, 0), campus(7, 8)])
def test_split_hides_both_directions_and_preserves_components(g):
    d = split_links(g.a)
    edge_set = set()
    recovered = np.zeros_like(g.a)
    for index, part in enumerate(d.parts):
        i, j = part.ids.T
        assert np.all(i < j)
        assert part.labels.sum() * 2 == len(i)
        assert (g.a[i, j] == part.labels).all()
        np.testing.assert_array_equal(
            part.select(d.observed), part.labels if index == TRAIN else np.zeros_like(i)
        )
        assert (d.observed[i, j] == d.observed[j, i]).all()
        assert not edge_set.intersection(map(tuple, part.ids))
        edge_set.update(map(tuple, part.ids))
        recovered[i, j] = part.labels
    assert len(edge_set) == g.a.sum()
    np.testing.assert_array_equal(recovered + recovered.T, g.a)

    def components(a):
        return set(map(frozenset, nx.connected_components(nx.from_numpy_array(a))))

    assert components(g.a) == components(d.observed)


@pytest.mark.parametrize("graph", [nx.path_graph(8), nx.complete_graph(6)])
def test_split_rejects_impossible_graphs(graph):
    with pytest.raises(ValueError):
        split_links(nx.to_numpy_array(graph))


def test_local_link_scores_by_hand():
    a = nx.to_numpy_array(nx.path_graph(4))
    scores = local_scores(a)
    assert scores["common"][0, 2] == 1
    assert scores["jaccard"][0, 2] == 0.5
    assert scores["adamic_adar"][0, 2] == pytest.approx(1 / np.log(2))
    assert scores["common"][0, 3] == 0


@pytest.mark.parametrize(
    "values,auc,ap",
    [
        ([3.0, 2.0, 1.0, 0.0], 1.0, 1.0),
        ([1.0, 1.0, 1.0, 1.0], 0.5, 0.5),
        ([0.0, 1.0, 2.0, 3.0], 0.0, (1 / 3 + 2 / 4) / 2),
        ([3.0, 2.0, 2.0, 1.0], 0.875, (1 + 2 / 3) / 2),
    ],
)
def test_ranking_tied_thresholds(values, auc, ap):
    result = ranking([1, 1, 0, 0], values)
    assert result["auc"] == pytest.approx(auc)
    assert result["ap"] == pytest.approx(ap)
    assert ranking([0, 0, 1, 1], values[::-1]) == result


def test_autoencoder_ignores_hidden_test_labels():
    split = split_links(campus().a)
    scores, h = autoencode(split, epochs=8)
    split.parts[TEST].labels[:] = 0
    again, history = autoencode(split, epochs=8)
    np.testing.assert_array_equal(again, scores)
    np.testing.assert_array_equal(h, history)
    np.testing.assert_allclose(scores.T, scores)
    val = split.parts[1]
    v = val.select(scores)
    ce = (np.logaddexp(0, v) - val.labels * v).mean()
    assert ce == pytest.approx(h[:, 1].min(), abs=1e-6)
