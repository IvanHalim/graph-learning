from dataclasses import replace

import networkx as nx
import numpy as np
import pytest
import torch

from graph_learning_lab.data import TEST, TRAIN, campus, club
from graph_learning_lab.diffusion import normalize
from graph_learning_lab.graphs import GIN, fit_gin, rings
from graph_learning_lab.models import (
    ARCHITECTURES,
    GAT,
    fit_node,
    load_gcn,
    save_gcn,
    support,
    tensor,
)


@pytest.mark.parametrize("method", ARCHITECTURES)
def test_model_permutation_equivariance_and_gradients(method):
    g = campus()
    net = ARCHITECTURES[method](6, 16, 3)
    p = np.random.default_rng(12).permutation(len(g.y))
    x, a = tensor(g.x), tensor(g.a)
    z = net(x, a)
    np.testing.assert_equal(tuple(z.shape), (72, 3))
    torch.testing.assert_close(net(x[p], a[p][:, p]), z[p], atol=2e-6, rtol=1e-5)
    z.square().sum().backward()
    assert all(
        par.grad is not None and torch.isfinite(par.grad).all() for par in net.parameters()
    )


@pytest.mark.parametrize("method", ARCHITECTURES)
def test_test_labels_cannot_change_training_or_selection(method):
    g = campus()
    y = g.y.copy()
    y[g.split == TEST] = (y[g.split == TEST] + 1) % 3
    a = fit_node(g, method, epochs=6)
    b = fit_node(replace(g, y=y), method, epochs=6)
    assert a.epoch == b.epoch == a.history[:, 1].argmin() + 1
    np.testing.assert_array_equal(a.history, b.history)
    np.testing.assert_array_equal(a.predict(g), b.predict(g))
    np.testing.assert_allclose(a.predict(g).sum(1), 1, atol=2e-7)


def test_gcn_math_archive_and_rng(tmp_path):
    g = club()
    state = torch.random.get_rng_state()
    fit = fit_node(g, epochs=8)
    assert torch.equal(state, torch.random.get_rng_state())
    path = tmp_path / "net.npz"
    save_gcn(path, fit.model)
    loaded = load_gcn(path)
    assert torch.equal(state, torch.random.get_rng_state())
    with np.load(path, allow_pickle=False) as p:
        s = normalize(g.a)
        h = np.maximum((s @ g.x) @ p["first.weight"].T + p["first.bias"], 0)
        z = (s @ h) @ p["last.weight"].T + p["last.bias"]
    pred = loaded(tensor(g.x), tensor(g.a)).detach().numpy()
    np.testing.assert_allclose(pred, z, atol=1e-6)
    np.testing.assert_allclose(fit.predict(g), torch.from_numpy(pred).softmax(-1).numpy())


def test_attention_respects_mask_and_self_loops():
    g = club()
    a = tensor(g.a)
    a[0, :] = a[:, 0] = 0
    net = GAT(34, 16, 2)
    _, weights = net.first(tensor(g.x), a)
    torch.testing.assert_close(weights.sum(-1), torch.ones(4, 34))
    assert (weights[:, 0, 0] == 1).all()
    assert not weights[:, (a + torch.eye(34)) == 0].any()
    with pytest.raises(ValueError):
        GAT(34, 13, 2)


@pytest.mark.parametrize("loops,symmetric", [(False, False), (True, True), (False, True)])
def test_batched_support_including_isolates(loops, symmetric):
    a = np.pad(club().a, ((0, 1), (0, 1)))
    expected = normalize(a, loops=loops, symmetric=symmetric)
    got = support(tensor(np.stack([a, a])), loops, symmetric)
    np.testing.assert_allclose(got.numpy(), np.stack([expected] * 2), atol=1e-7)


def test_rings_no_isomorphic_duplicates_across_splits():
    d = rings(repetitions=2)
    assert np.all(np.sort(d.a.sum(-1), axis=1) == np.sort(d.a[0].sum(-1)))
    np.testing.assert_array_equal(np.trace(d.a @ d.a @ d.a, axis1=1, axis2=2) / 6, d.y)
    graphs = [nx.from_numpy_array(a) for a in d.a]
    for i, u in enumerate(graphs):
        for j, v in enumerate(graphs[:i]):
            if d.split[i] != d.split[j] and d.y[i] == d.y[j]:
                assert not nx.is_isomorphic(u, v)
    assert set(d.y[d.split == TRAIN]) == {0, 1}


def test_gin_invariance_and_regular_failure():
    d = rings(repetitions=1)
    model, h = fit_gin(d, epochs=4)
    assert len(h) == 4 and np.isfinite(h).all() and not model.training
    a = tensor(d.a)
    p = torch.randperm(a.shape[1])
    torch.testing.assert_close(model(a), model(a[:, p][:, :, p]), atol=2e-5, rtol=1e-5)
    family = [nx.cycle_graph(6), nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3))]
    batch = tensor(np.stack([nx.to_numpy_array(g) for g in family]))
    z = GIN().eval()(batch)
    torch.testing.assert_close(z[0], z[1])
