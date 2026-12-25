import csv
from pathlib import Path

import numpy as np
import pytest
import torch

from graph_learning_lab.cli import main
from graph_learning_lab.data import TEST
from graph_learning_lab.models import load_gcn, tensor
from graph_learning_lab.recommend import (
    Interactions,
    bipartite,
    evaluate,
    lightgcn,
    rank_items,
    reading_club,
)
from graph_learning_lab.study import node_cases, run

REF = Path(__file__).resolve().parents[1] / "docs" / "reference"


def read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_bipartite_paths_and_targets():
    data = reading_club()
    a = bipartite(data.train)
    assert (data.train.sum(1) == 8).all()
    assert not data.train[np.arange(90), data.target].any()
    np.testing.assert_array_equal(a.T, a)
    np.testing.assert_array_equal((a @ a)[:90, :90], data.train @ data.train.T)


def test_toy_recall_ndcg_mask_and_tie_breaking():
    d = Interactions(np.array([[1, 0, 0], [0, 1, 0]]), np.array([2, 0]))
    score = np.array([[50, 1, 2], [1, 50, 2]])
    assert evaluate(d, score, k=1) == {"recall@1": 0.5, "ndcg@1": 0.5}
    m = evaluate(d, score, k=2)
    assert m["recall@2"] == 1 and m["ndcg@2"] == pytest.approx((1 + 1 / np.log2(3)) / 2)
    np.testing.assert_array_equal(rank_items(d.train, np.zeros_like(score), 1), [[1], [0]])
    with pytest.raises(ValueError):
        rank_items(d.train, score, 3)


@pytest.mark.parametrize("layers", [0, 2])
def test_lightgcn_is_deterministic_and_masks_seen(layers):
    d = reading_club()
    scores, loss = lightgcn(d.train, layers=layers, epochs=8)
    assert scores.shape == d.train.shape and loss[-1] < loss[0]
    np.testing.assert_array_equal(scores, lightgcn(d.train, layers=layers, epochs=8)[0])
    ids = rank_items(d.train, scores)
    assert not d.train[np.arange(90)[:, None], ids].any()


def test_reference_gcn_weights_match_all_stored_predictions():
    records = read(REF / "predictions.csv")
    for seed in [7, 19, 41]:
        for name, g in node_cases(seed):
            model = load_gcn(REF / "weights" / f"{name}-{seed}.npz")
            with torch.no_grad():
                p = model(tensor(g.x), tensor(g.a)).softmax(-1).numpy()
            rows = [
                r
                for r in records
                if (r["model"], r["dataset"], int(r["seed"])) == ("gcn", name, seed)
            ]
            ids = [int(r["node"]) for r in rows]
            np.testing.assert_array_equal(ids, np.flatnonzero(g.split == TEST))
            np.testing.assert_array_equal(g.y[ids], [int(r["actual"]) for r in rows])
            np.testing.assert_array_equal(p[ids].argmax(1), [int(r["predicted"]) for r in rows])
            np.testing.assert_allclose(
                p[ids].max(1), [float(r["confidence"]) for r in rows], atol=2e-6
            )


def test_all_summary_records():
    metrics = read(REF / "metrics.csv")
    summary = read(REF / "summary.csv")
    assert len(metrics) == 147 and len(summary) == 49
    for agg in summary:
        values = [
            float(r["value"])
            for r in metrics
            if all(r[k] == agg[k] for k in ("task", "dataset", "model", "metric"))
        ]
        assert len(values) == int(agg["runs"]) == 3
        assert np.mean(values) == pytest.approx(float(agg["mean"]))
        assert np.std(values, ddof=1) == pytest.approx(float(agg["sample_sd"]))


def test_quick_run_and_existing_folder(tmp_path):
    folder = tmp_path / "run"
    main(["run", "--quick", "--out", str(folder)])
    rows = read(folder / "metrics.csv")
    assert {r["task"] for r in rows} == {"nodes", "links", "graphs", "ranking"}
    assert (folder / "comparison.png").read_bytes().startswith(b"\x89PNG")
    with pytest.raises(FileExistsError):
        run(folder)
    with pytest.raises(ValueError):
        run(tmp_path / "other", [7, 7])


def test_csv_cli(capsys):
    path = REF.parents[1] / "examples" / "edges.csv"
    main(["inspect", str(path), "--top", "2"])
    out = capsys.readouterr().out
    assert "7 nodes, 10 unique" in out and "Rio" in out and "Adamic-Adar" in out
    with pytest.raises(SystemExit):
        main(["inspect", str(path), "--top", "0"])
