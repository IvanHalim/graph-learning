import csv
import json
from collections import defaultdict
from unittest.mock import patch

import networkx as nx
import numpy as np
import pytest

from graph_learning_lab import audit, links, walks
from graph_learning_lab.audit_report import primary_pairs, summarize
from graph_learning_lab.cli import main
from graph_learning_lab.data import TEST, campus


def test_one_split_and_fit_per_graph_with_frozen_scores():
    with (
        patch.object(audit, "split_links", wraps=links.split_links) as split,
        patch.object(walks, "skipgram", wraps=walks.skipgram) as embedding,
        patch.object(links, "autoencode", wraps=links.autoencode) as encoder,
    ):
        graph = audit.evaluate("campus-8", 114, repeats=3, quick=True)
        assert len(list(graph.metrics())) == 10 * len(audit.METHODS)
        split.assert_called_once()
        embedding.assert_called_once()
        encoder.assert_called_once_with(graph.split, seed=114, epochs=10)

    original = links.split_links(campus(114, 8).a, 114)
    for before, after in zip(original.parts, graph.split.parts, strict=True):
        np.testing.assert_array_equal(before.ids, after.ids)
        np.testing.assert_array_equal(before.labels, after.labels)
    assert graph.samples["original", ""] is graph.split.parts[TEST]
    assert tuple(graph.scores) == audit.METHODS
    for matrix in graph.scores.values():
        assert not matrix.flags.writeable
    # Retained edges always use their original scores, across draws and methods.
    for matrix in graph.scores.values():
        test = original.parts[TEST]
        lookup = dict(zip(map(tuple, test.ids), test.select(matrix), strict=True))
        for pairs in graph.samples.values():
            positives = pairs.ids[pairs.labels == 1]
            np.testing.assert_array_equal(
                pairs.select(matrix)[pairs.labels == 1], [lookup[tuple(p)] for p in positives]
            )


def test_empty_comparisons_have_no_estimates(monkeypatch):
    full = nx.to_numpy_array(nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3)))
    monkeypatch.setattr(audit, "ring_lattice", lambda seed: full)
    graph = audit.evaluate("lattice", 2, repeats=1, quick=True)
    rows = list(graph.metrics())
    for r in rows:
        if r["condition"] != "original":
            assert r["status"] == "empty" and r["coverage"] == 0
            assert r["auc"] == r["ap"] == r["cross_fraction"] == ""
    by_seed, summary = summarize(rows)
    assert all(r["mean"] == "" for r in by_seed if r["condition"] != "original")
    for r in summary:
        if r["condition"] == "original":
            assert r["seeds"] == 1 and r["lower"] == r["upper"] == ""
        else:
            assert r["seeds"] == 0 and r["mean"] == r["lower"] == r["upper"] == ""


def test_paired_bootstrap_uses_graph_means_and_separates_repeat_sd():
    # Unequal draw counts expose accidentally weighting the first graph twice.
    rows = []
    for seed, scores in [(1, [0.625, 0.875]), (2, [0.5])]:
        for repeat, score in enumerate(scores):
            for name, value in [("uniform", 0.5), ("degree", score), ("strict", score - 0.25)]:
                rows.append(
                    dict(
                        dataset="campus-8",
                        seed=seed,
                        method="gae",
                        condition=name,
                        repeat=repeat,
                        status="ok",
                        auc=value,
                        ap=0.5,
                    )
                )
    by_seed, summary = summarize(reversed(rows))
    seeds, degree, strict = primary_pairs(by_seed)
    assert seeds == [1, 2]
    np.testing.assert_equal(degree, [0.75, 0.5])
    np.testing.assert_equal(strict, degree - 0.25)
    estimates = {r["condition"]: r for r in summary if r["metric"] == "auc"}
    assert estimates["degree"]["mean"] == 0.625
    assert estimates["degree"]["mean_repeat_sd"] == pytest.approx(
        np.std([0.625, 0.875], ddof=1)
    )
    delta = estimates["strict-degree"]
    assert delta["lower"] == delta["mean"] == delta["upper"] == -0.25
    assert delta["falls"] == 2 and delta["seed_sd"] == delta["mean_repeat_sd"] == 0
    with pytest.raises(ValueError, match="paired"):
        summarize(rows[:-1])


def test_roundoff_in_tied_difference_is_not_a_fall():
    rows = []
    for name, sample in [
        ("uniform", [0.6, 0.8]),
        ("degree", [0.7, 0.7]),
        ("strict", [0.5, 0.5]),
    ]:
        for i, value in enumerate(sample):
            rows.append(
                dict(
                    dataset="campus-8",
                    seed=1,
                    method="component",
                    condition=name,
                    repeat=i,
                    status="ok",
                    auc=value,
                    ap=value,
                )
            )
    _, summary = summarize(rows)
    delta = next(r for r in summary if r["condition"] == "degree-uniform")
    assert delta["mean"] == 0 and delta["falls"] == 0


def test_cli_reconstructs_every_estimate_and_protects_outputs(tmp_path):
    folder = tmp_path / "audit"
    main(["audit-links", "--out", str(folder), "--quick", "--seeds", "114", "--repeats", "3"])
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    assert settings["quick"] and settings["seeds"] == [114] and settings["repeats"] == 3
    for name in ("paired.png", "lattice.png"):
        assert (folder / name).read_bytes().startswith(b"\x89PNG")
    assert "Campus-8" in (folder / "report.md").read_text(encoding="utf-8")

    def read(name):
        with (folder / name).open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    counts = read("matches.csv")
    candidates = defaultdict(list)
    seen = {}
    for p in read("pairs.csv"):
        key = p["dataset"], p["u"], p["v"]
        record = [p[k] for k in ("label", *audit.METHODS)]
        assert seen.setdefault(key, record) == record
        candidates[p["dataset"], p["condition"], p["repeat"]].append(p)

    rows = read("metrics.csv")
    assert len(rows) == 3 * (1 + 3 * 3) * len(audit.METHODS)
    for row in rows:
        dataset = row["dataset"]
        pairs = candidates[dataset, row["condition"], row["repeat"]]
        truth = [int(p["label"]) for p in pairs]
        values = [float(p[row["method"]]) for p in pairs]
        if row["condition"] != "original":
            assert sum(truth) == sum(
                int(r["retained"]) for r in counts if r["dataset"] == dataset
            )
        for metric, value in links.ranking(truth, values).items():
            assert value == float(row[metric])
    by_seed, summary = summarize(rows)
    for name, contents in [("by_seed.csv", by_seed), ("summary.csv", summary)]:
        assert read(name) == [{k: str(v) for k, v in r.items()} for r in contents]
    with pytest.raises(FileExistsError):
        audit.run(folder, quick=True)
    assert read("metrics.csv") == rows


@pytest.mark.parametrize("seeds,repeats", [([], 2), ([1, 1], 1), ([-1], 1), ([1], 0)])
def test_invalid_settings_do_not_create_output(tmp_path, seeds, repeats):
    folder = tmp_path / "new"
    with pytest.raises(ValueError):
        audit.run(folder, seeds, repeats)
    assert not folder.exists()
