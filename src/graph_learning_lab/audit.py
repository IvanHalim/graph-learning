"""Freeze one set of link predictions, then vary only the evaluation candidates."""

import csv
import json
import platform
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import torch

from .audit_report import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, report, summarize
from .data import TEST, TRAIN, VALID, campus
from .links import LinkSplit, Pairs, ranking, split_links
from .matching import MatchingPool, baselines, ring_lattice
from .study import link_matrices, link_settings

DATASETS = ("campus-6", "campus-8", "lattice")
METHODS = ("shortfall", "component", "common", "jaccard", "adamic_adar", "node2vec", "gae")
SEEDS = tuple(range(101, 121))


def frozen_scores(split, seed, quick=False):
    """Train once on the benchmark split. Every subsequent operation is a lookup."""
    scores = {**baselines(split.observed), **link_matrices(split, seed, quick)}
    for matrix in scores.values():
        matrix.setflags(write=False)
    return scores


@dataclass
class Audit:
    dataset: str
    seed: int
    split: LinkSplit
    scores: dict[str, np.ndarray]
    pool: MatchingPool
    samples: dict[tuple[str, int | str], Pairs]
    matches: list[dict]

    def metrics(self):
        """One record per method and candidate set, including any empty comparisons."""
        total = int(self.split.parts[TEST].labels.sum())
        for (condition, repeat), pairs in self.samples.items():
            n = int(pairs.labels.sum())
            same = pairs.select(self.scores["component"])[pairs.labels == 0]
            cross_fraction = float((same == 0).mean()) if n else ""
            for method, matrix in self.scores.items():
                values = (
                    ranking(pairs.labels, pairs.select(matrix)) if n else {"auc": "", "ap": ""}
                )
                yield dict(
                    dataset=self.dataset,
                    seed=self.seed,
                    condition=condition,
                    repeat=repeat,
                    retained=n,
                    dropped=total - n,
                    coverage=n / total,
                    cross_fraction=cross_fraction,
                    status="ok" if n else "empty",
                    method=method,
                    **values,
                )

    def write_pairs(self, writer):
        """Keep split order and full precision, including repeated candidate IDs."""
        parts = {
            ("train", ""): self.split.parts[TRAIN],
            ("validation", ""): self.split.parts[VALID],
            **self.samples,
        }
        for (name, repeat), pairs in parts.items():
            scores = [pairs.select(self.scores[key]).tolist() for key in METHODS]
            prefix = [self.dataset, self.seed, name, repeat]
            for (u, v), label, *values in zip(pairs.ids, pairs.labels, *scores, strict=True):
                writer.writerow([*prefix, u, v, label, *values])


def evaluate(dataset, seed, repeats=20, quick=False):
    """Run one graph, keeping the original test separate from the paired experiment."""
    if dataset not in DATASETS or repeats < 1:
        raise ValueError(f"Use one of {DATASETS} and a positive repeat count")
    full = ring_lattice(seed) if dataset == "lattice" else campus(seed, int(dataset[-1])).a
    split = split_links(full, seed)
    scores = frozen_scores(split, seed, quick)
    pool = MatchingPool(full, split)
    samples = {("original", ""): split.parts[TEST]}
    for repeat in range(repeats):
        conditions, counts = pool.draw(seed, repeat)
        samples.update({(name, repeat): pairs for name, pairs in conditions.items()})
    # The identities can change across draws, but stratum capacities never do.
    return Audit(dataset, seed, split, scores, pool, samples, counts)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(folder, seeds=None, repeats=None, quick=False):
    """Write a new standalone link audit. Quick defaults can be overridden separately."""
    seeds = tuple(seeds) if seeds is not None else (SEEDS[:2] if quick else SEEDS)
    repeats = (2 if quick else 20) if repeats is None else repeats
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct nonnegative seeds")
    if repeats < 1:
        raise ValueError("Use a positive repeat count")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    settings = dict(
        datasets=DATASETS,
        methods=METHODS,
        seeds=seeds,
        repeats=repeats,
        quick=quick,
        degree=8,
        nodes=72,
        holdout_fraction=0.15,
        **link_settings(quick),
        gae_selection="minimum validation loss",
        matching_rng="[seed, 4589, repeat]",
        lattice_rng="[seed, 927]",
        bootstrap_seed=BOOTSTRAP_SEED,
        bootstrap_draws=BOOTSTRAP_DRAWS,
        system=platform.system(),
        machine=platform.machine(),
        torch_threads=torch.get_num_threads(),
        python=platform.python_version(),
        numpy=np.__version__,
        torch=torch.__version__,
        networkx=nx.__version__,
    )
    (folder / "settings.json").write_text(
        json.dumps(settings, indent=2) + "\n", encoding="utf-8"
    )

    rows, matches = [], []
    example = None
    with (folder / "pairs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "seed", "condition", "repeat", "u", "v", "label", *METHODS])
        for seed in seeds:
            print(f"Seed {seed}  |  Campus-6, Campus-8, lattice", flush=True)
            for dataset in DATASETS:
                result = evaluate(dataset, seed, repeats, quick)
                result.write_pairs(writer)
                rows.extend(result.metrics())
                matches.extend(
                    dict(dataset=dataset, seed=seed, **row) for row in result.matches
                )
                if dataset == "lattice" and example is None:
                    example = (result.split.observed, result.samples["strict", 0], seed)
    write_csv(folder / "matches.csv", matches)
    write_csv(folder / "metrics.csv", rows)
    by_seed, summary = summarize(rows)
    write_csv(folder / "by_seed.csv", by_seed)
    write_csv(folder / "summary.csv", summary)
    report(folder, settings, rows, by_seed, summary, example)
