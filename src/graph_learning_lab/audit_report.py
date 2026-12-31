"""Seed-level inference from link audit records, without training any models."""

from collections import defaultdict

import numpy as np

BOOTSTRAP_SEED = 4589
BOOTSTRAP_DRAWS = 10_000
CONDITIONS = ("original", "uniform", "degree", "strict")
CONTRASTS = (("degree", "uniform"), ("strict", "degree"), ("strict", "uniform"))


def _sd(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else ""


def summarize(rows, *, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Accept metrics() records or a DictReader over metrics.csv.

    Subtract paired draws before taking means. Each seed gets one vote, even
    if it has fewer retained edges. Never resample edges or individual draws.
    """
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = row["dataset"], int(row["seed"]), row["method"]
        series = grouped[key][row["condition"]]
        if row["status"] == "ok":
            series[row["repeat"]] = np.array([row["auc"], row["ap"]], dtype=float)

    by_seed, groups = [], defaultdict(list)
    for (dataset, graph_seed, method), series in grouped.items():
        for left, right in CONTRASTS:
            if series[left].keys() != series[right].keys():
                raise ValueError("Expected paired repeats across all three sampling conditions")
            series[f"{left}-{right}"] = {
                i: pair - series[right][i] for i, pair in series[left].items()
            }
        for condition, values in series.items():
            for j, metric in enumerate(("auc", "ap")):
                sample = [v[j] for v in values.values()]
                mean = float(np.mean(sample)) if sample else ""
                # Subtraction before averaging can leave a tiny residual for an exact tie.
                if sample and "-" in condition and abs(mean) < 1e-15:
                    mean = 0.0
                row = dict(
                    dataset=dataset,
                    seed=graph_seed,
                    method=method,
                    condition=condition,
                    metric=metric,
                    repeats=len(sample),
                    mean=mean,
                    repeat_sd=_sd(sample),
                )
                by_seed.append(row)
                groups[dataset, method, condition, metric].append(row)

    summary = []
    # Reuse the same bootstrap indices for all columns with the same ordered seeds.
    indices = {}
    for (dataset, method, condition, metric), records in groups.items():
        valid = sorted((r for r in records if r["repeats"]), key=lambda r: r["seed"])
        ids = tuple(r["seed"] for r in valid)
        values = np.array([r["mean"] for r in valid])
        within = [r["repeat_sd"] for r in valid if r["repeat_sd"] != ""]
        low = high = ""
        if len(ids) > 1:
            if ids not in indices:
                rng = np.random.default_rng(seed)
                indices[ids] = rng.integers(len(ids), size=(draws, len(ids)))
            means = values[indices[ids]].mean(axis=1)
            low, high = np.quantile(means, [0.025, 0.975])
        summary.append(
            dict(
                dataset=dataset,
                method=method,
                condition=condition,
                metric=metric,
                seeds=len(ids),
                mean=float(values.mean()) if valid else "",
                lower=low,
                upper=high,
                seed_sd=_sd(values),
                mean_repeat_sd=float(np.mean(within)) if within else "",
                falls=int((values < 0).sum()) if "-" in condition and valid else "",
            )
        )
    return by_seed, summary


def primary_pairs(by_seed):
    """Campus-8 GAE AUCs in seed order, omitting explicitly empty comparisons."""
    pairs = defaultdict(dict)
    for row in by_seed:
        if (
            row["dataset"] == "campus-8"
            and row["method"] == "gae"
            and row["metric"] == "auc"
            and row["condition"] in ("degree", "strict")
            and row["mean"] != ""
        ):
            pairs[int(row["seed"])][row["condition"]] = float(row["mean"])
    seeds = sorted(pairs)
    degree = np.array([pairs[s]["degree"] for s in seeds])
    strict = np.array([pairs[s]["strict"] for s in seeds])
    return seeds, degree, strict


def _number(value):
    return f"{value:.3f}" if value != "" else "—"


def _estimate(row):
    if not row["seeds"]:
        return "empty"
    if row["lower"] == "":
        return _number(row["mean"])
    return f"{row['mean']:.3f} [{row['lower']:.3f}, {row['upper']:.3f}]"


def report(folder, settings, rows, by_seed, summary, example):
    """Render the audit from saved measurements and the first lattice draw."""
    import matplotlib.pyplot as plt

    from .audit_plots import lattice_example, paired_auc
    from .plots import style

    style()
    seeds, degree, strict = primary_pairs(by_seed)
    fig, ax = plt.subplots(figsize=(9, 4))
    paired_auc(ax, seeds, degree, strict)
    fig.savefig(folder / "paired.png", dpi=150)
    plt.close(fig)
    fig = lattice_example(*example)
    fig.savefig(folder / "lattice.png", dpi=150)
    plt.close(fig)

    lookup = {(r["dataset"], r["condition"], r["method"], r["metric"]): r for r in summary}
    delta = lookup["campus-8", "strict-degree", "gae", "auc"]
    lines = [
        "# Can a graph autoencoder rank missing links inside a component?",
        "",
        f"Seeds × draws per graph · {len(settings['seeds'])} × {settings['repeats']} · "
        + ("**quick training**" if settings["quick"] else "full training"),
        "",
        "## Campus-8 · primary comparison",
        "",
    ]
    if seeds:
        lines.extend(
            [
                f"The original mean GAE ROC AUC was "
                f"{_number(lookup['campus-8', 'original', 'gae', 'auc']['mean'])}. "
                f"With degrees matched on retained edges it was **{degree.mean():.3f}**. "
                f"Also matching the component gave **{strict.mean():.3f}**. "
                f"The paired change was **{_estimate(delta)}**. "
                f"AUC fell on {delta['falls']} of {len(seeds)} "
                f"{'seeds' if len(seeds) > 1 else 'seed'}.",
                "",
                f"The sample SD of seed differences was {_number(delta['seed_sd'])}. "
                f"The mean within-seed SD of repeated differences was "
                f"{_number(delta['mean_repeat_sd'])}. Each graph contributes one mean.",
                "",
                "![Two GAE AUCs for each included seed](paired.png)",
                "",
                "| Seed | Degree | Degree + component | Change |",
                "| ---: | ---: | ---: | ---: |",
            ]
        )
        for s, d, b in zip(seeds, degree, strict, strict=True):
            lines.append(f"| {s} | {d:.3f} | {b:.3f} | {b - d:+.3f} |")
    else:
        lines.append("Empty comparison. No positives had a strict match.")

    lines.extend(
        [
            "",
            "## Which alternatives enter the test?",
            "",
            "Original uses the untouched test split. The three new tests share the same retained "
            "edges within a draw. Uniform draws from all eligible nonedges. Degree matches the "
            "sorted endpoint degrees. Strict also matches the observed component ID. "
            "Discarding scarce strata limits the conclusion to matchable edges.",
            "",
            "| Graph | Test | Kept / total per draw across seeds | Coverage | Cross-component "
            "negatives | Empty seeds |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for dataset in settings["datasets"]:
        for condition in CONDITIONS:
            sample = [
                r
                for r in rows
                if r["dataset"] == dataset
                and r["condition"] == condition
                and r["method"] == "gae"
            ]
            first = [r for r in sample if r["repeat"] in ("", 0)]
            kept = sum(r["retained"] for r in first)
            total = kept + sum(r["dropped"] for r in first)
            empty = sum(r["status"] == "empty" for r in first)
            q = [r["cross_fraction"] for r in sample if r["status"] == "ok"]
            cross = f"{np.mean(q):.1%}" if q else "empty"
            lines.append(
                f"| {dataset} | {condition} | {kept} / {total} | "
                f"{kept / total:.1%} | {cross} | {empty} |"
            )

    lines.extend(
        [
            "",
            "See [counts by component and degree pair](matches.csv) for every shortage. "
            "Each hidden edge costs both endpoints a contact, so both factors of "
            "`(8 − d[u]) × (8 − d[v])` are positive. This uses the known regular degree. "
            "The retained forest keeps every positive inside a component. If fraction q of "
            "negatives cross components, the component rule wins q and ties the rest, "
            "giving ROC AUC q + (1 − q)/2.",
            "",
            "## Scores",
            "",
            "Cells show the mean and 95% percentile interval from "
            f"{settings['bootstrap_draws']:,} shared bootstrap draws of seeds. "
            "A single seed has no interval. Blank SDs need more observations. "
            "ROC AUC counts ties as half wins. Average precision (AP) includes whole tied "
            "blocks. A constant score has AP 0.5 here because half the pairs are positive. "
            "AP will generally change at the lower prevalence of a broad search.",
        ]
    )
    for title, conditions in [
        ("Original test", CONDITIONS[:1]),
        ("Shared retained positives", CONDITIONS[1:]),
    ]:
        lines.extend(
            [
                "",
                f"### {title}",
                "",
                "| Graph | Test | Method | ROC AUC | AP |",
                "| --- | --- | --- | ---: | ---: |",
            ]
        )
        for dataset in settings["datasets"]:
            for condition in conditions:
                for method in settings["methods"]:
                    auc, ap = (
                        _estimate(lookup[dataset, condition, method, metric])
                        for metric in ("auc", "ap")
                    )
                    lines.append(f"| {dataset} | {condition} | {method} | {auc} | {ap} |")

    lines.extend(
        [
            "",
            "## What remains predictable?",
            "",
            "Under strict matching, mean GAE AUC was "
            f"{_estimate(lookup['campus-8', 'strict', 'gae', 'auc'])} on Campus-8 and "
            f"{_estimate(lookup['lattice', 'strict', 'gae', 'auc'])} on the ring lattice. "
            "Common neighbors alone scored "
            f"{_estimate(lookup['lattice', 'strict', 'common', 'auc'])} on the lattice.",
            "",
            "![One hidden link and matched alternatives around the ring](lattice.png)",
            "",
            f"Lattice seed {example[2]}, draw 0. We chose examples by ring distance after "
            "scoring. Nearby vertices have overlapping neighborhoods even after some witnesses "
            "disappear. Seeds relabel and resplit one lattice, while Campus seeds "
            "generate fresh graphs.",
            "",
            "The scores stayed fixed. Removing cross-component alternatives changes how "
            "often the model can win easily. This cannot reveal which rules it learned. "
            "The two baselines exploit the sampling design using observed edges. Reading "
            "hidden test labels during training or feature construction would be leakage.",
            "",
            "For broad screening, start with the original test and check realistic prevalence. "
            "Use strict matching to rank plausible alternatives inside a component. "
            "The forest rules out testing bridges. Forecasting requires timestamped histories, "
            "a training cutoff, eligible pairs at that time and later outcomes over a defined horizon.",
            "",
            "[Settings](settings.json) · [Pairs and scores](pairs.csv) · "
            "[Draws](metrics.csv) · [Seed means and differences](by_seed.csv) · "
            "[All estimates](summary.csv)",
        ]
    )
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
