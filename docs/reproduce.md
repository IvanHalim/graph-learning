# Run and inspect the experiments

## Setup

Use a Python 3.12 interpreter with a virtual environment. The commands assume the working directory contains `pyproject.toml`. The tested environment uses Linux and CPU PyTorch. The constraints file records direct dependency versions. It does not lock every transitive dependency or guarantee identical floating-point behavior across machines.

### macOS and Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

For Linux CPU installations, first run

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
```

Then install the project on either platform.

```bash
python -m pip install -c constraints-py312.txt -e ".[lab,dev]"
python -m pip check
python -m jupyterlab
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c constraints-py312.txt -e ".[lab,dev]"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m jupyterlab
```

Use the virtual environment's Python for subsequent commands. If the environment is inactive, substitute `.\.venv\Scripts\python.exe` for `python` on Windows or `.venv/bin/python` on Unix.

The notebooks assume you launched JupyterLab from the project root and are using that environment's kernel. Open the numbered files under `notebooks/`. If the package cannot be imported, check `import sys` and `print(sys.executable)` inside the notebook. For just the CLI, the minimal installation is `python -m pip install -e .` after setting up PyTorch.

## Reproduce the reference

```bash
python -m graph_learning_lab run --quick
python -m graph_learning_lab run --seeds 7 19 41 --out runs/reproduction
python tools/compare_runs.py runs/reproduction
python tools/build_explorer.py --reference runs/reproduction --out runs/explorer.html
```

The quick run covers all four tasks with short training budgets, two node datasets and one seed by default. Only the full run has the data needed to rebuild the 18-case explorer. Omit `--out` on the training command for a timestamped run. Choose a fresh destination each time. To try different seeds, use `--seeds 101 103 107` and open notebook 12 with its input path changed to your new folder.

The comparison script expects the original three seeds in order. It compares identifiers and predicted classes exactly, and checks scores and parameters with absolute tolerance 0.000002 and relative tolerance 0.00001. A mismatch can reflect a different solver, package version or compute platform. Inspect the first differing row before interpreting any discrepancy. The CLI sets PyTorch to one CPU thread. For closer reproduction, set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1 before launching Python.

During v0.2 verification on Apple silicon with the pinned dependencies, the original checkout (`1c1bc60`) and v0.2 agreed locally on all 147 metrics, 3,930 predictions, 49 summary rows and 18 GCN archives. Compared with the bundled Linux reference, GIN accuracies for seeds 7, 19 and 41 were 0.70, 0.50 and 0.55 versus 0.60, 0.80 and 0.50. Two GCN arrays also exceeded tolerance (`campus-8-41` first weight and `club-7` last weight). All link metrics agreed. The original files and comparison thresholds are unchanged.

| File | Unit |
| --- | --- |
| [metrics.csv](reference/metrics.csv) | One score per task, dataset, method, metric and seed |
| [summary.csv](reference/summary.csv) | Mean and sample standard deviation over the seeds, blank deviation for one run |
| [predictions.csv](reference/predictions.csv) | Each test node, true class, winning class, winning probability and selected epoch. Diffusion has no epoch |
| [weights](reference/weights/) | Two affine weights and biases per GCN in NumPy archives |
| [comparison.png](reference/comparison.png) | Selected means and individual recommendation runs |
| [settings.txt](reference/settings.txt) | Seed order and quick mode |

### Reload a checkpoint

```python
import torch
from graph_learning_lab.data import club
from graph_learning_lab.models import load_gcn, tensor

graph = club(7)
model = load_gcn("docs/reference/weights/club-7.npz")
with torch.no_grad():
    scores = model(tensor(graph.x), tensor(graph.a)).softmax(-1)
print(scores[9])
```

These files contain inference parameters only. Use the same feature convention and node order, especially for identity features. The browser bundles the same arrays and implements the forward pass in JavaScript. The layout uses edges alone. The edit example searches all incident toggles for test nodes and selects the largest L1 change in the probability vector. The choice uses no true class values. An edited test accuracy is a sensitivity check on that one example.

## Evaluation design

### Node classification

The real-world input is Wayne W. Zachary’s karate club network, distributed by NetworkX as `karate_club_graph()`. We use the 34 zero-based node IDs, 78 unweighted edges and the club attribute. The paper is *An Information Flow Model for Conflict and Fission in Small Groups* (1977). See the [NetworkX license](NETWORKX-LICENSE.txt). All other experiment data come from the local generators.

On the club graph each seed selects three training and three validation members per class. Twenty-two remain for testing. The topology is fixed across seeds. The campus graphs have 72 nodes, three equal groups, six Gaussian attributes, and an added signal of 1.15 on the feature indexed by group. Every class contributes four training and four validation labels, leaving 48 test nodes. Only edges vary within a seed's mixing sweep. Differences can include other structural properties of the sampled graphs in addition to the chosen mixing fraction.

The node benchmark is transductive. All features and links are visible. Gradients use training labels, validation cross entropy selects an epoch, and accuracy uses test labels. Each neural baseline runs 140 epochs with width 16, Adam, learning rate 0.025 and weight decay 0.0005. The attention layer uses four first-layer heads. Mean GraphSAGE uses full neighborhoods. The MLP ignores topology. Clamped diffusion averages for 50 steps with self-loops and restores the known labels each step. Notebook 06 separately evaluates transfer on a larger graph with no target fitting.

### Link prediction

The 288 edges on Campus-6 are divided into 202 training, 43 validation and 43 test positives. A randomized spanning forest stays in training. Each partition receives equally many disjoint nonedges sampled from the complement of the full graph. Only the training edges appear in adjacency features, random walks and encoder messages.

Common neighbors, Jaccard and Adamic–Adar are fixed rules. Node2vec uses six walks per vertex, 12 positions per walk, return parameter 1, outward parameter 2, a radius-two context, 16 dimensions, four negatives and eight epochs. The graph autoencoder uses identity features, a 32-unit hidden layer, a 12-dimensional embedding and 100 epochs with validation selection. ROC AUC gives half credit to ties. Average precision groups equal scores. The balanced candidate set and forest constraint make this a missing-link experiment. It cannot measure performance on future events or unseen bridges.

### Whole graphs and recommendation

Rings have 16 vertices and 19 edges. A pair shares background chords and differs in the closing chord. Each split keeps its pairs together. The generator rejects isomorphic duplicates. Each run contains 60 training, 20 validation and 20 test graphs. GIN trains for 100 epochs with validation selection. The triangle rule is an exact structural control for this generator. A constant predictor achieves 50% by design.

Each simulated reader has eight observed articles and one hidden choice. The bipartite graph contains training interactions only. Uniformly sampled unseen alternatives may include the hidden article. Popularity uses visible counts. Both trained rankers use the same initialization and alternative sampling for 90 epochs, with zero or two propagation layers. At evaluation, remove seen items and rank all 52 remaining articles, breaking ties by ascending ID. Recall@5 counts hits and NDCG@5 discounts lower positions. The task addresses existing readers and has no timestamps.

## Link audit

The v0.2 audit is opt-in. [Notebook 13](../notebooks/13_link_prediction_shortcuts.ipynb) works through the arithmetic. [Notebook 14](../notebooks/14_matched_link_evaluation.ipynb) runs the full study independently, with editable settings. Both include saved outputs.

```bash
python -m graph_learning_lab audit-links --quick
python -m graph_learning_lab audit-links --seeds 104 114 --repeats 3 --out runs/two-seeds
python -m graph_learning_lab audit-links --out runs/v02-audit
```

The default uses seeds 101 through 120 and 20 draws per graph. Quick mode defaults to seeds 101 and 102, two draws, two skip-gram epochs and ten GAE epochs. Explicit seeds and repeat counts override their defaults. Use distinct nonnegative seeds and at least one draw. Omit `--out` for a timestamped directory under `runs/`. Existing destinations are refused. Open `report.md` inside the new directory.

### What stays fixed

Each graph has 72 nodes of degree eight. Campus-6 and Campus-8 have six and eight contacts in the same group respectively. The ring lattice connects each position to the nearest four on either side. The position of each node is given by `np.random.default_rng([seed, 927]).permutation(72)`. The scorer never sees that order, group labels, attributes or full degrees. The complete graph is used to construct the split and identify true nonedges for evaluation.

For each graph, [the audit](../src/graph_learning_lab/audit.py) calls `split_links` once. It keeps the original 202 training, 43 validation and 43 test edges and an equal number of disjoint nonedges in each split. The five [benchmark scores](../src/graph_learning_lab/study.py) use the link prediction settings above. We train node2vec and the GAE once, select the GAE by validation loss, add two [observed-graph rules](../src/graph_learning_lab/matching.py) and freeze all seven matrices. The original test uses all 43 hidden edges and its own negatives exactly once.

- **Degree shortfall** uses the public rule that everyone started with eight contacts. A held-out edge removes at least one contact from each endpoint. Observed degrees 6 and 7 give a score of `(8 − 6) × (8 − 7) = 2`. An endpoint with all eight visible gives zero. This reasoning depends on a known regular graph.
- **Same component** gives one point when the endpoints still share a path. The spanning forest keeps every original component connected, so every positive scores one. Against a fraction `q` of cross-component negatives it wins outright. It ties the remaining fraction `1 − q`, giving ROC AUC `q + (1 − q)/2`.

### Which pairs change

1. Enumerate all true nonedges with `u < v` in lexicographic order. Exclude every training and validation pair. The original test negatives remain eligible, leaving 2,023 alternatives per graph.
2. Number observed components by smallest node ID. Group test edges in original order and eligible within-component nonedges by component ID and sorted observed endpoint degrees. For each sorted key, shuffle positives then negatives without replacement, taking the smaller count from each. A key with zero capacity contributes neither. The saved nonedges form the **strict** test.
3. Use exactly the same retained positives for all three tests. Draw **uniform** negatives from the whole pool. Draw **degree** negatives in sorted degree-pair order to reproduce the retained histogram, allowing cross-component pairs. Each test is balanced and unique internally. Reuse across different tests and draws is allowed. All methods share each candidate set.

Draws use `np.random.default_rng([seed, 4589, repeat])` with zero-based repeats. Counts per stratum stay fixed even when identities change. For example, Campus-8 seed 114 has four test edges but only two eligible nonedges in component 2 at degrees (4, 5). A second stratum at (2, 3) has no match. All three comparisons therefore use 40 of 43 positives. If a graph retains none, the metrics mark those comparisons `empty` and leave estimates blank.

### Read and reconstruct the results

| File | Contents |
| --- | --- |
| `settings.json` | Seeds, draws, training budgets, random streams, bootstrap and package versions |
| `pairs.csv` | Canonical IDs, labels and all seven scores in split or draw order. The original partitions are `train`, `validation` and `original` with a blank repeat |
| `matches.csv` | Counts of positives, available strict alternatives, retained and dropped edges for each seed and positive stratum |
| `metrics.csv` | One row per graph, test, draw and method with coverage, cross-component negative fraction, status, ROC AUC and AP |
| `by_seed.csv` | Means and sample SDs across draws, including differences for each paired contrast |
| `summary.csv` | Equal-weight seed means, 95% intervals, across-seed SD, mean within-seed SD and number of negative paired differences |
| `report.md`, `paired.png`, `lattice.png` | Original and matched results, the primary comparison by seed and a lattice example selected by distance |

For example, check one AUC and AP directly from the scored pairs, then rebuild both summary tables without fitting any models.

```python
import csv
import json
from pathlib import Path

from graph_learning_lab.audit_report import summarize
from graph_learning_lab.links import ranking

folder = Path("runs/v02-audit")
settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))


def chosen(row):
    key = row["dataset"], row["seed"], row["condition"], row["repeat"]
    return key == ("campus-8", "114", "strict", "0")


with (folder / "pairs.csv").open(encoding="utf-8", newline="") as f:
    pairs = [r for r in csv.DictReader(f) if chosen(r)]
check = ranking([int(r["label"]) for r in pairs], [float(r["gae"]) for r in pairs])
with (folder / "metrics.csv").open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
saved = next(r for r in rows if chosen(r) and r["method"] == "gae")
assert all(score == float(saved[key]) for key, score in check.items())
by_seed, summary = summarize(
    rows, seed=settings["bootstrap_seed"], draws=settings["bootstrap_draws"]
)
results = {(r["dataset"], r["method"], r["condition"], r["metric"]): r for r in summary}
print(results["campus-8", "gae", "strict-degree", "auc"])
```

### Interpret the comparison

The primary contrast is Campus-8 GAE ROC AUC with both controls minus degree matching alone. We subtract within each repeat and average within seed before resampling. Each of 10,000 bootstrap draws samples the seed rows with replacement, jointly across methods and conditions. The 2.5th and 97.5th percentiles give the interval. One seed cannot support an interval. One draw cannot estimate within-seed SD.

For the full run, 74.7% of the degree-matched negatives crossed components. Strict matching reduced this to zero. Mean GAE AUC moved from 0.866 to 0.496 and average precision from 0.800 to 0.515. The mean paired AUC difference was −0.370 (95% interval −0.379 to −0.362), a fall on all 20 seeds. The mean SD of the differences **within** a seed was 0.047. The SD **across** seed means was 0.020. The latter includes graph, split, training and residual draw variation. Treating the 400 draws as independent graphs would overstate precision.

The comparison covers 839 of 860 hidden Campus-8 edges per draw. Lack of alternatives may systematically exclude some degree patterns. The untouched test covers all 860 and gives GAE AUC 0.836. For screening all pairs, use that broader design and evaluate precision at deployment prevalence. A constant score gets AP 0.5 here because half the examples are positive. For ranking plausible links within a component, use strict matching and report coverage.

Matching does not eliminate local structure. Adjacent lattice nodes start with six shared contacts, some of which often survive holdout. Common neighbors reaches 0.942 strict AUC and the GAE reaches 0.908. Lattice seeds are relabelings and splits of one design. Campus seeds generate independent graphs.

The observed rules exploit the benchmark design. Reading hidden test labels during fitting or using the complete adjacency for walks would leak information. Changing the alternatives reveals which distinctions the benchmark rewards, but cannot identify the rules a model learned. The forest also prevents a test of missing bridges. Forecasting would require timestamped observations, features restricted to a cutoff, eligible pairs at that cutoff and subsequent link outcomes over a defined horizon.

## Checks

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
python tools/check_notebooks.py --match '1[34]_*.ipynb' --write
python tools/check_notebooks.py
```

Each notebook runs in its own IPython process. Use `--match "05*.ipynb"` for a single chapter or `--write` to refresh stored outputs. The included GitHub Actions workflow runs lint, formatting, tests and notebook execution on CPU. The graph operations are intentionally dense. Use these examples for small networks where you can check every message.
