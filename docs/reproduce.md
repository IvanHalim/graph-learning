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

## Checks

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
python tools/check_notebooks.py
```

Each notebook runs in its own IPython process. Use `--match "05*.ipynb"` for a single chapter or `--write` to refresh stored outputs. The included GitHub Actions workflow runs lint, formatting, tests and notebook execution on CPU. The graph operations are intentionally dense. Use these examples for small networks where you can check every message.
