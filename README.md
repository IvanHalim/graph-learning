# Graph Learning Lab

**When do your neighbors help you make a better prediction?** Start with 34 club members and a single edit. Then train models on matched synthetic networks, predict missing links, classify whole graphs and recommend articles.

[Open the edge explorer](docs/explorer.html) · [Start notebook 01](notebooks/01_network_structure.ipynb) · [Run the benchmark](docs/reproduce.md) · [Inspect the results](docs/reference/summary.csv)

## Try one edge

Extract this project and open `docs/explorer.html` in your browser. It works offline without installing Python.

1. Keep **Karate club** and seed **7**. Node 9 starts with two contacts.
2. Click **Try example** to connect nodes 9 and 21. The model changes its prediction for node 9. Compare the probability bars with the markers showing the original scores.
3. Undo the change. Select a different node, choose **Edit edges** and tap a second node. Compare the incoming weights before and after. The GCN recomputes both layers locally with its trained parameters fixed.
4. Switch to **Campus · 0 of 8**. Now every contact starts in another group. Check where the predictions disagree with the labels.

The example deliberately picks a sensitive connection for each graph. It illustrates the model's behavior. It cannot establish what would have happened to a real club member.

## Run the lab

Use Python 3.12. In a terminal inside the extracted directory containing `pyproject.toml`, run the following on macOS or Linux. Linux users can install a smaller CPU-only PyTorch wheel first. See the [setup guide](docs/reproduce.md) for that option and Windows commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints-py312.txt -e ".[lab,dev]"
python -m graph_learning_lab run --quick
python -m jupyterlab
```

Every notebook includes its outputs and can run independently. All examples run on CPU and need no extra datasets, graph servers or GPU extensions after installation. NumPy handles matrix operations, NetworkX supplies the club graph and graph utilities, and PyTorch supplies tensors, differentiation and optimizers. The message-passing layers, sampling, losses, evaluation and training code live in [the Python package](src/graph_learning_lab/).

## Choose a question

| Notebook | Experiment |
| --- | --- |
| [01 · Network structure](notebooks/01_network_structure.ipynb) | Compare degree, betweenness, PageRank and personalized restarts on a real club. |
| [02 · Communities](notebooks/02_communities.ipynb) | Sweep a spectral cut and propagate six visible labels. |
| [03 · Random-walk embeddings](notebooks/03_node2vec.ipynb) | Trace a biased node2vec step and train skip-gram with negative sampling. |
| [04 · Link prediction](notebooks/04_link_prediction.ipynb) | Build a leakage check and compare local scores with walk embeddings. |
| [05 · Graph convolution](notebooks/05_graph_convolution.ipynb) | Rebuild a trained GCN in NumPy and reproduce the explorer's edit. |
| [06 · GraphSAGE](notebooks/06_graphsage.ipynb) | Transfer a model to a larger unseen graph and vary its mixing pattern. |
| [07 · Graph attention](notebooks/07_attention.ipynb) | Compare GAT coefficients with the effect of removing each edge. |
| [08 · Graph autoencoder](notebooks/08_autoencoder.ipynb) | Predict held-out edges, audit the loss and examine overfitting. |
| [09 · Graph isomorphism network](notebooks/09_graph_isomorphism_network.ipynb) | Learn a whole-graph readout and find a pair of graphs that GIN cannot distinguish. |
| [10 · Mixing and depth](notebooks/10_mixing_and_depth.ipynb) | Control homophily and measure the effect of repeated smoothing. |
| [11 · Recommendation](notebooks/11_recommendation.ipynb) | Compare popularity, matrix factorization and LightGCN with a held-out article. |
| [12 · Evaluation](notebooks/12_paired_evaluation.ipynb) | Reload weights, check predictions and measure differences across paired runs. |

If you know PyTorch, start with 05 and 10. For a network analysis or recommendation project, try 01–04 or 11. Notebook 12 uses the included reference files directly.

## What the experiments show

![Mean node accuracy by mixing level and article recommendation recall by model](docs/reference/comparison.png)

All values below are means over seeds 7, 19 and 41. In the campus experiments each node has eight contacts. The same seed gives identical labels, features and splits across mixing levels.

| Campus contacts | Feature-only MLP | GCN | GraphSAGE | GAT | Label propagation |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 of 8 in same group | 61.1% | 43.8% | 75.7% | 43.8% | 16.0% |
| 4 of 8 in same group | 61.1% | 54.2% | 57.6% | 47.9% | 45.8% |
| 6 of 8 in same group | 61.1% | 97.9% | 86.8% | 86.1% | 97.9% |

GraphSAGE learns separate weights for self and neighbor features. With only cross-group contacts, that distinction is useful. At six same-group contacts, simple label propagation matches the mean GCN score. These are controlled teaching examples on small graphs. The three runs provide limited evidence about other networks.

The ring experiment provides a separate check on model choice. A triangle count solves the generated task exactly by construction. GIN averages 63.3% accuracy on the same examples. Inspect the [per-run results](docs/reference/metrics.csv) and [held-out node predictions](docs/reference/predictions.csv) before interpreting an average.

## Try your own connections

```bash
graph-lab inspect examples/edges.csv --top 5
```

Replace [the sample file](examples/edges.csv) with a UTF-8 CSV whose header is `source,target`. Each row represents one undirected connection. Duplicate or reversed edges collapse. Empty IDs and self-links raise errors. The command reports PageRank and unlinked pairs scored by Adamic–Adar. The scores measure structural similarity. They do not estimate future contact probabilities. This command accepts up to 1,500 nodes and cannot represent isolated vertices. Neural experiments use the labeled datasets supplied by the project.

## Experiment files

- [Experiment guide](docs/reproduce.md) covers installation, fresh runs, evaluation boundaries, data origins and tests.
- [Reference directory](docs/reference/) contains 18 portable GCN checkpoints, raw and aggregate scores, settings, predictions and the chart.
- [Tests](tests/) cover masking, normalization, graph permutations, leakage, tie handling, recommendation and reference files.
- [Explorer builder](tools/build_explorer.py) regenerates the standalone viewer from weights and graph seeds.

The code uses dense matrices so you can inspect every step. Memory grows quadratically with the number of nodes. Keep experiments small.
