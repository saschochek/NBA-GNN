# NBA-GNN reproduction

Team reproduction of [Non-backtracking Graph Neural Networks](https://arxiv.org/abs/2310.07430), based on the [authors’ code](https://github.com/seonghyun26/nba-gnn). The shared launcher currently covers Cora node classification. LRGB uses a separate environment.

## Quick start

Run these commands from the repo root. **Replace the owner name with yours**.

**Windows with NVIDIA CUDA** — Start Docker Desktop, then run in PowerShell:

```powershell
Get-Content -Raw -LiteralPath Dockerfile.cuda | docker build -t nba-gnn-cuda:local -
python .\scripts\run_node_classification.py --owner [your name] --variant base --device cuda:0 --docker
```

**macOS or another native Python environment** — Activate a working node-classification environment first. The macOS setup still needs verification.

```bash
python scripts/run_node_classification.py --owner [your name] --variant base --device cpu
```

## Node classification run options

`scripts/run_node_classification.py` runs one config:

- `--dataset` is one of `cora`, `citeseer`, `pubmed`, `texas`, `wisconsin`, `cornell` (default `cora`).
- `--model` is one of `GCN`, `SAGE`, `GAT` (default `GCN`).
- `--variant base` selects the plain model; `--variant nbtm` selects the released `--nbtm` implementation.
- `--num_layers` is 3, 4 or 5 (default 3).
- `--profile smoke` is the default and runs two training steps.
- `--profile reference` uses the authors’ saved arguments (hidden 512, lr 3e-5, 10 splits). Only `num_steps` differs: Cora/CiteSeer 2,000 for `base` and 100 for `nbtm`, PubMed 1,000, Texas/Wisconsin/Cornell 100.
- `--dry-run` prints the training arguments and exits.

Each invocation creates a new folder under `runs/<owner>/` with `run.json` (settings, commit, command), `resources.json` (wall time, peak memory, GPU) and the authors’ `args.yaml` and `metrics.yaml`. Git ignores raw runs. The authors’ reference files are in `node_classification/results/`.

## How to reproduce our numbers

### Table 3 (node classification)

Run the grid (datasets × GCN/SAGE/GAT × base/nbtm × 3/4/5 layers, 10 splits each). Finished configs are skipped, so the sweep can be restarted:

```bash
python scripts/sweep_node_classification.py --owner [your name] --docker --datasets texas wisconsin cornell   # CPU is fine
python scripts/sweep_node_classification.py --owner [your name] --docker --device cuda:0 --datasets cora citeseer pubmed   # needs a GPU
```

Then compare with the paper:

```bash
python scripts/compare_table3.py --owner [your name] --out table3_comparison.md
```

For each cell the script picks the layer count by validation accuracy, as `node_classification/read_results.py` does, and prints our test mean ± std, the paper value (`scripts/table3_paper.csv`), the difference, and whether it is within one paper std. It also shows the authors’ saved result and our result at the authors’ layer count: the authors did not run all of 3/4/5 for every cell, so their selection had fewer options.

The paper values were transcribed from arXiv v2. 35 of 36 match the authors’ saved files exactly; for PubMed NBA-GCN the files give std 0.41 and the paper prints 0.44.

## Team workflow

Start from the latest `main`. Use `run/<name>` for a reproduction and `exp/<name>/<topic>` for an extension. Open a pull request into `main` with the code or settings needed to rerun the work and a small results summary.
