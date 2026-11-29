# NBA-GNN reproduction

Team reproduction of [Non-backtracking Graph Neural Networks](https://arxiv.org/abs/2310.07430), based on the [authors’ code](https://github.com/seonghyun26/nba-gnn). The launcher covers three saved GCN configurations and a reconstructed GCN + LapPE baseline across all six Table 3 datasets. LRGB uses a separate environment.

## Quick start

Run these commands from the repo root. **Replace the owner name with yours**.

**Windows with NVIDIA CUDA** — Start Docker Desktop, then run in PowerShell:

```powershell
Get-Content -Raw -LiteralPath Dockerfile.cuda | docker build -t nba-gnn-cuda:local -
python .\scripts\run_node_classification.py --owner [your name] --variant gcn --device cuda:0 --docker
```

**macOS or another native Python environment** — Activate a working node-classification environment first. The macOS setup still needs verification.

```bash
python scripts/run_node_classification.py --owner [your name] --variant gcn --device cpu
```

## Table 3 run options

- `--dataset` accepts `cora` (default), `citeseer`, `pubmed`, `texas`, `wisconsin`, and `cornell`.
- `--variant gcn` selects the plain GCN baseline.
- `--variant nbtm` selects the released `--nbtm` implementation.
- `--variant nbtm --lap-pe` selects GCN + NBA + LapPE with `PE_k=5`.
- `--variant gcn --lap-pe --profile reconstructed` runs plain GCN + LapPE. It takes each dataset’s saved plain GCN settings and adds LapPE with `PE_k=5`. The checkout has no saved arguments for this Table 3 baseline.
- `--profile smoke` is the default and runs two training steps.
- `--profile reference` uses three layers, hidden width 512, and ten predefined splits with the step budgets below.
- `--dry-run` prints the training arguments and exits.

| Dataset | Plain GCN steps per split | NBA or NBA + LapPE steps per split |
| --- | ---: | ---: |
| Cora, CiteSeer | 2,000 | 100 |
| PubMed | 1,000 | 1,000 |
| Texas, Wisconsin, Cornell | 100 | 100 |

Each invocation creates a new folder under `runs/<name>/` with `run.json`, `args.yaml`, and `metrics.yaml`. Git ignores raw runs. The authors’ reference files are in `node_classification/results/`.

## Team workflow

Start from the latest `main`. Use `run/<name>` for a reproduction and `exp/<name>/<topic>` for an extension. Open a pull request into `main` with the code or settings needed to rerun the work and a small results summary.
