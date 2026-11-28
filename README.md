# NBA-GNN reproduction

Team reproduction of [Non-backtracking Graph Neural Networks](https://arxiv.org/abs/2310.07430), based on the [authors’ code](https://github.com/seonghyun26/nba-gnn). The shared launcher currently covers Cora node classification. LRGB uses a separate environment.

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

## Cora run options

- `--variant gcn` selects the plain GCN baseline.
- `--variant nbtm` selects the released `--nbtm` implementation.
- `--profile smoke` is the default and runs two training steps.
- `--profile reference` uses the authors’ saved Cora arguments. It runs 10 repeats with 2,000 steps for `gcn` or 100 steps for `nbtm`.
- `--dry-run` prints the training arguments and exits. Preview the reference profile before launching it.

Each invocation creates a new folder under `runs/<name>/` with `run.json`, `args.yaml`, and `metrics.yaml`. Git ignores raw runs. The authors’ reference files are in `node_classification/results/`.

## Team workflow

Start from the latest `main`. Use `run/<name>` for a reproduction and `exp/<name>/<topic>` for an extension. Open a pull request into `main` with the code or settings needed to rerun the work and a small results summary.
