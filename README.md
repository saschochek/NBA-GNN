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

## Table 2 CUDA environment

Build `nba-gnn-cuda:local` using the Windows quick start, then build the LRGB image from the repo root.

```powershell
Get-Content -Raw -LiteralPath Dockerfile.lrgb.cuda | docker build -t nba-gnn-lrgb-cuda:local -
$repoPath = (Get-Location).Path
docker run --rm --gpus all --mount "type=bind,source=$repoPath,target=/repo,readonly" --workdir /repo/lrgb --entrypoint python nba-gnn-lrgb-cuda:local -B main.py --help
```

The LRGB image uses PyG 2.0.2 and TorchMetrics 0.7.2 from the authors’ environment with the CUDA-enabled PyTorch base used for Table 3.

With the staged datasets under `runs/<owner>/lrgb/datasets`, start the Table 2 Peptides-struct and PascalVOC-SP jobs with one epoch each.

```powershell
python .\scripts\run_lrgb.py --owner viktoria --dataset peptides-struct --model gcn --profile smoke
python .\scripts\run_lrgb.py --owner viktoria --dataset pascalvoc-sp --model gcn --profile smoke
```

Use `--profile full` after a successful smoke test for the three-seed benchmark. Select `--model gin` or `--model gatedgcn` for the other backbones and add `--lappe` for the positional encoding variant. The launcher saves the command, trainer outputs, and resource profile in a new run directory. The no-LapPE and LapPE PascalVOC-SP variants use separate processed caches.

## Resource profiling

For node classification, add `--measure-resources` to the launcher command. The run folder will contain `resources.json` alongside the command and training outputs. Use the same preset as the accuracy run if measuring full-job costs. The `smoke` preset uses width 32, while the reported accuracy runs use width 512.

For LRGB, put the wrapper before `main.py` inside the container. With the usual repository and writeable run-directory mounts, use this Python argument sequence and append the normal trainer options after `main.py`.

```text
python -u -B /repo/scripts/profile_resources.py --output /work/resources.json --device cuda:0 -- main.py
```

The wrapper writes the summary at exit. It records wall time, CPU-core hours, training-process peak RSS, PyTorch allocator peaks, and a device-wide memory peak sampled every second. Keep profiling runs in new directories and record the model settings, training length, and batch size. For Table 6, the Peptides-func NBA-GCN + LapPE memory benchmark uses batch size 128 and the time benchmark uses batch size 200.

## Team workflow

Start from the latest `main`. Use `run/<name>` for a reproduction and `exp/<name>/<topic>` for an extension. Open a pull request into `main` with the code or settings needed to rerun the work and a small results summary.
