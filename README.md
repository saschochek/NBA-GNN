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

## Experiment 1: does removing U-turns help?

The paper forbids U-turns (edge `u→v` feeds `v→w` only if `w ≠ u`), but the released code keeps them. We compare three models on Cora and Wisconsin (10 splits):

| Model | Flags |
|---|---|
| GCN | *(none)* |
| GCN + NBA (released code, keeps U-turns) | `--nbtm` |
| GCN + NBA + norm (U-turns removed) | `--nbtm --edge_mode strict --gcn_norm paper` |

Removing U-turns needs `--gcn_norm paper`: the original normalisation divides by zero on the non-backtracking graph.

**Run** (from the repo root):

```bash
python scripts/exp1_check.py      # U-turn rule on A—B—C: released 7 reversals, strict 0

export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
CORA="--dataset cora --model GCN --num_layers 3 --hidden_dim 32 --num_steps 1000 --num_runs 10 --seed 0 --device cpu"
WISC="--dataset wisconsin --model GCN --num_layers 3 --hidden_dim 512 --lr 3e-5 --dropout 0.2 --num_steps 100 --num_runs 10 --seed 0 --device cpu"
python node_classification/main.py $CORA --name exp1-gcn-1000
python node_classification/main.py $CORA --nbtm --name exp1-released-1000
python node_classification/main.py $CORA --nbtm --edge_mode strict --gcn_norm paper --name exp1-strict-papernorm-1000
python node_classification/main.py $WISC --name exp1-wisconsin-gcn
python node_classification/main.py $WISC --nbtm --name exp1-wisconsin-released
python node_classification/main.py $WISC --nbtm --edge_mode strict --gcn_norm paper --name exp1-wisconsin-strict-papernorm

python scripts/exp1_summary.py    # accuracy table + paired t-tests
```

Results go to `results2/<dataset>/<name>_01/`.

## Experiment 2: does non-backtracking keep far nodes visible?

On PascalVOC-SP we compare BA-GCN (U-turns allowed) and NBA-GCN (no U-turns) with identical random weights, without training. We measure how strongly a node's output depends on the input of a node d hops away (Jacobian norm, d = 0–10).

- **A:** sensitivity vs distance (10 layers)
- **B:** the same at depths 2, 4, 6, 8, 10
- **C:** both models given the same LapPE, to rule it out as the cause

**Run** (from `lrgb/`, with the four-graph pilot as the BA and NBA datasets):

```bash
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
COMMON="--graphs 4 --targets-per-graph 10 --seeds 0 1 2 --max-distance 10"
python scripts/sensitivity/sensitivity_expA.py $COMMON --output-dir results/sensitivity_expA
python scripts/sensitivity/sensitivity_expB_depth.py $COMMON --depths 2 4 6 8 10 --output-dir results/sensitivity_expB
python scripts/sensitivity/sensitivity_expC_lappe.py $COMMON --depths 10 --output-dir results/sensitivity_expC
python scripts/sensitivity/check_linegraphs.py    # BA vs NBA transitions: only U-turns removed
```

Results go to `lrgb/results/sensitivity_exp{A,B,C}/`.

## Experiment 3: does NBA generalize to a new dataset?

The three Experiment 1 models on **Roman-empire** ([Platonov et al., ICLR 2023](https://arxiv.org/abs/2302.11640)), a sparse, strongly heterophilous word graph not used in the paper. The loader is `--dataset roman-empire` (PyG `HeterophilousGraphDataset`, 10 fixed splits).

**Run** (from the repo root; in zsh write `${=R}` instead of `$R`):

```bash
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
R="--dataset roman-empire --model GCN --num_layers 3 --hidden_dim 512 --lr 3e-5 --dropout 0.2 --num_steps 500 --num_runs 10 --seed 0 --device cpu"
python node_classification/main.py $R --name exp1-roman-gcn-500
python node_classification/main.py $R --nbtm --name exp1-roman-released-500
python node_classification/main.py $R --nbtm --edge_mode strict --gcn_norm paper --name exp1-roman-strict-papernorm-500

python scripts/exp3_roman_summary.py    # accuracy table + paired tests
```

Results go to `results2/roman-empire/<name>_01/`.


## Team workflow

Start from the latest `main`. Use `run/<name>` for a reproduction and `exp/<name>/<topic>` for an extension. Open a pull request into `main` with the code or settings needed to rerun the work and a small results summary.
