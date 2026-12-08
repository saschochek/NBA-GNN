# Cora reference runs (GCN vs NBA-GCN, 3 layers)

**Goal:** check that the authors' code reproduces their Cora numbers before running the full Table 3 grid.

**Result:** both runs match the paper within one standard deviation. NBA-GCN beats GCN by about 1 pp, as in the paper.

| Model | Ours: test (%) | Ours: val (%) | Paper, Table 3 (%) | Difference (pp) | Within 1 paper std |
|---|---|---|---|---|---|
| GCN | 86.40 ± 1.12 | 87.54 ± 1.15 | 86.58 ± 0.60 | −0.18 | yes |
| NBA-GCN (`--nbtm`) | 87.46 ± 0.88 | 88.10 ± 1.02 | 87.22 ± 0.95 | +0.24 | yes |

Means ± std over the 10 data splits. The paper values equal the authors' saved files in `node_classification/results/cora/{GCN,nbtm_GCN}_l3_01/metrics.yaml`.

## Setup

- Code: authors' `node_classification/main.py`, unchanged, at commit `44e3235`.
- Environment: Docker image `nba-gnn-cuda:local` (torch 2.8, DGL 25.05, PyG 2.7), run on **CPU** (no NVIDIA GPU on this machine).
- Settings (the authors' saved Cora `args.yaml`): 3 layers, hidden 512, lr 3e-5, dropout 0.2, LayerNorm, 10 splits. Steps: 2000 for GCN and 100 for NBA-GCN.
- Commands:
  ```bash
  python scripts/run_node_classification.py --owner alexa --variant base --profile reference --docker
  python scripts/run_node_classification.py --owner alexa --variant nbtm --profile reference --docker
  ```
  (These runs used the launcher's earlier `--variant gcn` name, which is now `base`.)
- Raw outputs (git-ignored): `runs/alexa/cora-gcn-reference-wb5bzle1/` and `runs/alexa/cora-nbtm-reference-oxoghk5u/`.

## Per-split test accuracy (%)

| Split | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| GCN | 85.71 | 88.33 | 88.33 | 85.92 | 85.51 | 86.72 | 85.11 | 85.92 | 85.92 | 86.52 |
| NBA-GCN | 86.92 | 89.54 | 88.13 | 87.12 | 86.92 | 87.53 | 86.32 | 87.73 | 87.12 | 87.32 |

NBA-GCN is better on 9 of the 10 splits. The splits are the same for both models, so a paired test is possible later (E1).

## Cost

These runs predate the cost logging (`resources.json`). From file timestamps on CPU: about 2.5 h for GCN (2000 steps × 10 splits) and about 1.3 h for NBA-GCN (100 steps × 10 splits). Validation accuracy peaks early (the best steps logged for the first two GCN splits are 57 and 53 of 2000), so most of the GCN time is spent past the best step.

## Caveats

- Only 3 layers. Table 3 selects among 3/4/5 layers by validation accuracy, but the authors' saved Cora files also only contain 3 layers for GCN and NBA-GCN, so this comparison is like for like.
- Two smoke runs of NBA-GCN (2 steps, same seed) gave identical results on CPU (20.93 % test), so CPU runs look deterministic.
