# Readout ablation: the NBA gain depends on an undocumented readout choice

**Goal:** test finding 4. At the end of NBA, each node collects the states of its directed edges into one output. The paper's **Eq. 4** uses the edges **arriving** at the node (j → i). The released code uses the edges **leaving** it (i → j) ([model.py:71-75](../node_classification/model/model.py#L71-L75)). We compare both on the three WebKB datasets, plus the average of the two.

**Result: with the paper's readout, NBA-GCN loses its entire advantage over plain GCN.**

| NBA-GCN vs plain GCN (pp, 3 seeds) | Texas | Wisconsin | Cornell |
|---|---|---|---|
| Released code (`out`) | **+4.7** | **+14.6** | **+7.1** |
| Paper's Eq. 4 (`in`) | −2.6 | −0.9 | −7.4 |
| Both averaged (`both`) | −0.5 | +5.3 | 0.0 |

- `in` is worse than `out` on **every split and every seed** on all three datasets: −7.3, −15.5 and −14.5 pp (paired t p ≤ 0.001, Wilcoxon p = 0.002, the minimum possible with 10 splits).
- With `in`, NBA-GCN is **never significantly better than plain GCN**, and on Texas and Cornell it is significantly *worse*.
- So the large heterophily gains in the paper's Table 3 are produced by the code's readout, not by the model described in the paper.

---

## Setup

- NBA-GCN, 3 layers, authors' reference settings (hidden 512, lr 3e-5, dropout 0.2, LayerNorm, 100 steps), 10 fixed geom-gcn splits, seeds 0–2, CPU.
- New option `--readout {out,in,both}` in `node_classification/main.py` and `model/model.py`. `out` (default) runs the authors' code unchanged, so the `out` and plain GCN runs are reused from the seed study with the same seeds.
- Branch `exp/sascha/readout`. Commands:

```powershell
python scripts/sweep_node_classification.py --owner alexa --docker --datasets texas wisconsin cornell --models GCN --variants nbtm --layers 3 --seeds 0 1 2 --readouts in both
python scripts/readout_study.py --owner alexa
```

18 new runs, about 1 h on CPU, 0 failures.

## Test accuracy (%, mean over 10 splits)

| Dataset | Model | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|---|
| Texas | GCN (no NBA) | 62.16 | 61.89 | 62.97 | 62.34 |
| Texas | NBA-GCN, `out` (released) | 66.49 | 67.57 | 67.03 | **67.03** |
| Texas | NBA-GCN, `in` (paper Eq. 4) | 59.46 | 60.00 | 59.73 | 59.73 |
| Texas | NBA-GCN, `both` | 61.35 | 61.89 | 62.43 | 61.89 |
| Wisconsin | GCN (no NBA) | 59.22 | 58.63 | 60.59 | 59.48 |
| Wisconsin | NBA-GCN, `out` (released) | 73.33 | 75.29 | 73.53 | **74.05** |
| Wisconsin | NBA-GCN, `in` (paper Eq. 4) | 59.80 | 56.86 | 59.02 | 58.56 |
| Wisconsin | NBA-GCN, `both` | 63.92 | 65.69 | 64.71 | 64.77 |
| Cornell | GCN (no NBA) | 57.30 | 55.68 | 55.41 | 56.13 |
| Cornell | NBA-GCN, `out` (released) | 63.24 | 62.43 | 64.05 | **63.24** |
| Cornell | NBA-GCN, `in` (paper Eq. 4) | 52.70 | 46.22 | 47.30 | 48.74 |
| Cornell | NBA-GCN, `both` | 55.41 | 56.22 | 56.76 | 56.13 |

## Paired comparisons (10 splits, each averaged over the 3 seeds)

| Dataset | Comparison | Mean diff (pp) | Seeds better | Split W/L | Paired t p | Wilcoxon p |
|---|---|---|---|---|---|---|
| Texas | in − out | −7.30 | 0/3 | 0/10 | < 0.001 | 0.002 |
| Texas | both − out | −5.14 | 0/3 | 0/10 | < 0.001 | 0.002 |
| Texas | in − GCN | −2.61 | 0/3 | 1/9 | 0.006 | 0.020 |
| Texas | both − GCN | −0.45 | 1/3 | 4/6 | 0.66 | 0.72 |
| Texas | out − GCN | +4.68 | 3/3 | 8/1 | 0.013 | 0.008 |
| Wisconsin | in − out | −15.49 | 0/3 | 0/10 | < 0.001 | 0.002 |
| Wisconsin | both − out | −9.28 | 0/3 | 0/10 | < 0.001 | 0.002 |
| Wisconsin | in − GCN | −0.92 | 1/3 | 2/7 | 0.41 | 0.33 |
| Wisconsin | both − GCN | +5.29 | 3/3 | 9/1 | 0.003 | 0.006 |
| Wisconsin | out − GCN | +14.58 | 3/3 | 10/0 | < 0.001 | 0.002 |
| Cornell | in − out | −14.50 | 0/3 | 0/10 | < 0.001 | 0.002 |
| Cornell | both − out | −7.12 | 0/3 | 0/10 | < 0.001 | 0.002 |
| Cornell | in − GCN | −7.39 | 0/3 | 0/9 | < 0.001 | 0.004 |
| Cornell | both − GCN | 0.00 | 2/3 | 4/6 | 1.0 | 0.92 |
| Cornell | out − GCN | +7.12 | 3/3 | 9/0 | < 0.001 | 0.004 |

---

## Why the readout matters so much

How information flows in the released code (checked in `nbtm_processing` and `GCNModule`, which aggregates along the line-graph edges with `u_mul_e_sum`):

1. Each directed edge u → v starts with the features `[x_u, x_v]`.
2. In each layer, edge u → v collects the states of the edges arriving at u (w → u). This matches the paper's update for h_{u→v}.
3. **`in` (paper):** node i averages the edges j → i. Each of them describes the *neighbour* j and what flowed into j.
4. **`out` (code):** node i averages the edges i → v. Each of them already collected **everything that flowed into i**, and carries x_i in its first half.

So the code's readout amounts to the paper's readout **plus one extra round of aggregation centred on node i**, with i's own features weighted more strongly. Because the released code also keeps U-turns (finding 1), that extra round includes the reverse edges v → i too.

On the WebKB graphs, neighbours often belong to a different class (heterophily). There, a node's own features and its direct surroundings are the most informative signal, which `out` emphasises and `in` dilutes. This is our interpretation; we did not test it separately.

## Caveats

- **Hyperparameters were tuned by the authors for `out`.** `in` might improve with its own tuning (more steps, different learning rate). We did not tune, so the gap is an upper bound on the cost of following Eq. 4 *with the released settings*.
- Only GCN, 3 layers, the three small WebKB datasets and 3 seeds. Cora / CiteSeer / PubMed (homophilous, larger) were not run: one NBA run on Cora takes about 80 min on CPU.
- One could argue that "out" is just another valid readout. The point is that the paper does not describe it, while the gains depend on it.

## Consequences for the report

- **Finding 4 is upgraded** from "probably small" to **central**: the documented model (Eq. 4) does not reproduce the heterophily gains; the code's undocumented readout does.
- Together with finding 1 (U-turns kept) and Mykola's Exp 1, this questions **what actually causes** the Table 3 gains. Possibly it is the directed-edge line graph plus a node-centred readout, rather than non-backtracking itself.
- **Proposed extension:** tune `in` separately, run it on homophilous datasets and with SAGE/GAT, and ask the authors which readout was used for the paper's numbers.
