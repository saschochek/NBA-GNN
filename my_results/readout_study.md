# Readout ablation: how much of the NBA gain comes from the readout?

**Goal:** test finding 4. At the end of NBA, each node turns the states of its directed edges into one output. The paper's **Eq. 4** combines the edges **arriving** at node i (j → i) and the edges **leaving** it (i → j), "with different weights for incoming edges j→i and outgoing edges i→j". The released code only averages the **outgoing** edges ([model.py:71-75](../node_classification/model/model.py#L71-L75)). We compare four readouts on the three WebKB datasets.

*(Correction, Dec 9: an earlier version of this file called the incoming-only readout "the paper's Eq. 4" and concluded that the paper's readout removes the whole gain. That was wrong. Eq. 4 uses both directions with separate weights, now tested as `eq4` below.)*

**Result: with the paper's Eq. 4, NBA-GCN still beats GCN on Wisconsin and Cornell, but every gain is 3.5–4 pp smaller than with the released readout; on Texas the gain disappears.**

| NBA-GCN vs plain GCN (pp, 3 seeds) | Texas | Wisconsin | Cornell |
|---|---|---|---|
| Released code (`out`, outgoing only) | **+4.7** | **+14.6** | **+7.1** |
| Paper's Eq. 4 (`eq4`, both directions, separate weights) | +0.6 (n.s.) | **+10.8** | **+3.6** |
| Incoming only (`in`) | −2.6 | −0.9 | −7.4 |
| Plain average of both (`both`) | −0.5 | +5.3 | 0.0 |

- **`eq4` is below `out` on all three datasets** (−4.1, −3.8 and −3.5 pp; 0 of 9 seed comparisons better; paired t p ≤ 0.01).
- **With `eq4`, NBA-GCN is still significantly better than GCN** on Wisconsin (10 of 10 splits, p < 0.001) and Cornell (9 of 10 splits, p = 0.009). On Texas it is not (+0.6 pp, p = 0.51).
- **So the heterophily gain is partly real and partly the readout.** About a quarter (Wisconsin), half (Cornell) or nearly all (Texas) of the gain reported with the released code depends on the outgoing-only readout.
- Using **only** the incoming edges is clearly worse than everything else, including plain GCN. The outgoing edges carry information that the model needs.

---

## Setup

- NBA-GCN, 3 layers, authors' reference settings (hidden 512, lr 3e-5, dropout 0.2, LayerNorm, 100 steps), 10 fixed geom-gcn splits, seeds 0–2, CPU.
- New option `--readout {out,in,both,eq4}` in `node_classification/main.py` and `model/model.py`. `out` (default) runs the authors' code unchanged, so the `out` and plain GCN runs are reused from the seed study with the same seeds.
  - `in`: mean over incoming edges j → i, same output layer.
  - `both`: average of the `in` and `out` node outputs, one shared output layer.
  - `eq4`: incoming and outgoing edges are each pooled with their **own** output layer, and the two results are summed. This is our implementation of Eq. 4 (σ = sum of two linear maps after the authors' output normalisation).
- Branch `exp/sascha/readout`. Commands:

```powershell
python scripts/sweep_node_classification.py --owner alexa --docker --datasets texas wisconsin cornell --models GCN --variants nbtm --layers 3 --seeds 0 1 2 --readouts in both eq4
python scripts/readout_study.py --owner alexa
```

27 new runs (18 `in` / `both`, 9 `eq4`), about 1.5 h on CPU, 0 failures.

## Test accuracy (%, mean over 10 splits)

| Dataset | Model | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|---|
| Texas | GCN (no NBA) | 62.16 | 61.89 | 62.97 | 62.34 |
| Texas | NBA-GCN, `out` (released) | 66.49 | 67.57 | 67.03 | **67.03** |
| Texas | NBA-GCN, `eq4` (paper Eq. 4) | 64.05 | 61.35 | 63.51 | 62.97 |
| Texas | NBA-GCN, `in` | 59.46 | 60.00 | 59.73 | 59.73 |
| Texas | NBA-GCN, `both` | 61.35 | 61.89 | 62.43 | 61.89 |
| Wisconsin | GCN (no NBA) | 59.22 | 58.63 | 60.59 | 59.48 |
| Wisconsin | NBA-GCN, `out` (released) | 73.33 | 75.29 | 73.53 | **74.05** |
| Wisconsin | NBA-GCN, `eq4` (paper Eq. 4) | 68.82 | 72.35 | 69.61 | 70.26 |
| Wisconsin | NBA-GCN, `in` | 59.80 | 56.86 | 59.02 | 58.56 |
| Wisconsin | NBA-GCN, `both` | 63.92 | 65.69 | 64.71 | 64.77 |
| Cornell | GCN (no NBA) | 57.30 | 55.68 | 55.41 | 56.13 |
| Cornell | NBA-GCN, `out` (released) | 63.24 | 62.43 | 64.05 | **63.24** |
| Cornell | NBA-GCN, `eq4` (paper Eq. 4) | 58.92 | 60.81 | 59.46 | 59.73 |
| Cornell | NBA-GCN, `in` | 52.70 | 46.22 | 47.30 | 48.74 |
| Cornell | NBA-GCN, `both` | 55.41 | 56.22 | 56.76 | 56.13 |

## Paired comparisons (10 splits, each averaged over the 3 seeds)

| Dataset | Comparison | Mean diff (pp) | Seeds better | Split W/L | Paired t p | Wilcoxon p |
|---|---|---|---|---|---|---|
| Texas | eq4 − out | −4.05 | 0/3 | 1/8 | 0.010 | 0.012 |
| Texas | in − out | −7.30 | 0/3 | 0/10 | < 0.001 | 0.002 |
| Texas | both − out | −5.14 | 0/3 | 0/10 | < 0.001 | 0.002 |
| Texas | out − GCN | +4.68 | 3/3 | 8/1 | 0.013 | 0.008 |
| Texas | eq4 − GCN | +0.63 | 2/3 | 6/4 | 0.51 | 0.39 |
| Texas | in − GCN | −2.61 | 0/3 | 1/9 | 0.006 | 0.020 |
| Texas | both − GCN | −0.45 | 1/3 | 4/6 | 0.66 | 0.72 |
| Wisconsin | eq4 − out | −3.79 | 0/3 | 0/9 | 0.003 | 0.004 |
| Wisconsin | in − out | −15.49 | 0/3 | 0/10 | < 0.001 | 0.002 |
| Wisconsin | both − out | −9.28 | 0/3 | 0/10 | < 0.001 | 0.002 |
| Wisconsin | out − GCN | +14.58 | 3/3 | 10/0 | < 0.001 | 0.002 |
| Wisconsin | eq4 − GCN | +10.78 | 3/3 | 10/0 | < 0.001 | 0.002 |
| Wisconsin | in − GCN | −0.92 | 1/3 | 2/7 | 0.41 | 0.33 |
| Wisconsin | both − GCN | +5.29 | 3/3 | 9/1 | 0.003 | 0.006 |
| Cornell | eq4 − out | −3.51 | 0/3 | 2/8 | 0.004 | 0.008 |
| Cornell | in − out | −14.50 | 0/3 | 0/10 | < 0.001 | 0.002 |
| Cornell | both − out | −7.12 | 0/3 | 0/10 | < 0.001 | 0.002 |
| Cornell | out − GCN | +7.12 | 3/3 | 9/0 | < 0.001 | 0.004 |
| Cornell | eq4 − GCN | +3.60 | 3/3 | 9/1 | 0.009 | 0.020 |
| Cornell | in − GCN | −7.39 | 0/3 | 0/9 | < 0.001 | 0.004 |
| Cornell | both − GCN | 0.00 | 2/3 | 4/6 | 1.0 | 0.92 |

---

## Why the readout matters

How information flows in the released code (checked in `nbtm_processing` and `GCNModule`, which aggregates along the line-graph edges with `u_mul_e_sum`):

1. Each directed edge u → v starts with the features `[x_u, x_v]`.
2. In each layer, edge u → v collects the states of the edges arriving at u (w → u). This matches the paper's update for h_{u→v}.
3. **Incoming edges j → i** describe the *neighbour* j and what flowed into j.
4. **Outgoing edges i → v** have already collected **everything that flowed into i**, and carry x_i in their first half.

So the `out` readout amounts to an incoming-style readout **plus one extra round of aggregation centred on node i**, with i's own features weighted strongly. Because the released code also keeps U-turns (finding 1), that extra round includes the reverse edges v → i too.

On heterophilic WebKB graphs, neighbours often belong to a different class, so a node's own features and its direct surroundings are the most informative signal. Readouts that lean on the outgoing edges do best (`out` > `eq4` > `both` > `in`). In `eq4` the model can learn to weight the outgoing side, which explains why it recovers most of the gain while `both` (forced 50/50) and `in` do not. This is our interpretation; we did not test it separately.

## Caveats

- **Hyperparameters were tuned by the authors for `out`.** `eq4` adds a second output layer and might improve with its own tuning. The gaps are therefore upper bounds on the cost of following Eq. 4 *with the released settings*.
- Only GCN, 3 layers, the three small WebKB datasets and 3 seeds. Cora / CiteSeer / PubMed (homophilous, larger) were not run: one NBA run on Cora takes about 80 min on CPU.
- Our `eq4` uses a sum of two linear maps as σ. The paper does not specify σ further; other choices (e.g. concatenation plus an MLP) could behave differently.

## Consequences for the report

- **Finding 4 is significant but not fatal.** The model the paper describes (Eq. 4) still beats GCN on 2 of 3 WebKB datasets, so the heterophily claim (C1) survives in weaker form. About 3.5–4 pp of every reported WebKB gain comes from the undocumented outgoing-only readout, which on Texas is the whole gain.
- Together with finding 1 (U-turns kept) and Mykola's Exp 1, this narrows down **what causes** the Table 3 gains: part directed-edge message passing, part a node-centred readout.
- **Proposed extension:** tune `eq4` separately, run it on homophilous datasets and with SAGE/GAT, and ask the authors which readout produced the paper's numbers.
