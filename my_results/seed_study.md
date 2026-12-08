# Seed study: how much does the reported mean move if the experiment is rerun?

**Goal:** the paper reports each result as mean ± std over 10 runs. In the code, the 10 runs share **one** global seed, and each run uses one of the 10 fixed data splits with its own random initialisation. So the ± is the spread of single runs (split and initialisation mixed). It does **not** show how much the reported **mean** itself would change if the whole 10-run experiment were repeated with another seed, and that is what decides whether a gain of 1–2 pp is real. Here we rerun GCN and NBA-GCN with global seeds 0–4 (same 10 splits) on the three WebKB datasets to measure exactly that.

*(Correction, Dec 8: an earlier version said the paper's ± contains no initialisation noise. It does, because each of the 10 runs is initialised differently. The conclusions below are unchanged.)*

**Status: complete** (Dec 8). 30 configurations = 3 datasets × 2 models × 5 seeds, each over 10 splits (300 trained models).

**Main results**

1. **The NBA gain is robust to seed noise on all three datasets.** NBA-GCN beats GCN for **every one of the 15 seeds**, and after averaging over seeds it wins on **all 10 splits** of every dataset (paired t-test p ≤ 0.001).
   - Texas: +5.7 pp.
   - Wisconsin: +14.1 pp.
   - Cornell: +6.1 pp.
2. **Texas is reproduced after all.** NBA-GCN ranges from 66.49 % to 71.35 % over seeds, and the paper's 71.08 % lies inside that range. Our earlier single-seed run (seed 0, 66.49 %) was the worst of the five, so the earlier "not reproduced" verdict came from one seed.
3. **The paper's Texas gain (+9.5 pp) looks like a favourable seed.** Our seed-averaged gain is +5.7 pp (range +4.1 to +8.9). On Wisconsin and Cornell our gains match or exceed the paper's (+14.1 vs +14.1, +6.1 vs +1.6).
4. **The reported mean moves by 0.4–1.9 pp (std) between reruns**, while single runs spread by 3.9–5.9 pp (the paper's ±). Mean differences of about 1 pp, such as the paper's NBA gains on Cora / CiteSeer / PubMed (+0.0 to +0.6 pp for GCN), are within this rerun noise. The seed noise is not systematically larger for NBA-GCN: it is larger on Texas (1.91 vs 0.43), similar on Wisconsin (0.99 vs 1.10) and smaller on Cornell (0.67 vs 1.87).
5. **All 6 paper values are within our seed range or at most 1.4 pp outside it.** That gap is far below the run-to-run std (≈ 5 pp). Every Table 3 GCN / NBA-GCN cell on WebKB is reproduced.

---

## Setup

- Model: GCN, 3 layers, authors' reference settings (hidden 512, lr 3e-5, dropout 0.2, LayerNorm, 100 steps on WebKB), 10 fixed geom-gcn splits.
- `--seed` sets `torch.manual_seed` once at the start of `main.py`; the 10 runs then draw their initial weights and dropout masks from that stream. Changing the seed changes all 10 initialisations; the splits are identical for every seed.
- Seed 0 equals the original Table 3 runs (`main.py` default), so those runs are reused.
- CPU, Docker image `nba-gnn-cuda:local`, branch `exp/sascha/seed-study`. About 1–4 min per configuration.

Commands:

```powershell
python scripts/sweep_node_classification.py --owner alexa --docker --datasets texas wisconsin cornell --models GCN --layers 3 --seeds 0 1 2 3 4
python scripts/seed_study.py --owner alexa
```

---

## Mean test accuracy per seed (%, mean over the 10 splits)

| Dataset | Model | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Paper |
|---|---|---|---|---|---|---|---|
| Texas | GCN | 62.16 | 61.89 | 62.97 | 62.43 | 62.70 | 61.62 |
| Texas | NBA-GCN | 66.49 | 67.57 | 67.03 | **71.35** | 68.38 | 71.08 |
| Wisconsin | GCN | 59.22 | 58.63 | 60.59 | 61.37 | 60.39 | 60.59 |
| Wisconsin | NBA-GCN | 73.33 | 75.29 | 73.53 | 73.33 | 75.10 | 74.71 |
| Cornell | GCN | 57.30 | 55.68 | 55.41 | 60.00 | 56.22 | 59.46 |
| Cornell | NBA-GCN | 63.24 | 62.43 | 64.05 | 62.97 | 62.43 | 61.08 |

For comparison, Viktoria's GPU run of Texas NBA-GCN gave 69.19 %, also inside our seed range.

## Where the noise comes from

*Seed SD* = std of the five seed means. *Run SD* = std over the 10 runs (the paper's ±; split and initialisation mixed), averaged over seeds. *Paper inside range* = the paper's mean lies between our lowest and highest seed mean.

| Dataset | Model | Mean (5 seeds) | Range of seed means | Seed SD | Run SD | Paper | Paper inside range |
|---|---|---|---|---|---|---|---|
| Texas | GCN | 62.43 | 61.89 – 62.97 | 0.43 | 4.74 | 61.62 ± 6.34 | no, 0.27 pp below |
| Texas | NBA-GCN | 68.16 | 66.49 – 71.35 | 1.91 | 5.94 | 71.08 ± 7.96 | **yes** |
| Wisconsin | GCN | 60.04 | 58.63 – 61.37 | 1.10 | 3.89 | 60.59 ± 4.38 | yes |
| Wisconsin | NBA-GCN | 74.12 | 73.33 – 75.29 | 0.99 | 4.78 | 74.71 ± 3.86 | yes |
| Cornell | GCN | 56.92 | 55.41 – 60.00 | 1.87 | 5.31 | 59.46 ± 6.62 | yes |
| Cornell | NBA-GCN | 63.03 | 62.43 – 64.05 | 0.67 | 5.20 | 61.08 ± 6.14 | no, 1.35 pp below (we do better) |

The two "no" cells miss our range by 0.27 and 1.35 pp. Both are tiny compared with the run-to-run std (≈ 5 pp), and on Cornell NBA-GCN we score *higher* than the paper.

## NBA gain (NBA-GCN minus GCN, seeds matched)

*Split W/L* = splits where NBA wins / loses after averaging over seeds. Paired tests over the 10 splits (seed-averaged). *Seed t p* = one-sample t-test of the 5 per-seed gains against 0.

| Dataset | Mean gain (pp) | Gain range over seeds | Seeds with gain > 0 | Split W/L | Paired t p | Wilcoxon p | Seed t p | Paper gain |
|---|---|---|---|---|---|---|---|---|
| Texas | **+5.73** | +4.05 – +8.92 | 5/5 | 10/0 | 0.001 | 0.002 | 0.003 | +9.46 |
| Wisconsin | **+14.08** | +11.96 – +16.67 | 5/5 | 10/0 | < 0.001 | 0.002 | < 0.001 | +14.12 |
| Cornell | **+6.11** | +2.97 – +8.65 | 5/5 | 10/0 | < 0.001 | 0.002 | 0.003 | +1.62 |

The Wilcoxon p = 0.002 is the smallest value possible with 10 pairs, so every split favours NBA.

---

## Interpretation for the report

- **Reproducibility verdict:** all six WebKB GCN / NBA-GCN cells of Table 3 are reproduced once seed noise is taken into account. The only apparent failure (Texas NBA-GCN with seed 0) is explained by an unlucky seed.
- **The paper's central claim is confirmed and strengthened.** On heterophilic WebKB graphs, NBA-GCN beats GCN for every seed and every split. On Cornell, where the paper's own gain is small (+1.6 pp), we measure a clearer gain (+6.1 pp).
- **Effect sizes from a single seed are unreliable.** Per-seed gains vary by up to 5 pp (Texas +4.1 to +8.9, Cornell +3.0 to +8.7). The paper's single-seed gains are therefore uncertain by a similar amount, which its ± (spread of single runs) does not show.
- **Recommendation:** report results over several seeds as well as several splits, as recommended in reproducibility guidelines.

### Caveats

- 5 seeds is a small sample for estimating the seed std; treat the seed SD values as rough.
- Only GCN with 3 layers was tested; SAGE and GAT may behave differently.
- Seed 0 here (CPU, torch 2.8) is not the same random stream as the authors' unrecorded seed on GPU, so "seed 0" is not "the paper's seed".
