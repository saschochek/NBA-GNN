# Seed study: is the NBA gain larger than random-initialisation noise?

**Goal:** the paper reports each result as mean ± std over the 10 fixed data splits, from **one** random seed. That ± never includes the noise from the random starting weights. Here we rerun GCN and NBA-GCN with seeds 0–4 (same 10 splits) to measure that noise, and check whether the NBA gain holds up against it.

**Status (Dec 8): partial, 14 of 24 new runs done.** The sweep stopped when the session ended.

| Dataset | GCN seeds | NBA-GCN seeds |
|---|---|---|
| Texas | 5 / 5 ✅ | 5 / 5 ✅ |
| Wisconsin | 5 / 5 ✅ | 2 / 5 |
| Cornell | 1 / 5 | 1 / 5 |

**Main results so far**

1. **Texas is reproduced after all.** With 5 seeds, NBA-GCN ranges from 66.49 % to 71.35 %, and the paper's 71.08 % lies inside that range. Our earlier single-seed run (66.49 %, seed 0) was the unluckiest of the five, so the earlier "not reproduced" verdict in `report.md` came from one seed.
2. **NBA-GCN depends much more on the seed than plain GCN.** On Texas the seed-to-seed spread is 1.91 pp for NBA-GCN and 0.43 pp for GCN, about 4–5× larger. The paper does not report this.
3. **The NBA gain survives seed noise.** On Texas it is positive for all 5 seeds (+4.1 to +8.9 pp, mean +5.7). After averaging over seeds, NBA wins on all 10 splits (paired t-test p = 0.001). On Wisconsin the gain is about +15 pp for both seeds run so far, much larger than any noise.
4. **Split noise is still the biggest source of variation** (std 4–6 pp across splits, against 0.4–1.9 pp across seeds). With 37 test nodes (Texas), one node is 2.7 pp.

---

## Setup

- Model: GCN, 3 layers, authors' reference settings (hidden 512, lr 3e-5, dropout 0.2, LayerNorm, 100 steps on WebKB), 10 fixed geom-gcn splits.
- `--seed` sets `torch.manual_seed` once at the start of `main.py`. It changes only the initial weights and dropout; the splits are identical for every seed.
- Seed 0 equals the original Table 3 runs (`main.py` default), so those runs are reused.
- CPU, Docker image `nba-gnn-cuda:local`, branch `exp/sascha/seed-study`.

Commands:

```powershell
python scripts/sweep_node_classification.py --owner alexa --docker --datasets texas wisconsin cornell --models GCN --layers 3 --seeds 0 1 2 3 4
python scripts/seed_study.py --owner alexa --out my_results/seed_study_tables.md
```

The sweep skips finished runs, so the same command resumes it.

---

## Mean test accuracy per seed (%, mean over the 10 splits)

| Dataset | Model | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Paper |
|---|---|---|---|---|---|---|---|
| Texas | GCN | 62.16 | 61.89 | 62.97 | 62.43 | 62.70 | 61.62 |
| Texas | NBA-GCN | 66.49 | 67.57 | 67.03 | **71.35** | 68.38 | 71.08 |
| Wisconsin | GCN | 59.22 | 58.63 | 60.59 | 61.37 | 60.39 | 60.59 |
| Wisconsin | NBA-GCN | 73.33 | 75.29 | – | – | – | 74.71 |
| Cornell | GCN | 57.30 | – | – | – | – | 59.46 |
| Cornell | NBA-GCN | 63.24 | – | – | – | – | 61.08 |

For comparison, Viktoria's GPU run of Texas NBA-GCN gave 69.19 %, also inside our seed range.

## Where the noise comes from

*Seed SD* = std of the five seed means. *Split SD* = std over the 10 splits (the paper's ±), averaged over seeds. *Paper inside range* = the paper's mean lies between our lowest and highest seed mean.

| Dataset | Model | Seeds | Mean (all) | Range of seed means | Seed SD | Split SD | Paper | Paper inside range |
|---|---|---|---|---|---|---|---|---|
| Texas | GCN | 5 | 62.43 | 61.89 – 62.97 | 0.43 | 4.74 | 61.62 ± 6.34 | no (0.27 pp below; well within split noise) |
| Texas | NBA-GCN | 5 | 68.16 | 66.49 – 71.35 | 1.91 | 5.94 | 71.08 ± 7.96 | **yes** |
| Wisconsin | GCN | 5 | 60.04 | 58.63 – 61.37 | 1.10 | 3.89 | 60.59 ± 4.38 | yes |
| Wisconsin | NBA-GCN | 2 | 74.31 | 73.33 – 75.29 | 1.39 | 4.31 | 74.71 ± 3.86 | yes |
| Cornell | GCN | 1 | 57.30 | – | – | 5.90 | 59.46 ± 6.62 | – |
| Cornell | NBA-GCN | 1 | 63.24 | – | – | 5.95 | 61.08 ± 6.14 | – |

## NBA gain (NBA-GCN minus GCN, seeds matched)

*Split W/L* = splits where NBA wins / loses after averaging over seeds. Paired tests over the 10 splits (seed-averaged). *Seed t p* = one-sample t-test of the per-seed gains against 0.

| Dataset | Seeds | Mean gain (pp) | Gain range over seeds | Seeds with gain > 0 | Split W/L | Paired t p | Wilcoxon p | Seed t p |
|---|---|---|---|---|---|---|---|---|
| Texas | 5 | **+5.73** | +4.05 – +8.92 | 5/5 | 10/0 | 0.001 | 0.002 | 0.003 |
| Wisconsin | 2 | +15.39 | +14.12 – +16.67 | 2/2 | 10/0 | < 0.001 | 0.002 | 0.053 (only 2 seeds) |
| Cornell | 1 | +5.95 | – | 1/1 | 9/1 | 0.026 | 0.039 | – |

The paper's Texas gain is +9.46 pp (71.08 − 61.62). Our seed-averaged gain of +5.73 pp is smaller, but its range (+4.1 to +8.9) almost reaches it. The paper's single run looks like a favourable seed for NBA-GCN.

---

## Interpretation for the report

- **Reproducibility verdict for Texas changes** from "not reproduced" to "reproduced; the paper's value is at the favourable end of the seed range".
- **A single seed is not enough for NBA-GCN on small graphs.** Its result moves by up to 4.9 pp between seeds on Texas. A likely reason is that NBA trains for only 100 steps on a much larger graph (one node per directed edge), so the starting point matters more. This is a hypothesis we have not tested.
- **The paper's claim still holds:** NBA-GCN beats GCN for every seed tested, by much more than the seed noise.
- **Recommendation for future work:** report results over several seeds as well as several splits, as recommended in reproducibility guidelines.

## To finish

Resume the sweep for the 10 missing runs (Wisconsin NBA-GCN seeds 2–4, Cornell seeds 1–4, about 40 min on CPU), then regenerate the tables:

```powershell
python scripts/sweep_node_classification.py --owner alexa --docker --datasets wisconsin cornell --models GCN --layers 3 --seeds 0 1 2 3 4
python scripts/seed_study.py --owner alexa
```
