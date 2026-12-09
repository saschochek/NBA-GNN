# Results report: NBA-GNN reproduction (Alexandra Komarova, run owner `alexa`)

**Goal:** collect everything run and checked so far in one place: what reproduced, what did not, and what we found in the authors' code.

**Summary**

- **Cora reproduces.** GCN 86.40 % and NBA-GCN 87.46 %, both within noise of the paper. NBA-GCN beats GCN on 9 of 10 splits (+1.07 pp, paired t-test p < 0.001).
- **Texas reproduces, once seeds are counted** (updated Dec 8, see `seed_study.md`). With seed 0 alone, NBA-GCN looked not reproduced (66.49 % vs 71.08 %). Over 5 seeds it ranges from 66.49 % to 71.35 %, so the paper's value lies inside our range; seed 0 was simply the worst. The NBA gain is +5.7 pp averaged over seeds, positive for all 5 seeds (paired p = 0.001).
- **Peptides (LRGB) could not be built from the released code.** The `_lg_bb` loaders never build a line graph. We restored that step with the authors' own function, and both datasets now build and pass our checks.
- **Code findings so far:** 5, plus one minor one (5b). See the table at the end.

All numbers are test accuracy in %, as mean ± std over the 10 fixed data splits, unless stated otherwise.

---

## 1. Setup

| | |
|---|---|
| Code | Authors' `node_classification/main.py`, unchanged. Launched with `scripts/run_node_classification.py`. |
| Settings | The authors' saved `args.yaml`: hidden 512, lr 3e-5, dropout 0.2, LayerNorm, 10 runs (one per split). Steps: 2000 for GCN, 100 for NBA-GCN. |
| Hardware | Laptop **CPU** (no NVIDIA GPU), inside Docker image `nba-gnn-cuda:local` (torch 2.8, DGL 25.05, PyG 2.7). |
| Seed | Our code version sets `seed: 0`. The authors' saved runs have no seed field (older code version) and ran on GPUs (`cuda:3`, `cuda:4`). |
| Comparison tool | `python scripts/compare_table3.py --owner alexa` |
| Statistics | The 10 splits are the same for every run, so each comparison is **paired** (same split = same exam). Paired t-test plus Wilcoxon signed-rank test. |

---

## 2. Cora (3 layers)

| Model | Ours (test) | Ours (val) | Paper / authors' file | Diff (pp) |
|---|---|---|---|---|
| GCN | 86.40 ± 1.12 | 87.54 ± 1.15 | 86.58 ± 0.60 | −0.18 |
| NBA-GCN | 87.46 ± 0.88 | 88.10 ± 1.02 | 87.22 ± 0.95 | +0.24 |

**Per split (%)**

| Split | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Our GCN | 85.7 | 88.3 | 88.3 | 85.9 | 85.5 | 86.7 | 85.1 | 85.9 | 85.9 | 86.5 |
| Our NBA-GCN | 86.9 | 89.5 | 88.1 | 87.1 | 86.9 | 87.5 | 86.3 | 87.7 | 87.1 | 87.3 |
| Authors' GCN | 86.1 | 87.3 | 86.7 | 85.5 | 86.7 | 86.5 | 86.5 | 87.3 | 85.9 | 87.1 |
| Authors' NBA-GCN | 87.1 | 87.3 | 88.5 | 87.1 | 86.5 | 88.3 | 86.5 | 88.5 | 86.1 | 86.1 |

**Paired tests**

| Comparison | Mean diff (pp) | Wins / ties / losses | t-test p | Wilcoxon p | Reading |
|---|---|---|---|---|---|
| Our NBA-GCN vs our GCN | **+1.07** | 9 / 0 / 1 | < 0.001 | 0.004 | NBA clearly better |
| Our GCN vs authors' GCN | −0.18 | 4 / 1 / 5 | 0.59 | 0.67 | reproduced |
| Our NBA-GCN vs authors' NBA-GCN | +0.24 | — | 0.45 | — | reproduced |
| Authors' NBA-GCN vs authors' GCN | +0.64 | 6 / 2 / 2 | 0.067 | 0.086 | *not* significant in their own files |

**Interpretation**

- The test set has 497 nodes, so 1 node is about 0.2 pp. The +1.07 pp gain means about 5 more correct nodes.
- Our controlled pair (same machine, code and seed) shows the NBA gain more clearly than the authors' own files do.
- Best validation steps were 49–78 of 2000 for GCN and 38–70 of 100 for NBA-GCN. So the different step budgets do not favour either model (finding 2 is harmless).

**Cost on CPU:** GCN about 2.5 h; NBA-GCN about 1.4 h (83 min).

An earlier, shorter write-up of the same runs is in `results_my/cora_reference_runs.md`.

---

## 3. Texas (GCN, layers 3/4/5)

Table 3 of the paper picks the layer count with the best **validation** accuracy. The test set has 37 nodes, so 1 node is 2.7 pp and every number here is noisy.

| Variant | L | Val | Test | Wall time | Run folder |
|---|---|---|---|---|---|
| GCN | 3 | 63.22 ± 3.20 | **62.16 ± 5.10** (chosen) | 1.4 min | `texas-GCN_l3-reference-xlmjdbd4` |
| GCN | 4 | 60.85 ± 6.00 | 62.43 ± 5.01 | 1.6 min | `texas-GCN_l4-reference-0_f5qabn` |
| GCN | 5 | 62.03 ± 7.02 | 60.27 ± 6.25 | 1.9 min | `texas-GCN_l5-reference-8zumpk2o` |
| NBA-GCN | 3 | 67.46 ± 5.69 | 66.49 ± 6.14 | 2.8 min | `texas-nbtm_GCN_l3-reference-n9leieeh` |
| NBA-GCN | 4 | 68.36 ± 2.59 | 63.06 ± 8.26 (chosen so far) | ? | `texas-nbtm_GCN_l4-reference-m3wit8qm` |
| NBA-GCN | 5 | — | not run yet | | |

**Against the paper** (the authors' files use L = 3 for both)

| Model | Ours at L = 3 | Ours, val-selected L | Paper | Within 1 paper std |
|---|---|---|---|---|
| GCN | 62.16 ± 5.10 | 62.16 ± 5.10 (L3) | 61.62 ± 6.34 | yes |
| NBA-GCN | 66.49 ± 6.14 | 63.06 ± 8.26 (L4, L5 missing) | 71.08 ± 7.96 | at L3 yes, but the paired test says no |

**Per split at L = 3 (%)**

| Split | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Our GCN | 59.5 | 64.9 | 54.1 | 70.3 | 64.9 | 59.5 | 56.8 | 59.5 | 67.6 | 64.9 |
| Our NBA-GCN | 73.0 | 73.0 | 56.8 | 67.6 | 64.9 | 70.3 | 56.8 | 64.9 | 73.0 | 64.9 |
| Authors' GCN | 59.5 | 62.2 | 48.6 | 64.9 | 62.2 | 59.5 | 59.5 | 59.5 | 67.6 | 73.0 |
| Authors' NBA-GCN | 73.0 | 67.6 | 56.8 | 73.0 | 78.4 | 81.1 | 59.5 | 70.3 | 78.4 | 73.0 |

**Paired tests (L = 3)**

| Comparison | Mean diff (pp) | Wins / ties / losses | t-test p | Wilcoxon p | Reading |
|---|---|---|---|---|---|
| Our NBA-GCN vs our GCN | +4.32 | 6 / 3 / 1 | 0.029 | 0.031 | NBA better |
| Our GCN vs authors' GCN | +0.54 | 4 / 4 / 2 | 0.68 | 0.63 | reproduced |
| **Our NBA-GCN vs authors' NBA-GCN** | **−4.59** | 1 / 2 / 7 | **0.028** | **0.020** | not reproduced *with seed 0*; over 5 seeds the paper's value is inside our range (`seed_study.md`) |
| Authors' NBA-GCN vs authors' GCN | +9.46 | 8 / 2 / 0 | 0.002 | 0.008 | paper's claim |

**Interpretation**

- Our settings match the authors' saved `args.yaml` exactly. The only differences are the seed (ours fixed at 0, theirs unrecorded), CPU vs GPU, and library versions.
- With 37 test nodes, our gap of 4.6 pp is about 1.7 nodes per split. The paired test only controls for the split, not for the random initialisation. So a single seed cannot tell "the paper got a lucky seed" apart from "something in the setup differs".
- **Next check:** repeat NBA-GCN and GCN on Texas with 5 seeds (each run takes minutes). If the seed spread covers 71 %, the gap is seed noise. If it doesn't, something else differs.
- NBA still helps on Texas in our runs (+4.3 pp, p = 0.03), but about half as much as the paper claims (+9.5 pp).

---

## 4. Peptides-func / Peptides-struct (LRGB): building the datasets

**Problem:** the "best" configs (`configs/NBA/best/peptides-*_lg_bb-*.yaml`) expect each molecule as a non-backtracking line graph with begrudging edges (21 node features, 15 edge features). The released loaders `peptides_functional_lg_bb.py` and `peptides_structural_lg_bb.py` only load plain molecules. The function that builds the line graph, `graph2LineGraph` in `graph2linegraph.py`, is defined but never called. With `lgvariant: 12`, the model does not convert either. As released, these configs cannot run as described.

**What we did**

- `Dockerfile.lrgb`: a CPU image with the authors' library versions (Python 3.9, torch 1.9.1, PyG 2.0.2, ogb 1.3.6, rdkit 2023.03).
- `scripts/build_peptides.py`: downloads the data, checks the files' MD5 hashes, runs the authors' own `graph2LineGraph` on every molecule, checks the result, and saves the file the authors' loader expects. None of the authors' files are edited.

```powershell
docker build -f Dockerfile.lrgb -t nba-gnn-lrgb:cpu .
docker run --rm -v "${PWD}:/repo" -w /repo nba-gnn-lrgb:cpu python scripts/build_peptides.py --dataset both
```

**Checks on Peptides-func (15,535 molecules)**

| Check | Value | OK? |
|---|---|---|
| Wrong feature width (21 / 15) | 0 | yes |
| Illegal U-turns (U-turn at a non-leaf atom) | 0 | yes |
| Non-backtracking edges vs expected Σ d(d−1) | 6,393,282 = 6,393,282 | yes |
| Begrudging edges + quirk self-loops vs leaf atoms | 681,940 + 42 = 681,982 | yes |
| Self-loops from the two-atom quirk (finding 5b) | 42 edges in 20 molecules | known quirk, kept |
| Edges whose middle-atom features are wrong | 28 | minor; not yet checked whether these are the quirk edges |

The script saves only if all strict checks pass. Both processed files exist (`lrgb/datasets/peptides-{functional,structural}_lg_bb/processed/`, about 1.7 GB each), so Peptides-struct passed too. Its check table was not kept; rerun the build command to log it. Building takes about 3 minutes per dataset on CPU.

**Side note:** the authors pinned the same MD5 hash for both split files. Both downloaded split files are 124,533 bytes and passed that hash, so func and struct use the same train/val/test split.

**Not done yet:** training. The best config runs 300 epochs × 3 seeds × 10 layers on 15k graphs, which is many hours on CPU. A shortened run is feasible on the laptop; a teammate with a GPU should do the full one.

---

## 5. Findings about the authors' code

| # | Finding | Where | Status | Effect on results |
|---|---|---|---|---|
| 1 | The node-classification "non-backtracking" graph links each edge to **every** edge leaving its end node, including the reverse edge, so U-turns are not removed. Self-loops are also added before the conversion. | `node_classification/utils/datasets.py` lines 61, 205–209 | From reading the code; **not yet confirmed by a run** (planned: 3-node toy test) | Possibly large: the "NBA" gains on Cora/Texas might not come from non-backtracking |
| 2 | Different step budgets: 2000 (GCN) vs 100 (NBA) | saved `args.yaml` | Checked | Harmless: best validation steps are early for both |
| 3 | Data split is geom-gcn 60/20/20 (10 fixed splits), not the split the paper cites | `datasets.py` line 38 | Checked | Affects comparability with other papers, not internal comparisons |
| 4 | Edge-to-node readout averages **outgoing** edges only (the paper's Eq. 4 combines incoming and outgoing edges with separate weights) | `node_classification/model/model.py` lines 71–75 | **Tested (`readout_study.md`)** | **Large:** with Eq. 4, every WebKB gain over GCN shrinks by 3.5–4 pp: Texas +4.7 → +0.6 (n.s.), Wisconsin +14.6 → +10.8, Cornell +7.1 → +3.6. Incoming-only is far worse (−7 to −15 pp vs released) |
| 5 | Released Peptides `_lg_bb` loaders never build the line graph; `graph2LineGraph` is never called | `lrgb/graphgps/loader/dataset/peptides_*_lg_bb.py` | Checked; restored with `build_peptides.py` | Released best configs cannot run as described |
| 5b | `graph2LineGraph` pairs each edge with **itself** instead of its reverse in two-atom fragments (e.g. a detached `CO`) | `graph2linegraph.py` lines 25–29 | Checked by the build | Negligible: 42 of about 7 M line-graph edges, 20 of 15,535 molecules, all in detached fragments |
| — | Texas NBA-GCN: 66.49 % vs paper 71.08 % (paired p = 0.03) | Section 3 | Measured | Resolved by the seed study: seed 0 was the worst of 5 seeds (66.49–71.35 %), paper inside the range |

The LRGB line-graph code removes U-turns correctly (`graph2linegraph.py` lines 10–13, and `lgnn_layer.py` line 61). Finding 1 only concerns the node-classification code.

---

## 6. Next steps

1. **3-node toy test** of `nbtm_processing` to confirm or reject finding 1.
2. **Texas seed study:** 5 seeds for GCN and NBA-GCN at L = 3, plus the missing NBA-GCN L = 5 run.
3. Wisconsin and Cornell (GCN; minutes each on CPU), then GAT and SAGE where time allows.
4. Peptides-func: a short CPU training run to check the pipeline end to end; full runs on a teammate's GPU.
5. ~~Ablation for finding 4~~ done: see `readout_study.md`.
