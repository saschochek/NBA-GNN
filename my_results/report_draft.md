# [Re] Non-backtracking Graph Neural Networks

*Reproducibility report — Graph Deep Learning, USI, SA 2026*
*Mykola Honcharov, Alexandra Komarova, Viktoria Tilevska*

> **Draft status (Dec 8).** All numbers come from runs in the repository. Items marked **[TODO]** need input from the named teammate. Move the text into the iCorsi template; the target is 8 pages without references and appendix.

---

## Reproducibility summary

**Scope.** We study *Non-backtracking Graph Neural Networks* (Park et al., TMLR 2024). The paper proposes NBA-GNN, which passes messages along directed edges and forbids a message from returning to the node it came from. We test five claims:
- (C1) NBA improves standard GNNs on node classification, especially on heterophilic graphs (paper Table 3).
- (C2) NBA improves GNNs on the Long-Range Graph Benchmark (paper Tables 1–2).
- (C3) NBA reduces over-squashing (Prop. 3).
- (C4) The gain comes from non-backtracking itself rather than from updating edge features (paper Sec. 5.3, Table 4).
- (C5) "Begrudging" backtracking at degree-one nodes helps (paper Sec. 3).

**Methodology.** We used the authors' public code and their saved settings, on a CPU laptop, a CUDA GPU and an Apple MPS machine. We fixed the parts of the code that could not run as released. Every node-classification comparison is paired over the same 10 data splits. Beyond re-running, we ran four experiments:
- a seed study (30 configurations);
- a readout ablation;
- a comparison of the released code with a strictly non-backtracking implementation;
- depth and leaf-rule ablations;

plus a sensitivity (Jacobian) analysis of over-squashing.

**Results.**
- **C1 reproduces with the released code.** Plain-GNN baselines match the paper, several of them to two decimals on GPU. NBA-GCN beats GCN on all three heterophilic datasets for every seed and split we tried.
- **The mechanism behind C1 is only partly supported.** The released node-classification code keeps the U-turns that NBA is meant to remove. It also reads node outputs only from *outgoing* edges, while the paper's Eq. 4 combines incoming and outgoing edges. With our implementation of Eq. 4, NBA-GCN still beats GCN on Wisconsin (+10.8 pp) and Cornell (+3.6 pp), but every gain shrinks by 3.5–4 pp, and on Texas it disappears. C4 is therefore not supported by the released node-classification code.
- **C2 reproduces for Peptides-func with GCN.** GIN reproduces 3–4 pp lower. Peptides-struct and PascalVOC-SP were not run.
- C3: **[TODO Mykola]**.
- **C5 shows no measurable effect** in node classification.

**What was easy.** The code is public, and the authors saved their arguments and per-split results for node classification, so results could be compared split by split.

**What was difficult.**
- The released LRGB loaders never build the line graphs their configurations expect.
- The paper and the code disagree on data splits, epochs, seeds, the readout and the non-backtracking rule.
- LRGB training is costly: 300 epochs × 3 seeds per configuration.

**Communication with the authors.** **[TODO: none / state if any.]**

---

## 1 Introduction

In a message-passing GNN, every node repeatedly collects messages from its neighbours. Because messages flow in both directions along an edge, information sent from node *i* to *j* comes straight back to *i* in the next layer. This is called **backtracking**. Park et al. argue that these redundant walks waste each node's limited capacity and make **over-squashing** worse: information from distant nodes gets compressed into fixed-size vectors and lost. Their fix, the **non-backtracking GNN (NBA-GNN)**, keeps one hidden state per *directed* edge and forbids a message on edge *j*→*i* from being sent straight back along *i*→*j*.

The paper supports this with theory (larger sensitivity bounds; recovery of stochastic block models in sparse regimes) and with experiments on long-range graph tasks (LRGB) and node classification. It also reports that the gains are largest on heterophilic graphs, where neighbouring nodes tend to have different labels.

We reproduce the main tables and then ask *why* NBA helps. Our contributions:
1. A reproduction of the node-classification and LRGB results, including restoring the LRGB dataset construction that is missing from the released code.
2. A seed study showing how much reported means move when an experiment is rerun.
3. Three implementation findings that matter for the paper's explanation: U-turns kept, an undocumented readout, and broken LRGB loaders.
4. Ablations isolating the effect of non-backtracking, the readout, depth and the leaf rule.

## 2 Method

**Update rule.** NBA-GNN stores a hidden state h_{j→i} for each directed edge (each undirected edge gives two). At layer *t*, the state of edge j→i is updated from the edges arriving at *j*, **except the reverse edge i→j** (paper Eq. 3):

h^{(t+1)}_{j→i} = φ^{(t)}( h^{(t)}_{j→i}, { ψ^{(t)}( h^{(t)}_{k→j}, h^{(t)}_{j→i} ) : k ∈ N(j) \ {i} } ).

**Readout (Eq. 4).** After *T* layers, a node representation is formed from **both** its incoming and outgoing edges, "where σ is a non-linear aggregation function with different weights for incoming edges j→i and outgoing edges i→j":

h_i = σ( ρ{ h_{j→i} : j ∈ N(i) }, ρ{ h_{i→j} : j ∈ N(i) } ).

**Begrudging backtracking.** A degree-one node has no edge to continue along except back. For such nodes, the U-turn is allowed.

**Implementation.** Equivalently, NBA builds the **line graph** of the directed graph: one node per directed edge, and an edge from j→i to i→k whenever k ≠ j. Any standard GNN (GCN, GraphSAGE, GAT, GIN, GatedGCN) then runs on this graph. For a graph with |E| undirected edges, this means 2|E| line-graph nodes and about (d_avg − 1)·2|E| line-graph edges.

**Theory.** Prop. 3 bounds the sensitivity ∂h_j / ∂x_i between nodes at distance T. On d-regular graphs it decays as O(d^{−T}) for NBA versus O((d+1)^{−T}) for standard message passing. For d = 3 and T = 5, that is 1/243 vs 1/1024, about 4× larger for NBA. Props. 4–5 concern node classification and graph distinguishability on sparse SBMs. We do not test them.

> **Figure 1 [TODO draw]:** path A–B–C, its four directed edges, and the line graph with U-turns (backtracking) and without (non-backtracking).

## 3 Claims and verdicts

| Claim | Paper | Our verdict |
|---|---|---|
| C1. NBA improves GCN / SAGE / GAT on node classification, especially heterophilic | Table 3 | **Reproduced with the released code** (Sec. 5.1, 6.1) |
| C2. NBA improves GNNs on LRGB | Tables 1–2 | **Partly**: Peptides-func reproduced for GCN, GIN lower; Peptides-struct and PascalVOC-SP not run (Sec. 5.2) |
| C3. NBA reduces over-squashing | Prop. 3, Fig. 4 | **[TODO Mykola]** (Sec. 6.4) |
| C4. Gains come from non-backtracking, not from edge-feature updates | Sec. 5.3, Table 4 | **Not supported by the node-classification code**: it keeps U-turns, and the gain depends on an undocumented readout (Sec. 6.2, 6.3) |
| C5. Begrudging backtracking helps | Sec. 3, Fig. 4c | **No measurable effect** on node classification (Sec. 6.5) |
| Props. 4–5 (SBMs) | Sec. 4 | Not tested |

## 4 Experimental setup

**Code.** We used the authors' repository (verified identical to upstream). Our changes are launchers, resource logging, a dataset-building script for LRGB, and opt-in flags for the ablations (`--seed`, `--readout`, `--edge_mode`). The defaults reproduce the released behaviour exactly.

**Node classification** (DGL). Six datasets: Cora, CiteSeer, PubMed, Texas, Wisconsin, Cornell.
- **Splits:** 10 fixed geom-gcn splits (60/20/20); one run per split.
- **Settings:** the authors' saved arguments: hidden 512, lr 3·10⁻⁵ (AdamW), dropout 0.2, LayerNorm.
- **Steps:** 2000 (GCN) or 100 (NBA) on Cora/CiteSeer, 1000 on PubMed, 100 on WebKB.
- **Layers and evaluation:** 3, 4 or 5 layers, chosen by validation accuracy. Test accuracy is taken at the best validation step.

**LRGB** (GraphGPS / PyG 2.0.2). The authors' "best" configurations, 300 epochs, seeds 0–2, Peptides-func.

**Hardware.** CPU laptop (Docker, torch 2.8 / DGL 25.05), NVIDIA GPU (CUDA), Apple MPS. Costs:
- WebKB: 1–4 min per 10-run configuration on CPU.
- Cora NBA-GCN: about 80 min on CPU.
- Peptides-func: **[TODO Viktoria: hours per seed on GPU]**.

**Statistics.** Runs with the same index use the same split, so we compare models **paired by split**, with a paired t-test and a Wilcoxon signed-rank test. With 10 pairs, Wilcoxon p = 0.002 is the minimum and means every split favours one side.

## 5 Reproduction results

### 5.1 Node classification (paper Table 3)

**Table A.** GCN and NBA-GCN test accuracy (%). Paper vs our CPU runs (A, seed 0, 3 layers) vs our GPU runs (V).

| | Cora | CiteSeer | PubMed | Texas | Wisconsin | Cornell |
|---|---|---|---|---|---|---|
| GCN, paper | 86.58 | 75.32 | 88.25 | 61.62 | 60.59 | 59.46 |
| GCN, ours CPU | 86.40 | – | – | 62.16 | 59.22 | 57.30 |
| GCN, ours GPU | 86.40 | 75.01 | 88.26 | **61.62** | **60.59** | **59.46** |
| NBA-GCN, paper | 87.22 | 75.85 | 88.26 | 71.08 | 74.71 | 61.08 |
| NBA-GCN, ours CPU | 87.46 | – | – | 66.49 | 73.33 | 63.24 |
| NBA-GCN, ours GPU | 87.08 | 75.81 | 88.21 | 69.19 | 74.12 | 61.89 |

- Every value is within one paper std (std 0.4–8 pp).
- On GPU, the plain-GCN numbers on all three WebKB datasets match the paper **to two decimals**, and so do several SAGE/GAT baselines and LapPE variants. So the authors' environment is essentially recovered. NBA numbers vary more (Sec. 6.1).
- Over the full WebKB grid (GCN/SAGE/GAT × base/NBA, layers chosen by validation), **19 of 20 CPU cells lie within one paper std**. The exception is Cornell GCN, where validation picked 4 layers; at the authors' 3 layers it is within range.
- CiteSeer/PubMed (CPU) and Cora/CiteSeer/PubMed with SAGE/GAT were not run, for compute reasons.

**Effect sizes.**
- On the citation graphs, the paper's NBA gains are small (+0.0 to +0.6 pp for GCN). In the authors' own result files, the Cora gain is **not significant** (paired p = 0.067).
- On the heterophilic graphs, the gains are large: +4.7 to +14.6 pp in our runs.

### 5.2 Long-Range Graph Benchmark (paper Table 1)

**Table B.** Peptides-func test AP, mean of seeds 0–2 (V, GPU).

| Backbone | NBA, paper | NBA, ours | NBA+LapPE, paper | NBA+LapPE, ours |
|---|---|---|---|---|
| GCN | 0.6951 | 0.6962 | 0.7206 | 0.7170 |
| GIN | 0.6961 | 0.6613 | 0.7071 | 0.6632 |
| GatedGCN | 0.6429 | 0.6718 | 0.6982 | 0.6850 |

- NBA-GCN reproduces (−0.4 to +0.1 pp).
- NBA-GIN is 3.5–4.4 pp lower than reported. NBA-GatedGCN is 2.9 pp higher without LapPE and 1.3 pp lower with it.
- **[TODO Viktoria: check config / GINE vs GIN naming; run-to-run std.]**
- **Dataset construction had to be restored.** The released loaders for the "best" configurations (`peptides_*_lg_bb.py`) load plain molecules and never build the line graph. The helper that does (`graph2LineGraph`) is defined but never called, so the configurations cannot run as released (finding 5). We restored the step with the authors' own helper and verified every molecule:
  - correct feature widths;
  - no U-turns except at leaves;
  - Σ d(d−1) non-backtracking edges;
  - one begrudging edge per leaf.

  The helper mis-pairs edges in detached two-atom fragments (e.g. a methanol counter-ion), turning their U-turns into self-loops. This affects 20 of 15,535 molecules (finding 5b, negligible).
- **Not run:** Peptides-struct and PascalVOC-SP. Code is ready for both; each configuration needs 3 × 300 epochs, which did not fit our GPU time.

## 6 Beyond reproduction

### 6.1 Seed study: how much does a reported mean move?

Each reported number is the mean of 10 runs drawn from **one** global seed. We reran GCN and NBA-GCN (3 layers) on WebKB with seeds 0–4, keeping the same 10 splits: 30 configurations, 300 trained models.

**Table C.** Mean of the 10-run means over 5 seeds (%), and the NBA gain with seeds matched.

| | GCN | NBA-GCN | Range of NBA-GCN means | Gain (range over seeds) | Seeds / splits favouring NBA | Paper gain |
|---|---|---|---|---|---|---|
| Texas | 62.43 | 68.16 | 66.49 – 71.35 | +5.7 (+4.1 … +8.9) | 5/5, 10/10 (p = 0.001) | +9.5 |
| Wisconsin | 60.04 | 74.12 | 73.33 – 75.29 | +14.1 (+12.0 … +16.7) | 5/5, 10/10 (p < 0.001) | +14.1 |
| Cornell | 56.92 | 63.03 | 62.43 – 64.05 | +6.1 (+3.0 … +8.7) | 5/5, 10/10 (p < 0.001) | +1.6 |

- The reported mean moves by **0.4–1.9 pp (std) between reruns**, while single runs spread by 4–6 pp (the paper's ±).
- Our single Texas run (66.49 %) had looked like a failure to reproduce. It was simply the lowest of five seeds, and the paper's 71.08 % lies inside our range.
- With the released code, the NBA gain on heterophilic graphs is real and robust. Single-seed effect sizes are uncertain by several points, though, and citation-graph gains of < 1 pp are within rerun noise.

> **Figure 2 [TODO]:** per-seed means (dots) for GCN and NBA-GCN per dataset, paper value marked.

### 6.2 Does the released code remove U-turns? (finding 1, Exp. 1)

- The node-classification code builds its line graph in `nbtm_processing`. It links edge j→i to **every** edge leaving *i*, including i→j. It also adds a self-loop to every node first.
- On the toy path A–B–C, the released graph contains **7 reversals**; a strict non-backtracking graph contains **0** (`scripts/exp1_check.py`).
- So the node-classification results in Table 3 are produced by a *backtracking* edge model. By contrast, the LRGB line graph does exclude U-turns correctly.
- We implemented a strict mode (`--edge_mode strict`). It needs the paper's degree normalisation, because the original one divides by zero on the strict graph.

**[TODO Mykola]:** Cora and Wisconsin accuracy for GCN, released NBA and strict NBA (10 splits, seed 0), with paired tests, plus one sentence on whether strict ≈ released.

### 6.3 Part of the gain comes from the readout (finding 4)

The released code forms node *i*'s output by **averaging the outgoing edges i→j only** (`model.py`). The paper's Eq. 4 combines incoming and outgoing edges with separate weights. We added four readouts:
- `out`: the released code;
- `in`: incoming only;
- `both`: plain average of in and out;
- `eq4`: incoming and outgoing pooled separately, each with its own output layer, then summed (our implementation of Eq. 4).

We compared them on WebKB with seeds 0–2, using the authors' settings.

**Table D.** NBA-GCN minus GCN (pp), seeds matched; n.s. = not significant (paired t-test over splits).

| Readout | Texas | Wisconsin | Cornell |
|---|---|---|---|
| `out` (released) | **+4.7** | **+14.6** | **+7.1** |
| `eq4` (paper) | +0.6 (n.s.) | **+10.8** | **+3.6** |
| `in` | −2.6 | −0.9 (n.s.) | −7.4 |
| `both` | −0.5 (n.s.) | +5.3 | 0.0 (n.s.) |

- `eq4` is below `out` on all three datasets (−4.1, −3.8, −3.5 pp; every seed; p ≤ 0.01). It still beats GCN significantly on Wisconsin (10/10 splits, p < 0.001) and Cornell (9/10, p = 0.009), but not on Texas (p = 0.51).
- `in` and `both` are worse than `out` on **every split and every seed** of all three datasets (−5 to −15 pp, p < 0.001).

**Why.** In the released code, edge i→j is updated from the edges arriving at *i*. So the outgoing edges of *i* already contain everything that flowed into *i*, plus *i*'s own features. The `out` readout therefore adds **one more aggregation step centred on node *i***, which also includes the reverse edges because of finding 1. On heterophilic graphs, a node's own features are the most informative signal. Readouts lean on the outgoing side in the order `out` > `eq4` (learned weights) > `both` (fixed 50/50) > `in`, and accuracy follows the same order.

**Caveat.** The settings were tuned by the authors for `out`; we did not re-tune the other readouts. Our σ in Eq. 4 is a sum of two linear maps; the paper does not specify it further.

### 6.4 Over-squashing sensitivity (Exp. 2)

On PascalVOC-SP we compared BA-GCN (U-turns allowed) and NBA-GCN (no U-turns) with **identical random weights** and no training. We measured ‖∂h_i / ∂x_j‖ as a function of the hop distance between j and i (0–10), at depths 2–10, and with both models given the same LapPE to rule it out. We also verified that the two line graphs differ only by the U-turn transitions.

**[TODO Mykola]:** result in 2–3 sentences, and **Figure 3** (sensitivity vs distance, BA vs NBA).

### 6.5 Depth and the leaf rule

**Depth.** Strict vs U-turn-allowed edge-GraphSAGE at 2, 4 and 8 layers, with matched initial weights (V).
- Cornell: the strict advantage is +1.1, +0.3 and +4.3 pp at 2, 4 and 8 layers.
- Wisconsin: +0.8, −0.4 and +2.2 pp.
- At depth 8, strict wins on 7 of 10 splits on both datasets.

This matches the over-squashing argument: forbidding U-turns starts to pay off only when the network is deep.

**Leaf rule** (begrudging backtracking). Strict vs strict + leaf U-turns, 4 layers:
- Cornell +0.3 ± 2.0, Wisconsin −1.4 ± 2.9, Texas +0.5 ± 2.8, Cora −0.2 ± 0.6 pp.

No measurable effect.

## 7 Discussion

**Summary.** With the released code, NBA-GNN's headline node-classification results reproduce, and the heterophily gains survive seed noise. But the code that produces them is not the model the paper describes:
- it keeps U-turns (finding 1);
- it uses an outgoing-only readout that, with the authors' settings, adds 3.5–4 pp to every WebKB gain: about a quarter of the gain on Wisconsin, half on Cornell and all of it on Texas (finding 4).

With the readout the paper describes, NBA-GCN still beats GCN on Wisconsin and Cornell, so the heterophily claim survives in a weaker form. The paper's own control (Table 4, "the performance improvement truly comes from non-backtracking rather than updating edge features") is however not supported by the node-classification code. Our strict-vs-allowed depth experiment does show a benefit of removing U-turns in deep networks, and **[TODO Exp. 1 / Exp. 2]**. The mechanism may be real, but it is not the only thing driving the Table 3 numbers at the depths used there.

**Paper vs code: all findings.**

| # | Paper | Code | Effect |
|---|---|---|---|
| 1 | No U-turns (Eq. 3) | Node classification keeps U-turns and adds self-loops | Central (6.2) |
| 2 | 1000 epochs on citation graphs | Saved args: 2000 steps (GCN) / 100 (NBA) on Cora | Harmless: best validation step is early (≤ 86) |
| 3 | Yang et al. (2016) splits for citation graphs; "10 different seed runs" | 10 fixed geom-gcn 60/20/20 splits under one global seed | Comparability with other papers; ± is not seed variance (6.1) |
| 4 | Eq. 4: incoming and outgoing edges, separate weights | Outgoing edges only | Large: +3.5–4 pp of every WebKB gain (6.3) |
| 5 | LRGB "best" configs on line graphs | `_lg_bb` loaders never build the line graph | Configs cannot run as released; restored |
| 5b | Begrudging U-turn at leaves | Self-loop instead in two-atom fragments | Negligible |

**What was easy / difficult.**
- *Easy:* the saved per-split results made exact comparisons possible.
- *Difficult:*
  - two incompatible software stacks (DGL for node classification, an old PyG/GraphGPS for LRGB);
  - CPU-only machines (Cora NBA ≈ 80 min per configuration);
  - no recorded seeds;
  - LRGB loaders that do not work as released.

## 8 Proposed extensions

1. **Re-run Table 3 with the model the paper describes:** strict non-backtracking and Eq. 4 readout, with re-tuned learning rate and steps. This separates the effect of non-backtracking from the node-centred readout.
2. **Report seed variance as well as split variance.** Our 5-seed protocol is cheap on small graphs and changes the conclusions about Texas.
3. **Test the SBM claims (Props. 4–5) empirically** on synthetic graphs with controlled sparsity, comparing NBA with spectral non-backtracking methods.
4. **Scalability.** The line graph has 2|E| nodes (Cora: 2.7k nodes → about 13k line-graph nodes, a 150 MB cache). Sampled or sparse non-backtracking operators would allow larger graphs.
5. **Combine with rewiring or transformers.** Non-backtracking is orthogonal to graph rewiring and to global attention; the paper only combines it with LapPE.

## Code and data availability

Repository: **[TODO link]**, branch `main` after merging. Each experiment has a script and a results file:
- Table 3 reproduction: `scripts/compare_table3.py`; V's `results/viktoria/reproduction/`.
- Seed study: `scripts/seed_study.py`, `my_results/seed_study.md`.
- Readout ablation: `scripts/readout_study.py`, `my_results/readout_study.md`.
- Exp. 1 and 2: `scripts/exp1_*.py`, `lrgb/scripts/sensitivity/`.
- Depth and leaf rule: `results/viktoria/depth/`, `results/viktoria/leaf-reversals/`.
- LRGB datasets: `scripts/build_peptides.py`, `Dockerfile.lrgb`.

## References

- Park, S., Ryu, N., Kim, G., Woo, D., Yun, S.-Y., Ahn, S. *Non-backtracking Graph Neural Networks.* TMLR, 2024.
- Dwivedi, V. P. et al. *Long Range Graph Benchmark.* NeurIPS Datasets and Benchmarks, 2022.
- Pei, H. et al. *Geom-GCN: Geometric Graph Convolutional Networks.* ICLR, 2020.
- Yang, Z., Cohen, W., Salakhutdinov, R. *Revisiting Semi-Supervised Learning with Graph Embeddings.* ICML, 2016.
- Topping, J. et al. *Understanding over-squashing and bottlenecks on graphs via curvature.* ICLR, 2022.
- Rampášek, L. et al. *Recipe for a General, Powerful, Scalable Graph Transformer (GraphGPS).* NeurIPS, 2022.
