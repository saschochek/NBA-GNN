# Report outline: Reproducing "Non-backtracking Graph Neural Networks" (Park et al., TMLR 2024)

**Goal:** a section-by-section plan for the 4–8 page report (due **Thu Dec 11, 23:59**, by email to all TAs, together with the code), so the three of us can write in parallel. For each section it lists what to say, which results to use and where they are in the repo.

**Format:** the iCorsi template. The structure below follows the ML Reproducibility Challenge layout (reproml.org) the instructions point to; adapt the headings to the template. The page budget assumes 8 pages without references and appendix.

**Proposed owners** (to agree on): **A** = Alexandra Komarova, **M** = Mykola, **V** = Viktoria.

| # | Section | Pages | Owner | Status of the material |
|---|---|---|---|---|
| 0 | Reproducibility summary / abstract | 0.5 | A | write last |
| 1 | Introduction | 0.5 | M | — |
| 2 | Background: the method | 1 | M | — |
| 3 | Scope: the paper's claims | 0.5 | A | ready (below) |
| 4 | Methodology and setup | 1 | V | ready (runs logged) |
| 5 | Results: reproducing the paper | 1.5 | A + V | ready, Peptides-struct / VOC missing |
| 6 | Results beyond the paper | 2 | all | ready except Mykola's numbers |
| 7 | Discussion: easy, hard, findings in the code | 0.75 | A | ready |
| 8 | Proposed extensions and conclusion | 0.25 | M | — |
| | References, appendix | extra | all | — |

---

## 0. Reproducibility summary (≈ 0.5 page, write last)

Four short paragraphs: **scope** (which claims), **method** (authors' code, our fixes, CPU + GPU), **results** (one sentence per claim, see the verdicts in section 3), **what was easy / difficult**.

Key sentence draft: *"The accuracy gains of NBA-GNN on heterophilic node classification reproduce and are robust to seed and split noise. However, the released node-classification code does not implement the non-backtracking rule it describes, and the released LRGB loaders cannot build the datasets of the best configurations."*

## 1. Introduction (≈ 0.5 page)

- Problem: message passing sends information back the way it came (backtracking). That wastes the limited "bandwidth" of each node and worsens **over-squashing**: information from far-away nodes gets squeezed out.
- Paper's idea: pass messages along **directed edges** and forbid immediate U-turns (i→j→i). Leaves get one allowed U-turn ("begrudging backtracking").
- Our contribution in one list: reproduction of Tables 2–3, a seed study, three implementation findings, and tests of whether the U-turn rule is what makes it work.

## 2. Background: the method (≈ 1 page, 1 figure)

- Message update per directed edge h_{j→i} (paper Eq. 3) and edge-to-node readout (Eq. 4).
- Implementation trick: build the **line graph** (one node per directed edge, edges where no U-turn happens) and run any backbone (GCN / SAGE / GAT / GINE / GatedGCN) on it.
- Theory, briefly: Prop. 1 (access time on trees); **Prop. 3 (sensitivity decays as (d−1)^−T instead of d^−T)**, with the example d = 3, T = 5 giving about 4× more sensitivity; Props. 4–5 (sparse SBM). We do not re-derive the proofs.
- **Figure 1** (to draw): a path A–B–C, its directed edges, and the line graph with and without U-turns. This is also the presentation's key slide.

## 3. Scope: the paper's claims and our verdicts (≈ 0.5 page)

| Claim | Paper | Tested by | Verdict |
|---|---|---|---|
| C1. NBA improves GCN / SAGE / GAT on node classification, especially on heterophilic graphs | Table 3 | A (WebKB grid, Cora), V (all 6 datasets) | **Reproduced with the released code**, robust over seeds (5.1, 6.1). **But** with the readout the paper describes (Eq. 4) the WebKB gains shrink by 3.5–4 pp and vanish on Texas (6.5) |
| C2. NBA reaches strong results on long-range benchmarks (LRGB) | Tables 1–2 | V (Peptides-func, 3 backbones × ±LapPE) | **Partly**: Peptides-func done; Peptides-struct and PascalVOC-SP not run (compute) |
| C3. Non-backtracking reduces over-squashing (higher sensitivity to distant nodes) | Prop. 3, Fig. | M (Exp 2, Jacobian sensitivity) | **TODO: Mykola's numbers** |
| C4. The gain comes from removing U-turns | implicit throughout | M (Exp 1, strict vs released), V (depth, leaf reversals) | **Questioned**: released node-classification code keeps U-turns (finding 1), and the gains depend on an undocumented readout (finding 4, section 6.5) |
| C5. Begrudging backtracking at leaves helps | Sec. 3 | V (leaf reversals) | **No measurable effect** (−1.4 to +0.5 pp, within noise) |
| Theory on SBMs (Props. 4–5) | Sec. 4 | — | **Not tested** (theoretical; say so) |

## 4. Methodology and setup (≈ 1 page)

- **Code:** the authors' repository, verified identical to upstream; our changes are only launchers, logging and the fixes in section 7. Name the branches and the commit used.
- **Node classification:** DGL; 6 datasets; geom-gcn 60/20/20 splits, 10 fixed splits (finding 3: not the split the paper cites); the authors' saved settings (hidden 512, lr 3e-5, dropout 0.2, LayerNorm); layers 3/4/5 picked by validation accuracy, as in the authors' `read_results.py`.
- **LRGB:** GraphGPS / PyG; the authors' "best" configs; 300 epochs × 3 seeds.
- **Hardware and cost table:** CPU laptop (A), CUDA GPU (V), MPS (M); wall time and memory from `resources.json` (V's `table-3/runs.csv`, A's `compare_table3.py`). Example: Cora NBA-GCN about 80 min on CPU; WebKB 1–4 min per config.
- **Statistics:** every comparison is paired over the same 10 splits (paired t-test and Wilcoxon); seed study with 5 seeds.

## 5. Results: reproducing the paper (≈ 1.5 pages)

### 5.1 Table 3, node classification (A + V)

- **One compact table:** rows = backbone × {base, NBA}, columns = 6 datasets, cells = "ours (paper)" or the difference in pp. Sources: A's `python scripts/compare_table3.py --owner alexa` (WebKB × GCN/SAGE/GAT, Cora GCN) and V's `results/viktoria/reproduction/table-3/runs.csv` (GCN on all 6, SAGE/GAT on Cornell/Wisconsin).
- Headline: **19 of 20 of A's cells lie within 1 paper std**. The one exception is Cornell GCN at 4 layers: validation picked 4 layers, and at the authors' 3 layers it is within range.
- Cora: GCN 86.40 vs 86.58, NBA-GCN 87.46 vs 87.22. NBA wins on 9 of 10 splits (p < 0.001). **Note:** in the authors' own files, Cora's gain is *not* significant (p = 0.067).
- Not run: Cora / CiteSeer / PubMed with SAGE / GAT (hours per config on CPU). State this.

### 5.2 Paper Table 1, LRGB (V)

- Peptides-func test AP, mean of 3 seeds: NBA-GCN 0.696, +LapPE 0.717; NBA-GINE 0.661 / 0.663; NBA-GatedGCN 0.672 / 0.685. **TODO:** add the paper's values from Table 2 and the difference.
- Peptides-struct and PascalVOC-SP: code ready (V's `run_lrgb.py`, S's `build_peptides.py`) but not run in time. Explain the compute cost.
- Mention that the released loaders had to be fixed first (finding 5).

## 6. Results beyond the paper (≈ 2 pages, the "critically validate" part)

### 6.1 Seed study (A), source `my_results/seed_study.md`

- The paper's ± covers split noise only. We reran GCN and NBA-GCN on WebKB with 5 seeds.
- NBA beats GCN for **all 15 seeds and on every split** (Texas +5.7, Wisconsin +14.1, Cornell +6.1 pp; p ≤ 0.001).
- Texas looked "not reproduced" with one seed (66.5 vs 71.1). Over 5 seeds the range is 66.5–71.4, so the paper's value is inside it.
- Single-seed effect sizes move by up to 5 pp.
- **Figure 2:** per-seed means as dots per dataset × model, with the paper's value marked.

### 6.2 Does removing U-turns matter? (M, Exp 1)

- Finding 1: the released node-classification code keeps U-turns (toy A–B–C: 7 reversals vs 0 in strict mode).
- Exp 1 compares GCN, released NBA and strict NBA on Cora and Wisconsin; strict needs the paper's normalisation, because the original one divides by zero.
- **TODO (Mykola): accuracy table + paired tests.** This is the most important result of the report: if released ≈ strict, the gains come from the directed-edge line graph, not from forbidding U-turns.

### 6.3 Depth and leaf reversals (V)

- Strict vs U-turn-allowed edge-GraphSAGE at 2/4/8 layers. The strict advantage grows with depth: +3.2 pp (Cornell) and +1.4 pp (Wisconsin) from 2 to 8 layers; at depth 8, +4.3 pp with 7/10 splits on Cornell. This is consistent with the over-squashing argument.
- Leaf reversals (begrudging rule): −1.4 to +0.5 pp, no measurable effect.
- **Figure 3 (optional):** strict-minus-allowed gap vs depth.

### 6.4 Over-squashing sensitivity (M, Exp 2)

- Jacobian sensitivity vs hop distance on PascalVOC-SP, NBA vs BA with identical random weights; depth sweep; LapPE controlled.
- **TODO (Mykola): curve + one-sentence result.** This tests Prop. 3 directly.
- **Figure 4:** sensitivity vs distance.

### 6.5 Readout ablation (A), source `my_results/readout_study.md`

- Finding 4: the paper's Eq. 4 combines **incoming and outgoing** edges with separate weights; the code averages **outgoing** ones only. NBA-GCN on WebKB, readouts out / eq4 / in / both, seeds 0–2.
- **Result:** with Eq. 4 the NBA gain over GCN shrinks from +4.7 / +14.6 / +7.1 pp (released) to +0.6 (n.s.) / +10.8 / +3.6 pp on Texas / Wisconsin / Cornell. So 3.5–4 pp of each gain comes from the readout; the rest survives on Wisconsin and Cornell. Incoming-only is far worse (−2.6 / −0.9 / −7.4 vs GCN).
- Explanation: the outgoing edges of i already aggregated everything flowing into i, so the code's readout adds one node-centred aggregation round. That suits heterophilic graphs.
- Caveat: settings tuned for `out`; the other readouts were not re-tuned.
- **Small table** (NBA − GCN per readout × dataset) and possibly a slide. This is one of the report's strongest results; consider moving it up next to 6.2.

## 7. Discussion: easy, hard, and what we found in the code (≈ 0.75 page)

**Easy:** the code is public, and the authors saved settings and result files for node classification, so Table 3 could be checked split by split.

**Hard:**
- Environment pinning (DGL vs PyG versions, CPU-only machines).
- LRGB datasets cannot be built from the released loaders.
- LRGB compute cost: 300 epochs × 3 seeds per config.
- Missing seeds in the authors' saved arguments.

**Findings in the authors' code (one table):**

| # | Finding | Effect |
|---|---|---|
| 1 | Node-classification "non-backtracking" graph keeps U-turns (and self-loops) | Central: the reported gains may not come from non-backtracking → section 6.2 |
| 2 | Different step budgets (2000 vs 100) | Harmless: best validation steps are early for both |
| 3 | Data split is geom-gcn 60/20/20, not the split cited | Comparability with other papers |
| 4 | Readout averages outgoing only; paper's Eq. 4 uses both directions with separate weights | **Large**: with Eq. 4 the WebKB gains shrink by 3.5–4 pp (Texas gain gone) → section 6.5 |
| 5 | Released Peptides `_lg_bb` loaders never build the line graph | Best LRGB configs cannot run as released; we restored it |
| 5b | `graph2LineGraph` gives two-atom fragments self-loops instead of U-turns | Negligible (20 / 15,535 molecules) |
| — | Paper's ± is split std from one seed | Effect sizes uncertain by up to 5 pp (section 6.1) |

**Communication with the authors:** say whether we contacted them (we did not, as far as I know; check).

## 8. Proposed extensions and conclusion (≈ 0.25 page)

The exam asks for these explicitly. Candidates:
1. **Fix the U-turn rule in the node-classification code** and re-run Table 3 strictly. Exp 1 is the start.
2. **Seeds × splits as standard practice:** report both, as in our seed study.
3. **Memory cost:** the line graph has one node per directed edge (Cora: 2,708 nodes become about 13k line-graph nodes, self-loops included; the nbtm cache file is about 150 MB). Study sparse or sampled variants for large graphs (PubMed and beyond).
4. **Non-backtracking + rewiring / graph transformers:** combine with other over-squashing fixes; the paper only partly does this with LapPE.
5. **Test the SBM theory (Props. 4–5) empirically** on synthetic graphs with a controlled degree and number of communities.

Conclusion in 3 sentences: claim C1 reproduced and robust; the mechanism (C4) is questioned by the code; C3 depends on Exp 2.

---

## Open items before writing can finish

| Item | Who | Needed for |
|---|---|---|
| Exp 1 and Exp 2 results committed, with a short summary | Mykola | 3, 6.2, 6.4 |
| Paper's Table 2 values next to our Peptides-func numbers | Viktoria | 5.2 |
| ~~Readout ablation table~~ done (`readout_study.md`) | Alexandra | 6.5 |
| Figures 1–4 | split up | 2, 6 |
| Merge all branches into `main` + README per experiment | all | code submission |
| Check: does a report draft already exist (Overleaf)? | all | everything |
| Email the TAs with report + repo link | one person | submission |

Presentation (Dec 18, 20 min, everyone speaks) can reuse this structure: A = reproduction + seed study, M = method + Exp 1/2, V = LRGB + depth / leaf.
