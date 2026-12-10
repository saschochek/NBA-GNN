# Adding the seed study and readout ablation to the report

**What this is:** ready-to-paste LaTeX that adds Alexandra's experiments to the current report PDF (7 pages). It covers the seed study, the readout ablation, the CPU reruns and the Peptides checks, and adds about 0.8–1 page, so we stay within 8.

**Why it matters:** two open points in the report are answered by these results.
- **Texas.** Section 5.1 lists the Texas edge-GCN results as "the two larger gaps". Over 5 seeds, our Texas NBA-GCN ranges from 66.49 to 71.35 %, so both the paper's 71.08 and the CUDA run's 69.19 lie inside. The gap is seed noise.
- **Where the gain comes from.** The abstract ends with "the released edge-GCN can improve accuracy over plain GCN even when it allows immediate reversals". Part of the reason: the released code builds node outputs from **outgoing** edge states only, while the paper's Eq. 4 combines incoming and outgoing states with separate weights. With Eq. 4, the WebKB gain over GCN shrinks by 3.5–4 pp, and on Texas it disappears.

**How to use it:** each block says where it goes by quoting the exact sentence to find (Ctrl+F) in the `.tex` file, since there are no line numbers to go by. Tables use `booktabs` and `\label`, so the existing tables renumber themselves. `park2024` is a placeholder; replace it with our citation key for Park et al.

Sources for all numbers: `my_results/seed_study.md` and `my_results/readout_study.md` on branch `sascha`.

---

## 1. Abstract: after the last sentence

**Find:** `The released edge-GCN can improve accuracy over plain GCN even when it allows immediate reversals.`

**Add after it:**

```latex
Part of this gain comes from the readout. The released classifier forms node outputs from outgoing edge states only, whereas the paper combines incoming and outgoing states with separate weights. With the paper's readout, the gain over plain GCN on Texas, Wisconsin, and Cornell shrinks by 3.5--4 percentage points and vanishes on Texas. Across five seeds, the published Texas score lies within the range of our runs.
```

---

## 2. Introduction: new last bullet

**Find:** the bullet that starts `\item \textbf{Depth, leaves, and sensitivity.}`

**Add a new bullet after it**, inside the same `itemize`:

```latex
\item \textbf{Readout and seed variance.} The released node classifier reads each node's output from its outgoing edge states only. With the paper's readout, the edge-GCN gain over plain GCN falls from $+4.68$, $+14.58$, and $+7.12$ to $+0.63$, $+10.78$, and $+3.60$ percentage points on Texas, Wisconsin, and Cornell. Over five seeds, the edge-GCN beats plain GCN for every seed on all three datasets, and the published Texas score lies within our seed range.
```

---

## 3. Methodology (Section 3)

### 3a. Correct the readout sentence

**Find:** `For node prediction, the model combines the final edge states incident to each original node.`

**Replace with:**

```latex
For node prediction, the paper combines the final edge states incident to each node, ``with different weights for incoming edges $j \to i$ and outgoing edges $i \to j$''~\cite{park2024} (their Eq.~4). The released node classifier instead averages only the outgoing states $h_{i \to j}$.
```

### 3b. Two new paragraphs

Put them after the paragraph that starts `Sensitivity study.` and before `\section{Implementation}`:

```latex
\paragraph{Readout study.} We compare four edge-to-node readouts for the released edge-GCN, keeping its graph, normalization, and settings unchanged. Let $\bar h^{\mathrm{out}}_i$ and $\bar h^{\mathrm{in}}_i$ be the means of the final states $h_{i \to j}$ and $h_{j \to i}$. The released readout (\emph{out}) computes $W \bar h^{\mathrm{out}}_i$. \emph{In} uses $W \bar h^{\mathrm{in}}_i$, and \emph{both} averages the two outputs. Our implementation of the paper's Eq.~4 (\emph{eq4}) uses separate weights, $W_{\mathrm{in}} \bar h^{\mathrm{in}}_i + W_{\mathrm{out}} \bar h^{\mathrm{out}}_i$. The paper does not specify the aggregation further, so we use a sum of two linear maps. In the released line graph, the state of $i \to j$ aggregates the states arriving at $i$. The outgoing readout therefore adds one aggregation step centred on node $i$, which includes the reversals $j \to i$.

\paragraph{Seed study.} The released runner sets one global seed and then trains on the ten predefined splits in turn. The reported standard deviation therefore mixes split and initialization noise. It does not show how much the reported mean changes when the whole experiment is repeated. We repeat plain GCN and the released edge-GCN with global seeds 0--4 on the same splits, and compare the gain seed by seed.
```

---

## 4. Hyperparameters (Section 4.2)

**Find the end of the paragraph that starts:** `Extension experiments. For the strict-transition study, ...`

**Add after it:**

```latex
The readout and seed studies use three-layer GCNs with the authors' saved WebKB settings: width 512, learning rate $3 \times 10^{-5}$, dropout 0.2, LayerNorm, 100 steps per split, and no LapPE. The seed study uses seeds 0--4. The readout study uses seeds 0--2 and reuses the matching \emph{out} and plain GCN runs. We did not retune the settings for the alternative readouts.
```

---

## 5. Experimental setup (Section 4.3)

### 5a. Hardware

**Find:** `The PascalVOC-SP sensitivity study also ran on macOS.`

**Add after it:**

```latex
An independent rerun of the GCN, GraphSAGE, and GAT configurations on Cora and WebKB, as well as the seed and readout studies, ran on a laptop CPU in Docker (DGL 25.05, PyTorch 2.8, CPU build). % TODO: add CPU model
```

### 5b. Peptides checks

**Find:** `We repaired the Peptides-func loader to construct line graphs and match reverse bonds by their endpoints for the degree-one exception.`

**Add after it:**

```latex
We checked the rebuilt line graphs for all 15,535 molecules. They contain no reversals at non-leaf atoms, and the number of non-backtracking transitions equals $\sum_v d_v(d_v - 1)$ (6,393,282). In the released conversion, 20 molecules with detached two-atom fragments receive self-transitions instead of degree-one reversals (42 transitions). The functional and structural split files share one checksum, so both tasks use the same split.
```

> **Viktoria, please check:** do your loader repair and Alexandra's build script (`scripts/build_peptides.py`) produce the same line graphs? If your fix (matching reverse bonds by endpoints) already avoids the two-atom self-loops, add: "which our repair avoids".

---

## 6. Computational requirements (Section 4.4)

**Find:** `Memory measurements are unavailable for these extension experiments, and the sensitivity pilot has no runtime record.`

**Add before that sentence:**

```latex
On the laptop CPU, a WebKB configuration took 1--4~min with under 1~GiB of peak RAM, and a Cora configuration took 1.4--2.5~h. The seed and readout studies comprise 51 additional configurations.
```

---

## 7. Results

### 7a. Section 5.1, Texas sentence

**Find:** `The two larger gaps are on Texas, where both edge-GCN configurations score lower than reported.`

**Add after it:**

```latex
These gaps lie within seed variation: across five seeds, our edge-GCN mean on Texas ranges from 66.49\% to 71.35\%, which contains both the published 71.08\% and our CUDA result (Section~\ref{sec:seeds}).
```

### 7b. Two new subsections

Put them after Section 5.6 (`Long-range sensitivity on PascalVOC-SP`) and before `\section{Discussion and conclusion}`:

```latex
\subsection{Seed variance}
\label{sec:seeds}
Repeating the experiment with another seed moves the reported mean by 0.4 to 1.9 percentage points (standard deviation over five seeds). Single runs on the ten splits spread by 3.9 to 5.9 points. The edge-GCN beats plain GCN for all 15 seed pairs, and after averaging over seeds it wins on all ten splits of each dataset (paired $t$-test $p \le 0.001$; Table~\ref{tab:seeds}). The gain itself varies by seed: from $+4.05$ to $+8.92$ points on Texas, and from $+2.97$ to $+8.65$ on Cornell.

\begin{table}[t]
\caption{Seed study, three-layer GCN on CPU. Mean test accuracy (\%) over five seeds, with the range of the seed means in parentheses. Each seed is averaged over ten splits. The gain is the edge-GCN mean minus the plain-GCN mean.}
\label{tab:seeds}
\centering\small
\begin{tabular}{lccccc}
\toprule
Dataset & GCN & GCN + NBA & Paper NBA & Gain & Seeds with gain $>0$\\
\midrule
Texas     & 62.43 (61.89--62.97) & 68.16 (66.49--71.35) & 71.08 & $+5.73$  & 5/5\\
Wisconsin & 60.04 (58.63--61.37) & 74.12 (73.33--75.29) & 74.71 & $+14.08$ & 5/5\\
Cornell   & 56.92 (55.41--60.00) & 63.03 (62.43--64.05) & 61.08 & $+6.11$  & 5/5\\
\bottomrule
\end{tabular}
\end{table}

\subsection{Edge-to-node readout}
\label{sec:readout}
The readout changes the edge-GCN gain over plain GCN by up to 22 percentage points (Table~\ref{tab:readout}). Compared with the released \emph{out} readout, \emph{eq4} lowers mean accuracy by 4.05, 3.79, and 3.51 points on Texas, Wisconsin, and Cornell. It does so for every seed (paired $t$-tests across splits, $p \le 0.01$). With \emph{eq4}, the edge-GCN still beats plain GCN on Wisconsin (10 of 10 splits, $p < 0.001$) and Cornell (9 of 10, $p = 0.009$), but not on Texas ($p = 0.51$). \emph{In} and \emph{both} fall below \emph{out} on every split and seed of all three datasets ($p < 0.001$). Accuracy follows how much weight each readout places on outgoing states: out, then eq4, then both, then in.

\begin{table}[t]
\caption{Edge-GCN minus plain GCN (percentage points) by readout. Three-layer GCN, seeds 0--2 matched, ten splits. \emph{Out} is the released readout; \emph{eq4} implements the paper's Eq.~4. n.s.: not significant (paired $t$-test, $p > 0.05$).}
\label{tab:readout}
\centering\small
\begin{tabular}{lccc}
\toprule
Readout & Texas & Wisconsin & Cornell\\
\midrule
out (released)        & $+4.68$ & $+14.58$ & $+7.12$\\
eq4 (paper, Eq.~4)    & $+0.63$ n.s. & $+10.78$ & $+3.60$\\
both (mean of in, out) & $-0.45$ n.s. & $+5.29$ & $0.00$ n.s.\\
in (incoming only)    & $-2.61$ & $-0.92$ n.s. & $-7.39$\\
\bottomrule
\end{tabular}
\end{table}
```

---

## 8. Discussion (Section 6)

### 8a. After the strict-transition sentence

**Find:** `That comparison varies both the transition rule and normalization, leaving the effect of reversal removal on GCN accuracy unresolved.`

**Add after it:**

```latex
The readout study isolates a second implementation difference. With the transition rule and normalization unchanged, replacing the released outgoing readout with the paper's Eq.~4 removes 3.5 to 4 percentage points from each WebKB gain. That is the entire gain on Texas, about half on Cornell, and about a quarter on Wisconsin. Part of the improvement attributed to non-backtracking in the released node classifier therefore comes from an extra aggregation step centred on each node. The settings were tuned for the released readout, so these differences are upper bounds for the paper's readout under those settings.
```

### 8b. After the protocol sentence

**Find:** `These protocol differences limit how closely our runs match the paper's training and evaluation setup [1].`

**Add after it:**

```latex
Our seed study shows that a single global seed is not enough for these benchmarks. On WebKB the reported mean changes by up to 1.9 points between seeds, and so does the gain over plain GCN. On Cora, CiteSeer, and PubMed the published gains are below one point, which is within this variation.
```

### 8c. Follow-up sentence

**Find:** `A direct follow-up would compare the two edge-GCN transition rules using the same normalization, data splits, and training settings.`

**Replace with:**

```latex
A direct follow-up would compare the two edge-GCN transition rules using the same normalization, readout, data splits, and training settings, with the readout of Eq.~4 and settings tuned for it, over several seeds.
```

---

## 9. Fixes to existing text

| Where | Change | Why |
|---|---|---|
| Table 5 caption: `NBA variants in Table 2 of Park et al.` | → `Table 1 of Park et al.` | The per-backbone Peptides results are in the paper's Table 1; Table 2 lists the baselines. Please check once in the paper. |
| Table 5, GCN + LapPE, paper column: `0.7207 ± 0.0028` | Check against the paper | Alexandra's draft has 0.7206; one of them is a typo |
| Table 6, Wisconsin | **Mykola:** are 59.22 ± 2.74 (GCN) and 73.33 ± 4.73 (NBA) from your M4 runs? | They match Alexandra's CPU runs digit for digit. If they're yours, we could add: "Our two CPU reruns of Wisconsin agree to two decimal places." |
