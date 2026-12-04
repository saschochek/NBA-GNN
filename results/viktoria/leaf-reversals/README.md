# GraphSAGE leaf-reversal experiment

We compared strict non-backtracking with a rule that restores an immediate return through a vertex with one outgoing non-self neighbor. The experiment uses four layers and ten matched splits and starts per dataset.

| Dataset | Leaf minus strict, mean and sample SD (pp) | Per-split accuracy |
| --- | ---: | --- |
| Cornell | +0.27 ± 1.99 | [Paired CSV](cornell-leaf-full-20261204-142740-418e45/paired-results.csv) |
| Wisconsin | -1.37 ± 2.93 | [Paired CSV](wisconsin-leaf-full-20261204-142921-8defa8/paired-results.csv) |
| Texas | +0.54 ± 2.79 | [Paired CSV](texas-leaf-full-20261204-144322-7741e3/paired-results.csv) |
| Cora | -0.22 ± 0.55 | [Paired CSV](cora-leaf-full-20261204-144909-b10833/paired-results.csv) |

Cornell and Wisconsin reuse the [four-layer depth controls](https://github.com/saschochek/NBA-GNN/tree/exp/viktoria/cornell-depth/results/viktoria/depth). We trained all three configurations on Texas and Cora. Each folder contains the graph audit, settings, initialization hashes, and per-split metrics. The saved Git hashes identify the original local runs. The published depth trainer at `b2a2de1fec29c8fc15aac8dad1deca0c43a5c5b6` matches the trainer used as the base for the leaf changes.
