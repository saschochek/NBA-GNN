# GraphSAGE depth experiment

We compared backtracking-allowed and strict non-backtracking edge-GraphSAGE at 2, 4, and 8 layers on ten predefined splits per dataset, with matched initial weights.

| Dataset | Per-split accuracy | Aggregated results |
| --- | --- | --- |
| Cornell | [Paired CSV](cornell-depth-full-20261204-133405-57edca/paired-results.csv) | [Summary](cornell-depth-full-20261204-133405-57edca/summary.json) |
| Wisconsin | [Paired CSV](wisconsin-depth-full-20261204-140104-674890/paired-results.csv) | [Summary](wisconsin-depth-full-20261204-140104-674890/summary.json) |

From two layers to eight, the strict-minus-allowed accuracy gap increased by 3.24 percentage points on Cornell and 1.37 on Wisconsin. Each run folder records the effective settings, ten-split metrics, initialization hashes, and wall times.
