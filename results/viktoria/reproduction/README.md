# CUDA benchmark and profiling runs

- [Table 3 runs](table-3/runs.csv) lists the 24 GCN accuracy runs, 24 GCN profiling repeats, and 16 GraphSAGE and GAT accuracy runs. The main accuracy table uses the original runs. The repeats supply the resource measurements.
- [Table 2 seeds](table-2/seeds.csv) lists the six Peptides-func configurations and the successful profiled and recovery seeds cited in the report. Each seed ran for 300 epochs.
- [Peptides-func benchmark](table-2/benchmark/) includes the three completed NBA-GCN seeds together. [Profiled repeats](table-2/resources/) provides the extra resource measurements. [Recovered NBA-GCN + LapPE repeat](table-2/recovered-repeat/summary.json) combines the two valid seeds from the original repeat and the successful seed-0 retry.
- [Depth experiment](https://github.com/saschochek/NBA-GNN/tree/exp/viktoria/cornell-depth/results/viktoria/depth) and [leaf-reversal experiment](https://github.com/saschochek/NBA-GNN/tree/exp/viktoria/leaf-reversals/results/viktoria/leaf-reversals) have their own run records.

The CSV indexes link each result row to its metrics. Run folders also contain the effective configuration, commands or logs where recorded, and resource measurements where recorded. Windows workspace paths in the exported command records are represented as `<project-directory>`.
