# Run results (Alexandra Komarova)

The numbers of all finished full runs made on this laptop (CPU, Docker image `nba-gnn-cuda:local`). Only runs by this owner (`runs/alexa/`) are included. Smoke tests and unfinished runs are left out.

- **`runs.csv`** — one row per run. It lists the settings (dataset, model, base / nbtm, layers, seed, readout, steps), the validation and test mean ± std in %, the test accuracy of each of the 10 splits, the best validation steps, wall time, peak RAM and git commit.
- **One folder per run**, with the original files:
  - `metrics.yaml`: per-split results, as written by `node_classification/main.py`;
  - `args.yaml`: all training arguments;
  - `resources.json`: wall time and memory (missing for the earliest Cora runs);
  - `run.json`: launcher settings and the exact command. Local paths are replaced by `<project-directory>`.

**What the runs cover:**
- **Table 3 reproduction:** Cora GCN ± NBA; Texas / Wisconsin / Cornell × GCN / SAGE / GAT × base / NBA × 3 / 4 / 5 layers. All at seed 0.
- **Seed study:** GCN and NBA-GCN, 3 layers, WebKB, seeds 0–4 (`../seed_study.md`).
- **Readout ablation:** NBA-GCN, 3 layers, WebKB, seeds 0–2, readouts `in`, `both` and `eq4` (`../readout_study.md`). Runs with readout `out` are the normal NBA runs.

To refresh after new runs:

```powershell
python scripts/export_my_runs.py --owner alexa
```
