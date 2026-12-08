"""Seed study: is the NBA gain larger than the noise from random initialisation?

Goal: the paper's "mean ± std" only varies the data split (10 fixed splits, one
seed). Here every config is also run with several seeds, which change only the
initial weights. This script separates the two sources of noise and tests the
NBA-GCN vs GCN gain against both.

Reads runs/<owner>/*/run.json (reference profile, 10 splits). Seed 0 is the
launcher default, so the original Table 3 runs count as seed 0.

  python scripts/seed_study.py --owner alexa [--model GCN] [--layers 3] [--out my_results/seed_study.md]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
DATASETS = ["texas", "wisconsin", "cornell", "cora", "citeseer", "pubmed"]


def flag_value(command, flag):
    return command[command.index(flag) + 1] if flag in command else None


def load_runs(owner, model, layers):
    """{(dataset, variant): {seed: per-split test accuracies in %}}, newest run wins."""
    found, mtimes = {}, {}
    for run_json in sorted((REPO / "runs" / owner).glob("*/run.json")):
        command = json.loads(run_json.read_text(encoding="utf-8"))["command"]
        if flag_value(command, "--num_runs") != "10" or flag_value(command, "--hidden_dim") != "512":
            continue
        if flag_value(command, "--model") != model or flag_value(command, "--num_layers") != str(layers):
            continue
        if flag_value(command, "--readout") not in (None, "out"):
            continue  # readout ablation runs
        metrics_files = list(run_json.parent.glob("outputs/*/*/metrics.yaml"))
        if not metrics_files:
            continue
        key = (flag_value(command, "--dataset"), "nbtm" if "--nbtm" in command else "base")
        seed = int(flag_value(command, "--seed") or 0)
        mtime = metrics_files[0].stat().st_mtime
        values = yaml.safe_load(metrics_files[0].read_text(encoding="utf-8"))["test accuracy values"]
        if len(values) != 10:
            continue  # still running: metrics.yaml grows by one split at a time
        if mtimes.get((key, seed), -1) < mtime:
            found.setdefault(key, {})[seed] = np.array(values) * 100
            mtimes[(key, seed)] = mtime
    return found


def load_paper(model):
    paper = {}
    with open(REPO / "scripts" / "table3_paper.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["model"] == model:
                for dataset in DATASETS:
                    mean, std = row[dataset].split("±")
                    paper[(dataset, row["variant"])] = (100 * float(mean), 100 * float(std))
    return paper


def noise_rows(runs, paper):
    """One row per dataset x variant: where the noise comes from."""
    rows = []
    for (dataset, variant), by_seed in sorted(runs.items()):
        seeds = sorted(by_seed)
        grid = np.stack([by_seed[s] for s in seeds])          # seeds x splits
        seed_means = grid.mean(axis=1)                         # one number per seed, like a paper table entry
        split_sd = grid.std(axis=1, ddof=0).mean()             # the paper's ± (std over the 10 runs)
        seed_sd = seed_means.std(ddof=1) if len(seeds) > 1 else float("nan")
        p_mean, p_sd = paper.get((dataset, variant), (float("nan"), float("nan")))
        inside = seed_means.min() <= p_mean <= seed_means.max()
        rows.append(
            f"| {dataset} | {'NBA-GCN' if variant == 'nbtm' else 'GCN'} | {len(seeds)} "
            f"| {grid.mean():.2f} | {seed_means.min():.2f} – {seed_means.max():.2f} "
            f"| {seed_sd:.2f} | {split_sd:.2f} | {p_mean:.2f} ± {p_sd:.2f} "
            f"| {'–' if len(seeds) < 2 else 'yes' if inside else '**no**'} |")
    return rows


def gain_rows(runs):
    """NBA minus GCN, with seeds matched, per dataset."""
    rows = []
    for dataset in DATASETS:
        base, nba = runs.get((dataset, "base"), {}), runs.get((dataset, "nbtm"), {})
        seeds = sorted(set(base) & set(nba))
        if not seeds:
            continue
        gains = np.array([nba[s].mean() - base[s].mean() for s in seeds])
        # Average over seeds first, then pair by split: 10 paired values.
        base_split = np.stack([base[s] for s in seeds]).mean(axis=0)
        nba_split = np.stack([nba[s] for s in seeds]).mean(axis=0)
        diff = nba_split - base_split
        t_p = stats.ttest_rel(nba_split, base_split).pvalue
        w_p = stats.wilcoxon(nba_split, base_split).pvalue if np.any(diff != 0) else 1.0
        # Seed-level test: is the gain positive across seeds (n = number of seeds)?
        seed_t_p = stats.ttest_1samp(gains, 0).pvalue if len(seeds) > 1 else float("nan")
        rows.append(
            f"| {dataset} | {len(seeds)} | {gains.mean():+.2f} | {gains.min():+.2f} – {gains.max():+.2f} "
            f"| {int((gains > 0).sum())}/{len(seeds)} | {int((diff > 0).sum())}/{int((diff < 0).sum())} "
            f"| {t_p:.3g} | {w_p:.3g} | {seed_t_p:.3g} |")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Seed study for the NBA gain.")
    parser.add_argument("--owner", required=True)
    parser.add_argument("--model", default="GCN")
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--out", help="Also write the markdown to this file.")
    args = parser.parse_args()

    runs = load_runs(args.owner, args.model, args.layers)
    paper = load_paper(args.model)
    lines = [
        f"## Where the noise comes from ({args.model}, {args.layers} layers)",
        "",
        "Test accuracy in %. *Seed SD* = spread of the 10-split mean across seeds. "
        "*Run SD* = the paper's ± (std over the 10 runs; split and initialisation mixed), averaged over seeds. "
        "*Paper inside range* = the paper's mean lies between our lowest and highest seed mean.",
        "",
        "| Dataset | Model | Seeds | Mean (all) | Range of seed means | Seed SD | Run SD | Paper | Paper inside range |",
        "|---|---|---|---|---|---|---|---|---|",
        *noise_rows(runs, paper),
        "",
        "## NBA gain (NBA-GCN minus GCN, seeds matched)",
        "",
        "*Split W/L* = splits where NBA wins / loses after averaging over seeds. "
        "Paired tests over the 10 splits (seed-averaged). *Seed t p* = one-sample t-test of the per-seed gains against 0.",
        "",
        "| Dataset | Seeds | Mean gain (pp) | Gain range over seeds | Seeds with gain > 0 | Split W/L | Paired t p | Wilcoxon p | Seed t p |",
        "|---|---|---|---|---|---|---|---|---|",
        *gain_rows(runs),
    ]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
