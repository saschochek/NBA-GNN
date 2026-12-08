"""Readout ablation: does it matter which edges a node averages at the end of NBA?

Goal: the paper's Eq. 4 builds each node's output from incoming AND outgoing
edges with separate weights; the released code uses outgoing edges only. Compares
NBA-GCN with readout out (released), in, both (plain average) and eq4, seeds matched,
and puts plain GCN next to them.

Reads runs/<owner>/*/run.json (reference profile, 10 splits).

  python scripts/readout_study.py --owner alexa [--seeds 0 1 2] [--out my_results/readout_tables.md]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
DATASETS = ["texas", "wisconsin", "cornell", "cora", "citeseer", "pubmed"]
READOUTS = ["out", "in", "both", "eq4"]


def flag_value(command, flag):
    return command[command.index(flag) + 1] if flag in command else None


def load_runs(owner, model, layers):
    """{(dataset, readout or 'gcn', seed): per-split test accuracies in %}, newest run wins."""
    found, mtimes = {}, {}
    for run_json in sorted((REPO / "runs" / owner).glob("*/run.json")):
        command = json.loads(run_json.read_text(encoding="utf-8"))["command"]
        if flag_value(command, "--num_runs") != "10" or flag_value(command, "--hidden_dim") != "512":
            continue
        if flag_value(command, "--model") != model or flag_value(command, "--num_layers") != str(layers):
            continue
        metrics_files = list(run_json.parent.glob("outputs/*/*/metrics.yaml"))
        if not metrics_files:
            continue
        values = yaml.safe_load(metrics_files[0].read_text(encoding="utf-8"))["test accuracy values"]
        if len(values) != 10:
            continue  # still running
        kind = (flag_value(command, "--readout") or "out") if "--nbtm" in command else "gcn"
        key = (flag_value(command, "--dataset"), kind, int(flag_value(command, "--seed") or 0))
        mtime = metrics_files[0].stat().st_mtime
        if mtimes.get(key, -1) < mtime:
            found[key], mtimes[key] = np.array(values) * 100, mtime
    return found


def main():
    parser = argparse.ArgumentParser(description="Readout ablation for NBA.")
    parser.add_argument("--owner", required=True)
    parser.add_argument("--model", default="GCN")
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--out", help="Also write the markdown to this file.")
    args = parser.parse_args()
    runs = load_runs(args.owner, args.model, args.layers)

    accuracy = ["| Dataset | Model | " + " | ".join(f"Seed {s}" for s in args.seeds) + " | Mean |",
                "|---|---|" + "---|" * (len(args.seeds) + 1)]
    tests = ["| Dataset | Comparison | Mean diff (pp) | Seeds better | Split W/L | Paired t p | Wilcoxon p |",
             "|---|---|---|---|---|---|---|"]
    labels = {"gcn": "GCN (no NBA)", "out": "NBA-GCN, out (released code)",
              "in": "NBA-GCN, in (incoming only)", "both": "NBA-GCN, both (plain average)",
              "eq4": "NBA-GCN, eq4 (paper Eq. 4)"}
    for dataset in DATASETS:
        complete = {kind: all((dataset, kind, s) in runs for s in args.seeds)
                    for kind in ["gcn", *READOUTS]}
        if not complete["out"] or not any(complete[r] for r in READOUTS[1:]):
            continue
        for kind in ["gcn", *READOUTS]:
            if complete[kind]:
                means = [runs[(dataset, kind, s)].mean() for s in args.seeds]
                accuracy.append(f"| {dataset} | {labels[kind]} | "
                                + " | ".join(f"{m:.2f}" for m in means) + f" | {np.mean(means):.2f} |")
        # Split-wise, averaged over seeds: 10 paired values per comparison.
        split_mean = {kind: np.mean([runs[(dataset, kind, s)] for s in args.seeds], axis=0)
                      for kind in complete if complete[kind]}
        pairs = [(a, "out") for a in ("in", "both", "eq4")] + [(a, "gcn") for a in ("in", "both", "eq4", "out")]
        for a, b in pairs:
            if a not in split_mean or b not in split_mean:
                continue
            diff = split_mean[a] - split_mean[b]
            seed_better = sum(runs[(dataset, a, s)].mean() > runs[(dataset, b, s)].mean() for s in args.seeds)
            t_p = stats.ttest_rel(split_mean[a], split_mean[b]).pvalue
            w_p = stats.wilcoxon(split_mean[a], split_mean[b]).pvalue if np.any(diff != 0) else 1.0
            tests.append(f"| {dataset} | {a} − {b} | {diff.mean():+.2f} | {seed_better}/{len(args.seeds)} "
                         f"| {int((diff > 0).sum())}/{int((diff < 0).sum())} | {t_p:.3g} | {w_p:.3g} |")

    text = "\n".join([
        f"## Test accuracy (%, mean over 10 splits), {args.model} {args.layers} layers",
        "", *accuracy, "",
        "## Paired comparisons (splits averaged over seeds)",
        "", *tests, "",
    ])
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
