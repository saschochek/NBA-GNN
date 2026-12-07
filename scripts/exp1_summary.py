"""Summarise Experiment 1: mean test accuracy per model and paired tests over the 10 splits."""
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

RESULTS = Path(__file__).resolve().parents[1] / "results2"

RUNS = {
    "cora": {
        "GCN": "exp1-gcn-1000_01",
        "GCN + NBA": "exp1-released-1000_01",
        "GCN + NBA + norm": "exp1-strict-papernorm-1000_01",
    },
    "wisconsin": {
        "GCN": "exp1-wisconsin-gcn_01",
        "GCN + NBA": "exp1-wisconsin-released_01",
        "GCN + NBA + norm": "exp1-wisconsin-strict-papernorm_01",
    },
}

CONTRASTS = [
    ("GCN + NBA", "GCN"),          
    ("GCN + NBA + norm", "GCN"),         
    ("GCN + NBA + norm", "GCN + NBA"),   
]


def load(dataset, run):
    path = RESULTS / dataset / run / "metrics.yaml"
    with open(path) as f:
        return 100 * np.array(yaml.safe_load(f)["test accuracy values"])


for dataset, runs in RUNS.items():
    acc = {name: load(dataset, run) for name, run in runs.items()}
    print(f"\n=== {dataset} (test accuracy, %, 10 splits) ===")
    for name, a in acc.items():
        print(f"{name:<24}{a.mean():6.2f} ± {a.std(ddof=1):.2f}")
    print("\nPaired differences (A − B):")
    for a, b in CONTRASTS:
        d = acc[a] - acc[b]
        p = stats.ttest_rel(acc[a], acc[b]).pvalue
        print(f"{a} − {b}: {d.mean():+.2f} pp, wins {int((d > 0).sum())}/10, t-test p = {p:.3f}")
