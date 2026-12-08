"""Summarise Experiment 3 (Roman-empire): mean test accuracy per model and paired tests over the 10 splits.

Run from the repo root after the three training runs:
    python scripts/exp3_roman_summary.py
"""
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

RESULTS = Path(__file__).resolve().parents[1] / "results2" / "roman-empire"

RUNS = {
    "GCN": "exp1-roman-gcn-500_01",
    "GCN + NBA": "exp1-roman-released-500_01",
    "GCN + NBA + norm": "exp1-roman-strict-papernorm-500_01",
}

CONTRASTS = [
    ("GCN + NBA", "GCN"),                
    ("GCN + NBA + norm", "GCN"),         
    ("GCN + NBA + norm", "GCN + NBA"), 
]


def load(run):
    with open(RESULTS / run / "metrics.yaml") as f:
        m = yaml.safe_load(f)
    return 100 * np.array(m["test accuracy values"]), m["best steps"]


acc, best = {}, {}
for name, run in RUNS.items():
    acc[name], best[name] = load(run)

print("=== Roman-empire (test accuracy, %, 10 splits, 500 steps) ===")
for name, a in acc.items():
    print(f"{name:<20}{a.mean():6.2f} ± {a.std(ddof=1):.2f}   best steps {min(best[name])}-{max(best[name])}")

print("\nPaired differences (A − B):")
for a, b in CONTRASTS:
    d = acc[a] - acc[b]
    t = stats.ttest_rel(acc[a], acc[b]).pvalue
    w = stats.wilcoxon(acc[a], acc[b]).pvalue
    print(f"{a} − {b}: {d.mean():+.2f} pp, wins {int((d > 0).sum())}/10, t-test p = {t:.2g}, Wilcoxon p = {w:.3f}")
