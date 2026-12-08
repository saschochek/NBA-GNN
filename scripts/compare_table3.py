"""Compare our node-classification runs with Table 3 of the paper.

For each dataset x model x variant, pick the layer count (3/4/5) with the best
validation accuracy (as node_classification/read_results.py does) and report
its test mean ± std next to the paper value and the authors' saved result files.

Only full reference runs count (10 splits, hidden_dim 512). If a config was run
more than once, the newest run is used.

  python scripts/compare_table3.py --owner alexa [--out table3_comparison.md]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
DATASETS = ["cora", "citeseer", "pubmed", "texas", "wisconsin", "cornell"]
MODELS = ["GCN", "SAGE", "GAT"]
VARIANTS = ["base", "nbtm"]


def flag_value(command, flag):
    return command[command.index(flag) + 1] if flag in command else None


def load_our_runs(owner):
    """{(dataset, model, variant, layers): metrics} from runs/<owner>/*/run.json."""
    found = {}
    for run_json in sorted((REPO / "runs" / owner).glob("*/run.json")):
        run_dir = run_json.parent
        command = json.loads(run_json.read_text(encoding="utf-8"))["command"]
        if flag_value(command, "--num_runs") != "10" or flag_value(command, "--hidden_dim") != "512":
            continue  # smoke test
        if flag_value(command, "--seed") not in (None, "0"):
            continue  # seed study (scripts/seed_study.py); Table 3 uses seed 0
        if flag_value(command, "--readout") not in (None, "out"):
            continue  # readout ablation; Table 3 uses the released readout
        metrics_files = list(run_dir.glob("outputs/*/*/metrics.yaml"))
        if not metrics_files:
            continue  # unfinished or failed
        key = (flag_value(command, "--dataset"), flag_value(command, "--model"),
               "nbtm" if "--nbtm" in command else "base", int(flag_value(command, "--num_layers")))
        metrics = yaml.safe_load(metrics_files[0].read_text(encoding="utf-8"))
        resources = run_dir / "resources.json"
        metrics["resources"] = json.loads(resources.read_text()) if resources.exists() else None
        metrics["mtime"] = metrics_files[0].stat().st_mtime
        metrics["run_dir"] = run_dir.name
        if key not in found or metrics["mtime"] > found[key]["mtime"]:
            found[key] = metrics
    return found


def load_authors_runs():
    """Same keys, from the authors' saved node_classification/results/."""
    found = {}
    for dataset in DATASETS:
        for model in MODELS:
            for variant in VARIANTS:
                prefix = "nbtm_" if variant == "nbtm" else ""
                for layers in (3, 4, 5):
                    path = REPO / "node_classification" / "results" / dataset / f"{prefix}{model}_l{layers}_01" / "metrics.yaml"
                    if path.exists():
                        found[(dataset, model, variant, layers)] = yaml.safe_load(path.read_text())
    return found


def load_paper():
    paper = {}
    with open(REPO / "scripts" / "table3_paper.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for dataset in DATASETS:
                mean, std = row[dataset].split("±")
                paper[(dataset, row["model"], row["variant"])] = (float(mean), float(std))
    return paper


def select_by_val(runs, dataset, model, variant):
    """Best layer count by val accuracy mean. Returns (layers, metrics, available layers)."""
    candidates = {L: runs[(dataset, model, variant, L)] for L in (3, 4, 5)
                  if (dataset, model, variant, L) in runs}
    if not candidates:
        return None, None, []
    best = max(candidates, key=lambda L: candidates[L]["val accuracy mean"])
    return best, candidates[best], sorted(candidates)


def pct(mean, std):
    return f"{mean * 100:.2f} ± {std * 100:.2f}"


def main():
    parser = argparse.ArgumentParser(description="Compare our runs with Table 3.")
    parser.add_argument("--owner", required=True)
    parser.add_argument("--out", help="Also write the markdown table to this file.")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # ± on the Windows console

    ours, authors, paper = load_our_runs(args.owner), load_authors_runs(), load_paper()

    lines = [
        "| Dataset | Model | Variant | Layers run | Chosen L | Ours (test %) | Paper | Diff (pp) | Within 1 paper std | Authors' files (L) | Ours at authors' L | Time / config |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    n_done = n_within = 0
    for dataset in DATASETS:
        for model in MODELS:
            for variant in VARIANTS:
                p_mean, p_std = paper[(dataset, model, variant)]
                L, m, available = select_by_val(ours, dataset, model, variant)
                aL, am, _ = select_by_val(authors, dataset, model, variant)
                authors_cell = f"{pct(am['test accuracy mean'], am['test accuracy std'])} (l{aL})" if am else "–"
                same_L = ours.get((dataset, model, variant, aL))
                same_L_cell = pct(same_L["test accuracy mean"], same_L["test accuracy std"]) if same_L else "–"
                if m is None:
                    lines.append(f"| {dataset} | {model} | {variant} | – | – | – | {pct(p_mean, p_std)} | – | – | {authors_cell} | {same_L_cell} | – |")
                    continue
                mean, std = m["test accuracy mean"], m["test accuracy std"]
                diff = (mean - p_mean) * 100
                within = abs(mean - p_mean) <= p_std
                n_done += 1
                n_within += within
                partial = "" if available == [3, 4, 5] else " (partial)"
                res = m["resources"]
                time_cell = f"{res['wall_time_s'] / 60:.0f} min" if res and res.get("wall_time_s") else "?"
                lines.append(
                    f"| {dataset} | {model} | {variant} | {','.join(map(str, available))}{partial} | {L} | "
                    f"{pct(mean, std)} | {pct(p_mean, p_std)} | {diff:+.2f} | {'yes' if within else '**no**'} | "
                    f"{authors_cell} | {same_L_cell} | {time_cell} |"
                )
    lines.append("")
    lines.append(f"{n_done}/36 cells have runs; {n_within} of them are within one paper std.")

    lines += [
        "",
        "## All finished runs",
        "",
        "| Dataset | Model | Variant | L | Val (%) | Test (%) | Wall time | Peak RAM | GPU | Run folder |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (dataset, model, variant, layers), m in sorted(ours.items()):
        res = m["resources"] or {}
        wall = f"{res['wall_time_s'] / 60:.1f} min" if res.get("wall_time_s") else "?"
        ram = f"{res['peak_rss_mb'] / 1024:.1f} GB" if res.get("peak_rss_mb") else "?"
        gpu = res.get("gpu") or ("CPU" if res else "?")
        lines.append(
            f"| {dataset} | {model} | {variant} | {layers} | "
            f"{pct(m['val accuracy mean'], m['val accuracy std'])} | "
            f"{pct(m['test accuracy mean'], m['test accuracy std'])} | {wall} | {ram} | {gpu} | `{m['run_dir']}` |"
        )
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
