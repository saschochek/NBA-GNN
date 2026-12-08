"""Copy the numbers of finished runs from runs/<owner>/ into a tracked folder.

Goal: runs/ is git-ignored and also holds datasets and large caches. This copies
only the small result files of each finished full run (10 splits, hidden 512):
metrics.yaml, args.yaml, resources.json and run.json, and writes runs.csv with
one row per run. Local paths in run.json are replaced by <project-directory>.
Smoke tests and unfinished runs are skipped. Safe to rerun after new runs.

  python scripts/export_my_runs.py --owner alexa --dest my_results/run_results
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def flag_value(command, flag):
    return command[command.index(flag) + 1] if flag in command else None


def anonymise(value):
    """Replace this machine's repository path in every string of run.json."""
    if isinstance(value, str):
        for local in (str(REPO), REPO.as_posix()):
            value = value.replace(local, "<project-directory>")
        return value
    if isinstance(value, list):
        return [anonymise(v) for v in value]
    if isinstance(value, dict):
        return {k: anonymise(v) for k, v in value.items()}
    return value


def main():
    parser = argparse.ArgumentParser(description="Export finished run results.")
    parser.add_argument("--owner", required=True)
    parser.add_argument("--dest", default="my_results/run_results")
    args = parser.parse_args()
    dest = REPO / args.dest

    rows = []
    for run_json in sorted((REPO / "runs" / args.owner).glob("*/run.json")):
        run_dir = run_json.parent
        meta = json.loads(run_json.read_text(encoding="utf-8"))
        command = meta["command"]
        if flag_value(command, "--num_runs") != "10" or flag_value(command, "--hidden_dim") != "512":
            continue  # smoke test
        metrics_files = list(run_dir.glob("outputs/*/*/metrics.yaml"))
        if not metrics_files:
            continue
        metrics = yaml.safe_load(metrics_files[0].read_text(encoding="utf-8"))
        if len(metrics["test accuracy values"]) != 10:
            continue  # unfinished

        out = dest / run_dir.name
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(metrics_files[0], out / "metrics.yaml")
        args_file = metrics_files[0].with_name("args.yaml")
        if args_file.exists():
            shutil.copy2(args_file, out / "args.yaml")
        resources = {}
        if (run_dir / "resources.json").exists():
            resources = json.loads((run_dir / "resources.json").read_text(encoding="utf-8"))
            shutil.copy2(run_dir / "resources.json", out / "resources.json")
        (out / "run.json").write_text(json.dumps(anonymise(meta), indent=2) + "\n", encoding="utf-8")

        test = [round(100 * v, 2) for v in metrics["test accuracy values"]]
        rows.append({
            "run_folder": run_dir.name,
            "dataset": flag_value(command, "--dataset"),
            "model": flag_value(command, "--model"),
            "variant": "nbtm" if "--nbtm" in command else "base",
            "layers": flag_value(command, "--num_layers"),
            "seed": flag_value(command, "--seed") or "0",
            "readout": (flag_value(command, "--readout") or "out") if "--nbtm" in command else "",
            "steps": flag_value(command, "--num_steps"),
            "val_mean_pct": round(100 * metrics["val accuracy mean"], 2),
            "val_std_pp": round(100 * metrics["val accuracy std"], 2),
            "test_mean_pct": round(100 * metrics["test accuracy mean"], 2),
            "test_std_pp": round(100 * metrics["test accuracy std"], 2),
            **{f"test_split{i + 1}": t for i, t in enumerate(test)},
            "best_steps": " ".join(str(s) for s in metrics.get("best steps", [])),
            "wall_time_min": round(resources["wall_time_s"] / 60, 1) if "wall_time_s" in resources else "",
            "peak_ram_gb": round(resources["peak_rss_mb"] / 1024, 2) if "peak_rss_mb" in resources else "",
            "git_commit": meta.get("git_commit", ""),
        })

    rows.sort(key=lambda r: (r["dataset"], r["model"], r["variant"], r["layers"], r["readout"], int(r["seed"])))
    with open(dest / "runs.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Exported {len(rows)} runs to {dest.relative_to(REPO)} (index: runs.csv)")


if __name__ == "__main__":
    main()
