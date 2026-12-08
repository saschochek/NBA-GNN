"""Run one node-classification config (dataset x model x variant x layers).

Each call creates runs/<owner>/<name>-<random>/ with run.json (settings, git
commit, command), resources.json (wall time, peak memory, device) and the
authors' outputs/<dataset>/<name>_01/{args,metrics}.yaml.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

DATASETS = ["cora", "citeseer", "pubmed", "texas", "wisconsin", "cornell"]
MODELS = ["GCN", "SAGE", "GAT"]
VARIANTS = ["base", "nbtm"]


def reference_steps(dataset, variant):
    """num_steps used in the authors' saved args.yaml (node_classification/results)."""
    if dataset in ("cora", "citeseer"):
        return 2000 if variant == "base" else 100
    if dataset == "pubmed":
        return 1000
    return 100  # texas, wisconsin, cornell


def run_name(dataset, model, variant, num_layers, profile, seed=0, readout="out"):
    """Defaults (seed 0, readout out) keep the old name, so earlier runs still count."""
    prefix = "nbtm_" if variant == "nbtm" else ""
    suffix = f"-s{seed}" if seed != 0 else ""
    suffix += f"-r{readout}" if readout != "out" else ""
    return f"{dataset}-{prefix}{model}_l{num_layers}-{profile}{suffix}"


def build_training_args(args):
    if args.profile == "reference":
        hidden_dim, num_runs = 512, 10
        num_steps = reference_steps(args.dataset, args.variant)
    else:
        hidden_dim, num_runs, num_steps = 32, 1, 2
    name = run_name(args.dataset, args.model, args.variant, args.num_layers, args.profile,
                    args.seed, args.readout)
    training_args = [
        "--dataset", args.dataset, "--model", args.model, "--device", args.device,
        "--num_layers", str(args.num_layers), "--hidden_dim", str(hidden_dim),
        "--num_runs", str(num_runs), "--num_steps", str(num_steps),
        "--seed", str(args.seed), "--name", name,
    ]
    if args.variant == "nbtm":
        training_args.append("--nbtm")
        if args.readout != "out":
            training_args += ["--readout", args.readout]
    return name, training_args


def main():
    parser = argparse.ArgumentParser(description="Run one node-classification config.")
    parser.add_argument("--owner", required=True, help="Your name in lowercase.")
    parser.add_argument("--dataset", choices=DATASETS, default="cora")
    parser.add_argument("--model", choices=MODELS, default="GCN")
    parser.add_argument("--variant", choices=VARIANTS, required=True,
                        help="base = plain model, nbtm = authors' --nbtm implementation.")
    parser.add_argument("--num_layers", type=int, choices=[3, 4, 5], default=3)
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed for weight initialisation (splits stay fixed).")
    parser.add_argument("--readout", choices=["out", "in", "both", "eq4"], default="out",
                        help="nbtm only: edge-to-node readout (out = released code, eq4 = paper Eq. 4).")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--docker", action="store_true")
    parser.add_argument("--profile", choices=["smoke", "reference"], default="smoke")
    parser.add_argument("--dry-run", action="store_true", help="Print settings and exit.")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.owner):
        parser.error("--owner must use lowercase letters, digits, underscores, or hyphens")

    name, training_args = build_training_args(args)
    if args.dry_run:
        print(" ".join(training_args))
        return

    repo = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()

    owner_dir = repo / "runs" / args.owner
    owner_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=f"{name}-", dir=owner_dir))

    if args.docker:
        gpu_flags = ["--gpus", "all"] if args.device.startswith("cuda") else []
        command = [
            "docker", "run", "--rm", *gpu_flags,
            "--mount", f"type=bind,source={repo},target=/repo,readonly",
            "--mount", f"type=bind,source={run_dir},target=/work",
            "--workdir", "/work", "nba-gnn-cuda:local",
            "python", "-B", "/repo/scripts/measure_run.py",
            "/repo/node_classification/main.py",
            *training_args, "--save_dir", "/work/outputs",
        ]
    else:
        command = [
            sys.executable, "-B", str(repo / "scripts" / "measure_run.py"),
            str(repo / "node_classification" / "main.py"),
            *training_args, "--save_dir", str(run_dir / "outputs"),
        ]

    metadata = {**vars(args), "name": name, "git_commit": commit, "command": command}
    (run_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Run folder: {run_dir}", flush=True)
    subprocess.run(command, cwd=run_dir, check=True)


if __name__ == "__main__":
    main()
