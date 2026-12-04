import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp


def main():
    parser = argparse.ArgumentParser(description="Run a node-classification configuration.")
    parser.add_argument("--owner", required=True, help="Your name in lowercase.")
    parser.add_argument(
        "--dataset", choices=["cora", "citeseer", "pubmed", "texas", "wisconsin", "cornell"], default="cora"
    )
    parser.add_argument("--variant", choices=["gcn", "nbtm"], required=True)
    parser.add_argument(
        "--lap-pe", action="store_true", help="Enable Laplacian positional encoding."
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--docker", action="store_true")
    parser.add_argument("--measure-resources", action="store_true", help="Save resource use to resources.json.")
    parser.add_argument("--profile", choices=["smoke", "reference", "reconstructed"], default="smoke")
    parser.add_argument("--dry-run", action="store_true", help="Print settings and exit.")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.owner):
        parser.error("--owner must use lowercase letters, digits, underscores, or hyphens")
    gcn_with_lap_pe = args.variant == "gcn" and args.lap_pe
    if args.profile == "reconstructed" and not gcn_with_lap_pe:
        parser.error("--profile reconstructed requires --variant gcn --lap-pe")
    if args.profile == "reference" and gcn_with_lap_pe:
        parser.error("plain GCN + LapPE uses --profile reconstructed")

    if args.profile != "smoke":
        hidden_dim = 512
        num_runs = 10
        num_steps = 100
        if args.dataset == "pubmed":
            num_steps = 1000
        elif args.dataset in ("cora", "citeseer") and args.variant == "gcn":
            num_steps = 2000
    else:
        hidden_dim, num_runs, num_steps = 32, 1, 2

    variant_name = f"{args.variant}-lappe" if args.lap_pe else args.variant
    name = f"{args.dataset}-{variant_name}-{args.profile}"
    training_args = [
        "--dataset", args.dataset, "--model", "GCN", "--device", args.device,
        "--num_layers", "3", "--hidden_dim", str(hidden_dim),
        "--num_runs", str(num_runs), "--num_steps", str(num_steps),
        "--name", name,
    ]
    if args.variant == "nbtm":
        training_args.append("--nbtm")
    if args.lap_pe:
        training_args.extend(["--PE", "--PE_k", "5"])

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
        command = [
            "docker", "run", "--rm", "--gpus", "all",
            "--mount", f"type=bind,source={repo},target=/repo,readonly",
            "--mount", f"type=bind,source={run_dir},target=/work",
            "--workdir", "/work", "nba-gnn-cuda:local",
            "python", "-B",
        ]
        trainer = "/repo/node_classification/main.py"
        profiler = "/repo/scripts/profile_resources.py"
        resources = "/work/resources.json"
        outputs = "/work/outputs"
    else:
        command = [sys.executable, "-B"]
        trainer = str(repo / "node_classification" / "main.py")
        profiler = str(repo / "scripts" / "profile_resources.py")
        resources = str(run_dir / "resources.json")
        outputs = str(run_dir / "outputs")

    if args.measure_resources:
        command.extend([profiler, "--output", resources, "--device", args.device, "--"])
    command.extend([trainer, *training_args, "--save_dir", outputs])

    metadata = {**vars(args), "git_commit": commit, "command": command}
    (run_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Run folder: {run_dir}", flush=True)
    subprocess.run(command, cwd=run_dir, check=True)


if __name__ == "__main__":
    main()
