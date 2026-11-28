import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp


def main():
    parser = argparse.ArgumentParser(description="Run a short Cora smoke test.")
    parser.add_argument("--owner", required=True, help="Your name in lowercase.")
    parser.add_argument("--variant", choices=["gcn", "nbtm"], required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--docker", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.owner):
        parser.error("--owner must use lowercase letters, digits, underscores, or hyphens")

    repo = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()

    owner_dir = repo / "runs" / args.owner
    owner_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=f"cora-{args.variant}-smoke-", dir=owner_dir))

    training_args = [
        "--dataset", "cora", "--model", "GCN", "--device", args.device,
        "--num_layers", "3", "--hidden_dim", "32",
        "--num_runs", "1", "--num_steps", "2",
        "--name", f"cora-{args.variant}-smoke",
    ]
    if args.variant == "nbtm":
        training_args.append("--nbtm")

    if args.docker:
        command = [
            "docker", "run", "--rm", "--gpus", "all",
            "--mount", f"type=bind,source={repo},target=/repo,readonly",
            "--mount", f"type=bind,source={run_dir},target=/work",
            "--workdir", "/work", "nba-gnn-cuda:local",
            "python", "-B", "/repo/node_classification/main.py",
            *training_args, "--save_dir", "/work/outputs",
        ]
    else:
        command = [
            sys.executable, "-B", str(repo / "node_classification" / "main.py"),
            *training_args, "--save_dir", str(run_dir / "outputs"),
        ]

    metadata = {**vars(args), "git_commit": commit, "command": command}
    (run_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Run folder: {run_dir}", flush=True)
    subprocess.run(command, cwd=run_dir, check=True)


if __name__ == "__main__":
    main()