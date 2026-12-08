"""Run the Table 3 grid (datasets x models x {base, nbtm} x layers 3/4/5).

Configs that already have a finished run under runs/<owner>/ are skipped, so the
sweep can be stopped and restarted. Each config calls run_node_classification.py.

Example (cheap WebKB part on CPU):
  python scripts/sweep_node_classification.py --owner alexa --docker \
      --datasets texas wisconsin cornell
"""
import argparse
import subprocess
import sys
from pathlib import Path

from run_node_classification import DATASETS, MODELS, VARIANTS, run_name

REPO = Path(__file__).resolve().parents[1]


def is_done(owner, name, dataset):
    pattern = f"{name}-*/outputs/{dataset}/{name}_*/metrics.yaml"
    return any((REPO / "runs" / owner).glob(pattern))


def main():
    parser = argparse.ArgumentParser(description="Run the node-classification grid.")
    parser.add_argument("--owner", required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["GCN", "SAGE", "GAT"])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--layers", nargs="+", type=int, choices=[3, 4, 5], default=[3, 4, 5])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--readouts", nargs="+", choices=["out", "in", "both", "eq4"], default=["out"],
                        help="nbtm only; base runs always use out.")
    parser.add_argument("--profile", choices=["smoke", "reference"], default="reference")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--docker", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="List the configs and exit.")
    args = parser.parse_args()

    todo = []
    for dataset in args.datasets:
        for model in args.models:
            for variant in args.variants:
                for layers in args.layers:
                    readouts = args.readouts if variant == "nbtm" else ["out"]
                    for seed in args.seeds:
                        for readout in dict.fromkeys(readouts):
                            name = run_name(dataset, model, variant, layers, args.profile, seed, readout)
                            if is_done(args.owner, name, dataset):
                                print(f"skip (done) {name}")
                            else:
                                todo.append((dataset, model, variant, layers, seed, readout, name))

    print(f"{len(todo)} configs to run", flush=True)
    if args.dry_run:
        for *_, name in todo:
            print(f"  {name}")
        return

    failed = []
    for i, (dataset, model, variant, layers, seed, readout, name) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {name}", flush=True)
        command = [
            sys.executable, str(REPO / "scripts" / "run_node_classification.py"),
            "--owner", args.owner, "--dataset", dataset, "--model", model,
            "--variant", variant, "--num_layers", str(layers), "--seed", str(seed),
            "--readout", readout,
            "--profile", args.profile, "--device", args.device,
        ]
        if args.docker:
            command.append("--docker")
        if subprocess.run(command).returncode != 0:
            failed.append(name)
            print(f"FAILED {name}", flush=True)

    print(f"done: {len(todo) - len(failed)} ok, {len(failed)} failed")
    for name in failed:
        print(f"  failed: {name}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
