"""Experiment C: BA/NBA full-Jacobian sensitivity with matched LapPE inputs."""

import os
import sys
from pathlib import Path

LRGB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LRGB))
os.chdir(LRGB)

import argparse
import csv
import pickle
from pathlib import Path

import torch

from sensitivity_expB_depth import (
    RAW_SOURCE,
    fingerprint,
    initialize_graphgym,
    original_node_jacobian_norm,
    shortest_path_distances,
    target_nodes,
)
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.model_builder import create_model

PAIR_FIELDS = [
    "condition", "model", "depth", "seed", "graph_id", "target",
    "source", "distance", "sensitivity",
]
CONDITIONS = ("shared_ba", "shared_nba")


def checked_same_original_graph(ba, nba, raw):
    """Verify both line graphs are indexed by the same original directed edges."""
    expected = raw[2].long().t()
    ba_states = ba.lg_node_idx.long()
    nba_states = nba.lg_node_idx.long()
    if not torch.equal(ba_states, expected) or not torch.equal(nba_states, expected):
        raise AssertionError("BA/NBA line-graph states do not match the raw edge order")
    if not torch.equal(ba.x, nba.x):
        raise AssertionError("BA and NBA original directed-edge input features differ")
    if not torch.equal(ba.y, nba.y):
        raise AssertionError("BA and NBA node labels differ")
    for key in ("EigVals", "EigVecs"):
        if not hasattr(ba, key) or not hasattr(nba, key):
            raise AttributeError(f"Missing {key}; LapPE preprocessing is required")
        a, b = getattr(ba, key), getattr(nba, key)
        if a.shape != b.shape:
            raise AssertionError(f"BA/NBA {key} shapes differ: {a.shape} != {b.shape}")


def with_shared_pe(graph, reference):
    """Replace only LapPE input tensors in a CLONE of a processed graph."""
    copy = graph.clone()
    copy.EigVals = reference.EigVals.detach().clone()
    copy.EigVecs = reference.EigVecs.detach().clone()
    return copy


def summarize(pair_path, output_dir):
    import pandas as pd

    pairs = pd.read_csv(pair_path)
    if pairs.empty:
        raise RuntimeError("No source-target sensitivity measurements were saved")

    group = ["condition", "model", "depth", "seed", "graph_id", "target", "distance"]
    per_target = (
        pairs.groupby(group, as_index=False)
        .agg(mean_sensitivity=("sensitivity", "mean"),
             median_sensitivity=("sensitivity", "median"),
             n_sources=("sensitivity", "size"))
    )
    per_target.to_csv(output_dir / "target_distance_summary.csv", index=False)
    summary = (
        per_target.groupby(["condition", "model", "depth", "seed", "distance"], as_index=False)
        .agg(mean_sensitivity=("mean_sensitivity", "mean"),
             median_target_mean=("mean_sensitivity", "median"),
             n_targets=("mean_sensitivity", "size"))
    )
    summary.to_csv(output_dir / "distance_summary.csv", index=False)
    print("\nSummary (first 40 rows):")
    print(summary.head(40).to_string(index=False, float_format=lambda x: f"{x:.5e}"))
    print("\nComplete summary:", output_dir / "distance_summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", type=int, default=4, help="First N pilot graphs")
    parser.add_argument("--targets-per-graph", type=int, default=10,
                        help="Sampled targets per graph (0 = all)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--depths", nargs="+", type=int, default=[10])
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS,
                        default=list(CONDITIONS))
    parser.add_argument("--max-distance", type=int, default=10)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/sensitivity_expC"))
    parser.add_argument("--num-threads", type=int, default=6)
    args = parser.parse_args()

    if args.graphs < 1 or args.targets_per_graph < 0 or args.max_distance < 0:
        parser.error("graphs >= 1, targets-per-graph >= 0, max-distance >= 0 required")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.depths)) != len(args.depths):
        parser.error("Duplicate seeds/depths are not allowed")
    if any(d < 1 for d in args.depths):
        parser.error("All depths must be positive")
    if len(set(args.conditions)) != len(args.conditions):
        parser.error("Duplicate conditions are not allowed")

    torch.set_num_threads(args.num_threads)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with RAW_SOURCE.open("rb") as f:
        raw_graphs = pickle.load(f)
    if len(raw_graphs) < args.graphs:
        raise ValueError(f"Requested {args.graphs} graphs; raw source has {len(raw_graphs)}")

    print(f"Experiment C: graphs={args.graphs}, targets/graph={args.targets_per_graph}, "
          f"seeds={args.seeds}, depths={args.depths}, conditions={args.conditions}", flush=True)

    output_csv = args.output_dir / "pair_sensitivity.csv"
    signatures = []
    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PAIR_FIELDS)
        writer.writeheader()

        for depth in args.depths:
            ba_data = initialize_graphgym("ba", args.seeds[0], depth)
            gnn_ba = cfg.gnn.dump()
            pe_ba = cfg.posenc_LapPE.dump()
            nba_data = initialize_graphgym("nba", args.seeds[0], depth)
            if gnn_ba != cfg.gnn.dump() or pe_ba != cfg.posenc_LapPE.dump():
                raise AssertionError("BA/NBA model or LapPE configurations differ")
            if len(ba_data) < args.graphs or len(nba_data) < args.graphs:
                raise RuntimeError("Insufficient processed BA/NBA graphs for this experiment")

            graph_pairs = []
            for graph_id in range(args.graphs):
                ba_graph, nba_graph = ba_data[graph_id], nba_data[graph_id]
                checked_same_original_graph(ba_graph, nba_graph, raw_graphs[graph_id])
                graph_pairs.append((ba_graph, nba_graph))

            for seed in args.seeds:
                models = {}
                fps = {}
                for model_name in ("ba", "nba"):
                    torch.manual_seed(seed)
                    model = create_model().cpu()
                    model.eval()
                    models[model_name] = model
                    fps[model_name] = fingerprint(model)
                if fps["ba"] != fps["nba"]:
                    raise AssertionError(f"Mismatched weights at depth={depth}, seed={seed}")
                print(f"depth={depth} seed={seed} shared fingerprint={fps['ba']}", flush=True)
                signatures.append((depth, seed, fps["ba"]))

                for condition in args.conditions:
                    ref_name = condition.removeprefix("shared_")
                    for graph_id, (ba_graph, nba_graph) in enumerate(graph_pairs):
                        raw_graph = raw_graphs[graph_id]
                        n = raw_graph[0].shape[0]
                        targets = target_nodes(graph_id, n, args.targets_per_graph)
                        reference = ba_graph if ref_name == "ba" else nba_graph
                        print(f"  {condition} depth={depth} seed={seed} graph={graph_id} "
                              f"targets={len(targets)}", flush=True)
                        for model_name, graph in (("ba", ba_graph), ("nba", nba_graph)):
                            controlled = with_shared_pe(graph, reference)
                            # The chosen LapPE tensor is now identical for both models.
                            if not torch.allclose(controlled.EigVecs, reference.EigVecs, equal_nan=True):
                                raise AssertionError("LapPE control failed")
                            if not torch.allclose(controlled.EigVals, reference.EigVals, equal_nan=True):
                                raise AssertionError("LapPE eigenvalue control failed")
                            for target in targets:
                                distances = shortest_path_distances(raw_graph[2], n, target)
                                sensitivity = original_node_jacobian_norm(
                                    models[model_name], controlled, raw_graph, target
                                )
                                for source, (distance, strength) in enumerate(
                                    zip(distances, sensitivity.tolist())
                                ):
                                    if 0 <= distance <= args.max_distance:
                                        writer.writerow(dict(
                                            condition=condition, model=model_name, depth=depth,
                                            seed=seed, graph_id=graph_id, target=target,
                                            source=source, distance=distance,
                                            sensitivity=f"{strength:.12e}",
                                        ))
                        f.flush()
                del models

    manifest = (
        "Experiment C: controlled-LapPE random-initialization Jacobian sensitivity\n"
        f"graphs={args.graphs}\ntargets_per_graph={args.targets_per_graph}\n"
        f"seeds={args.seeds}\ndepths={args.depths}\nconditions={args.conditions}\n"
        f"max_distance={args.max_distance}\n"
        "model weights identical within each seed/depth; model.eval(); no training\n"
        "same original graphs/features/target sets; different BA/NBA transitions\n"
        "shared_ba: both models receive BA precomputed EigVals/EigVecs\n"
        "shared_nba: both models receive NBA precomputed EigVals/EigVecs\n"
        "authors' original encoder preserved, including known column-1 edge indexing\n"
        "IMPORTANT: shared LapPE is a controlled input ablation, not a standard paper model\n"
        "dependent target/source samples: do not treat pair rows as independent graphs\n"
        + "".join(f"depth={d},seed={s},fingerprint={fp}\n" for d, s, fp in signatures)
    )
    (args.output_dir / "run_manifest.txt").write_text(manifest)
    summarize(output_csv, args.output_dir)
    print(f"\nDone. Results saved to {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
