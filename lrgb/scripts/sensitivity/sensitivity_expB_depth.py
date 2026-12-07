"""Experiment B: BA-GCN vs NBA-GCN sensitivity across network depths."""

import os
import sys
from pathlib import Path

LRGB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LRGB))
os.chdir(LRGB)

import argparse
import csv
import hashlib
import pickle
import random
from collections import deque
from pathlib import Path

import torch
import graphgps 
from torch_geometric.data import Batch
from torch_geometric.graphgym.config import cfg, set_cfg, load_cfg
from torch_geometric.graphgym.loader import create_loader
from torch_geometric.graphgym.model_builder import create_model

DATASET_SUBDIR = Path("slic_compactness_30/edge_wt_only_coord")
RAW_SOURCE = Path("datasets/VOCSuperpixels_lg") / DATASET_SUBDIR / "raw/train.pickle"
PAIR_FIELDS = ["model", "depth", "seed", "graph_id", "target", "source", "distance", "sensitivity"]


def fingerprint(model):
    sha = hashlib.sha256()
    for name, value in model.state_dict().items():
        t = value.detach().cpu().contiguous()
        sha.update(name.encode("utf-8"))
        sha.update(str(tuple(t.shape)).encode("utf-8"))
        sha.update(str(t.dtype).encode("utf-8"))
        sha.update(t.numpy().tobytes())
    return sha.hexdigest()


def shortest_path_distances(original_edge_index, num_nodes, target):
    adjacent = [[] for _ in range(num_nodes)]
    for u, v in original_edge_index.t().tolist():
        adjacent[u].append(v)
        adjacent[v].append(u)
    dist = [-1] * num_nodes
    dist[target] = 0
    queue = deque([target])
    while queue:
        u = queue.popleft()
        for v in adjacent[u]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist


def initialize_graphgym(model_name, seed, depth):
    set_cfg(cfg)
    cfg.train.mode = "standard"  # Set before loading the author's YAML.
    config = f"configs/my_experiment/pascal_{model_name}.yaml"
    if not Path(config).is_file():
        raise FileNotFoundError(config)
    load_cfg(cfg, argparse.Namespace(cfg_file=config, opts=[]))
    cfg.device = "cpu"
    cfg.accelerator = "cpu"
    cfg.seed = seed
    cfg.gnn.layers_mp = depth  # Depth changes architecture; all other settings stay fixed.
    loaders = create_loader()
    cfg.share.dim_out = 21  # Pilot subsets may omit some PascalVOC-SP classes.
    return loaders[0].dataset


def target_nodes(graph_id, num_nodes, count):
    """Identical targets for both models AND every seed."""
    if count <= 0 or count >= num_nodes:
        return list(range(num_nodes))
    rng = random.Random(graph_id)  # Deliberately independent of model and seed.
    return sorted(rng.sample(range(num_nodes), count))


def original_node_jacobian_norm(model, processed_graph, original_graph, target):
    """Return per-original-source-node Frobenius norms, all 21x14 derivatives."""
    raw_x, raw_edge_attr, raw_edge_index, _ = original_graph
    x = raw_x.float().detach().clone().requires_grad_(True)
    state_edges = processed_graph.lg_node_idx.long()
    original_edges = raw_edge_index.long()
    if not torch.equal(state_edges.t(), original_edges):
        raise AssertionError("Raw directed-edge order differs from processed line graph")
    if processed_graph.x.shape[0] != original_edges.shape[1]:
        raise AssertionError("Unexpected number of line-graph states")

    graph = processed_graph.clone()
    graph.x = torch.cat(
        [raw_edge_attr.float(), x[state_edges[:, 0]], x[state_edges[:, 1]]],
        dim=1,
    )
    if graph.x.shape[1] != 29:
        raise AssertionError(f"Expected 29 input features; got {graph.x.shape[1]}")
    batch = Batch.from_data_list([graph])
    batch.split = "test"
    logits, _ = model(batch)
    if logits.shape != (x.shape[0], 21):
        raise AssertionError(f"Unexpected output shape: {tuple(logits.shape)}")

    squared = torch.zeros(x.shape[0], dtype=x.dtype)
    for c in range(21):
        grad = torch.autograd.grad(
            logits[target, c], x, retain_graph=(c < 20), create_graph=False
        )[0]
        squared += grad.square().sum(dim=1)
    norms = squared.sqrt().detach()
    if not torch.isfinite(norms).all():
        raise FloatingPointError("Non-finite sensitivity encountered")
    return norms


def summarize(raw_csv, output_dir):
    # Summaries deliberately average within target/distance *before* averaging
    # over targets, so nodes at populous distances do not dominate by pair count.
    import pandas as pd

    df = pd.read_csv(raw_csv)
    if df.empty:
        raise RuntimeError("No source/target pairs were written")
    target_summary = (
        df.groupby(["model", "depth", "seed", "graph_id", "target", "distance"], as_index=False)
        .agg(mean_sensitivity=("sensitivity", "mean"),
             median_sensitivity=("sensitivity", "median"),
             n_sources=("sensitivity", "size"))
    )
    target_summary.to_csv(output_dir / "target_distance_summary.csv", index=False)
    summary = (
        target_summary.groupby(["model", "depth", "seed", "distance"], as_index=False)
        .agg(mean_sensitivity=("mean_sensitivity", "mean"),
             median_target_mean=("mean_sensitivity", "median"),
             n_targets=("mean_sensitivity", "size"))
    )
    summary.to_csv(output_dir / "distance_summary.csv", index=False)
    print("\nMean sensitivity (averaging targets equally):")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.5e}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", type=int, default=4,
                        help="Number of ordered training graphs (0 = all available)")
    parser.add_argument("--targets-per-graph", type=int, default=10,
                        help="Original target nodes per graph (0 = all nodes)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--depths", type=int, nargs="+", default=[2, 4, 6, 8, 10],
                        help="Numbers of message-passing layers (same for BA and NBA)")
    parser.add_argument("--max-distance", type=int, default=10)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/sensitivity_expB"))
    parser.add_argument("--num-threads", type=int, default=6)
    args = parser.parse_args()
    if args.graphs < 0 or args.targets_per_graph < 0 or args.max_distance < 0:
        parser.error("--graphs, --targets-per-graph and --max-distance must be >= 0")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must not contain duplicates")
    if not args.depths or any(d < 1 for d in args.depths) or len(set(args.depths)) != len(args.depths):
        parser.error("--depths must be positive distinct integers")
    torch.set_num_threads(args.num_threads)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with RAW_SOURCE.open("rb") as f:
        raw_graphs = pickle.load(f)
    if not raw_graphs:
        raise RuntimeError("No raw original graphs available")
    requested_graphs = min(args.graphs or len(raw_graphs), len(raw_graphs))
    print(f"Requested {requested_graphs} graphs; depths={args.depths}; seeds={args.seeds}; "
          f"targets/graph={args.targets_per_graph}", flush=True)

    raw_csv = args.output_dir / "pair_sensitivity.csv"
    fingerprints = {}
    with raw_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=PAIR_FIELDS)
        writer.writeheader()

        for depth in args.depths:
            print(f"\n========== DEPTH {depth} ==========", flush=True)
            for model_name in ("ba", "nba"):
                dataset = initialize_graphgym(model_name, args.seeds[0], depth)
                graph_count = min(requested_graphs, len(dataset))
                if graph_count != requested_graphs:
                    raise RuntimeError(
                        f"{model_name}: only {len(dataset)} processed graphs available; "
                        f"requested {requested_graphs}"
                    )
                print(f"{model_name.upper()}: {graph_count} processed graphs", flush=True)

                for seed in args.seeds:
                    cfg.seed = seed
                    cfg.gnn.layers_mp = depth
                    # Dataset loading may consume RNG state, so reset it here.
                    torch.manual_seed(seed)
                    model = create_model().cpu()
                    model.eval()
                    fp = fingerprint(model)
                    fingerprints[(depth, model_name, seed)] = fp
                    print(f"depth={depth} {model_name.upper()} seed={seed} fingerprint={fp}", flush=True)
                    if model_name == "nba" and fp != fingerprints[(depth, "ba", seed)]:
                        raise AssertionError(
                            f"BA/NBA initial weights differ at depth={depth}, seed={seed}"
                        )

                    for graph_id in range(graph_count):
                        graph = dataset[graph_id]
                        original = raw_graphs[graph_id]
                        num_nodes = original[0].shape[0]
                        targets = target_nodes(graph_id, num_nodes, args.targets_per_graph)
                        print(f"  depth={depth} {model_name.upper()} seed={seed} "
                              f"graph={graph_id} nodes={num_nodes} targets={len(targets)}", flush=True)

                        for target in targets:
                            distances = shortest_path_distances(original[2], num_nodes, target)
                            sensitivity = original_node_jacobian_norm(
                                model, graph, original, target
                            )
                            for source, (distance, strength) in enumerate(
                                zip(distances, sensitivity.tolist())
                            ):
                                if 0 <= distance <= args.max_distance:
                                    writer.writerow(dict(
                                        model=model_name, depth=depth, seed=seed,
                                        graph_id=graph_id, target=target, source=source,
                                        distance=distance, sensitivity=f"{strength:.12e}",
                                    ))
                        stream.flush()
                    del model

    manifest = args.output_dir / "run_manifest.txt"
    manifest.write_text(
        "Experiment B: BA/NBA full-Jacobian sensitivity versus depth at random initialization\n"
        f"graph_count={requested_graphs}\n"
        f"targets_per_graph={args.targets_per_graph}\n"
        f"depths={args.depths}\n"
        f"seeds={args.seeds}\n"
        f"max_distance={args.max_distance}\n"
        "original_node_features=14; output_classes=21\n"
        "feature_encoder=authors' released code (indexing unchanged)\n"
        "LapPE=native per architecture, not controlled between BA/NBA\n"
        "model_eval_mode=True; no checkpoint loading; no training\n"
        "original_graph_distances=undirected shortest paths\n"
        "target_sampling=python.Random(graph_id), shared across depths, seeds, models\n"
        "note=distances beyond a model's receptive field can have exactly zero Jacobian\n"
        + "".join(f"fingerprint_depth{d}_{m}_seed{s}={fp}\n"
                  for (d, m, s), fp in fingerprints.items())
    )
    summarize(raw_csv, args.output_dir)
    print(f"\nDone. Files saved in {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
