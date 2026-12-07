"""Check the U-turn rule on the path A - B - C (run from the repo root)."""
import os
import sys
from pathlib import Path

import torch
import dgl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "node_classification"))
from utils.datasets import Dataset

# Three nodes: A=0, B=1, C=2
# Directed edges A<->B and B<->C
src = torch.tensor([0, 1, 1, 2])
dst = torch.tensor([1, 0, 2, 1])

graph = dgl.graph((src, dst), num_nodes=3)
graph = dgl.add_self_loop(graph)

features = torch.eye(3)
labels = torch.tensor([0, 1, 0])

edge_src, edge_dst = graph.edges()

for mode in ("released", "strict"):
    # Remove the cached result so the current preprocessing code is tested
    cache = os.path.join("nbtm", f"exp1_three_node_v3_False_{mode}.pickle")
    if os.path.exists(cache):
        os.remove(cache)

    transformed, _, _ = Dataset.nbtm_processing(
        "exp1_three_node_v3",
        False,
        graph,
        features,
        labels,
        edge_mode=mode
    )

    t_src, t_dst = transformed.edges()

    reversals = []

    for i, j in zip(t_src.tolist(), t_dst.tolist()):

        # First edge: u -> v
        u = edge_src[i].item()
        v = edge_dst[i].item()

        # Second edge: v -> w
        assert edge_src[j].item() == v
        w = edge_dst[j].item()

        if w == u:
            reversals.append((u, v, w))

    print(f"\nMode: {mode}")
    print("Transitions:", transformed.num_edges())
    print("Immediate reversals:", len(reversals))

    if mode == "released":
        assert transformed.num_edges() == 17
        assert len(reversals) == 7

    if mode == "strict":
        assert transformed.num_edges() == 10
        assert len(reversals) == 0

print("\nAll tests passed!")
