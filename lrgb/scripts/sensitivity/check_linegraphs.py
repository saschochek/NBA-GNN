"""Count BA vs NBA line-graph transitions and check that NBA removes only immediate reversals."""
import os
import sys
from pathlib import Path

LRGB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LRGB))
os.chdir(LRGB)

import torch

base = Path("datasets")
suffix = "slic_compactness_30/edge_wt_only_coord/processed/train.pt"

paths = {
    "BA": base / "VOCSuperpixels_lg_bt" / suffix,
    "NBA": base / "VOCSuperpixels_lg" / suffix,
}

datasets = {}

for name, path in paths.items():
    data, slices = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    datasets[name] = (data, slices)

    num_graphs = len(slices["x"]) - 1
    num_states = int(slices["x"][1] - slices["x"][0])
    num_transitions = int(
        slices["edge_index"][1] - slices["edge_index"][0]
    )

    print(f"\n{name}")
    print("Graphs:", num_graphs)
    print("Directed-edge states in first graph:", num_states)
    print("Transitions in first graph:", num_transitions)

ba, ba_slices = datasets["BA"]
nba, nba_slices = datasets["NBA"]

assert torch.equal(ba.x, nba.x), "Different node features"
assert torch.equal(ba.y, nba.y), "Different labels"
assert torch.equal(
    ba.lg_node_idx, nba.lg_node_idx
), "Different original directed edges"

for split_idx in range(len(ba_slices["x"]) - 1):
    ba_edges = int(
        ba_slices["edge_index"][split_idx + 1]
        - ba_slices["edge_index"][split_idx]
    )
    nba_edges = int(
        nba_slices["edge_index"][split_idx + 1]
        - nba_slices["edge_index"][split_idx]
    )
    assert ba_edges >= nba_edges, "Unexpected transition counts"

print("\nVerification passed: shared states, features and labels.")
print("BA transition counts are >= NBA transition counts.")

ba_data, ba_slices = datasets["BA"]
nba_data, nba_slices = datasets["NBA"]

ba_end = int(ba_slices["edge_index"][1])
nba_end = int(nba_slices["edge_index"][1])
state_end = int(ba_slices["lg_node_idx"][1])

ba_edges = set(map(tuple, ba_data.edge_index[:, :ba_end].T.tolist()))
nba_edges = set(map(tuple, nba_data.edge_index[:, :nba_end].T.tolist()))

removed = ba_edges - nba_edges

assert nba_edges <= ba_edges, "NBA contains transitions absent from BA"

states = ba_data.lg_node_idx[:state_end]

for a, b in removed:
    u, v = states[a].tolist()
    w, z = states[b].tolist()

    assert v == w, "Not a valid consecutive-edge transition"
    assert u == z, "Removed transition is not immediate backtracking"

print("Removed transitions:", len(removed))
