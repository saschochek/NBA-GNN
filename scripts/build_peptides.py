"""Build Peptides-func / Peptides-struct as non-backtracking line graphs (_lg_bb).

Goal: fill in the step that is missing from the authors' loaders
(lrgb/graphgps/loader/dataset/peptides_*_lg_bb.py). Those classes download the
molecules but never convert them into line graphs, and the helper that does the
conversion (graph2linegraph.graph2LineGraph) is never called. This script runs
that helper on every molecule and writes the processed file the authors' classes
load, so their configs work without editing their code.

Each molecule then goes through:
  SMILES text -> molecule graph (OGB smiles2graph, rdkit)
              -> line graph with begrudging edges (authors' graph2LineGraph)
              -> sanity checks (shapes, no illegal U-turns, all bb edges present)

Run inside the nba-gnn-lrgb:cpu image (see Dockerfile.lrgb), from the repo root:
  docker run --rm -v "${PWD}:/repo" -w /repo nba-gnn-lrgb:cpu \
      python scripts/build_peptides.py --dataset func
Use --demo to print the line graph of ethanol, --limit N to only check N molecules.
"""
import argparse
import ast
import hashlib
import importlib.util
import sys
import urllib.request
from pathlib import Path

import pandas as pd
import torch
from ogb.utils import smiles2graph
from torch_geometric.data import Data, InMemoryDataset
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO / "lrgb" / "datasets"
SPLIT_MD5 = "5a0114bdadc80b94fc7ae974f13ef061"
STRUCT_TARGETS = [
    "Inertia_mass_a", "Inertia_mass_b", "Inertia_mass_c",
    "Inertia_valence_a", "Inertia_valence_b", "Inertia_valence_c",
    "length_a", "length_b", "length_c", "Spherocity", "Plane_best_fit",
]
# URLs, file names and MD5 hashes copied from the authors' dataset classes.
SPECS = {
    "func": dict(
        folder="peptides-functional_lg_bb",
        raw="peptide_multi_class_dataset.csv.gz",
        url="https://www.dropbox.com/s/ol2v01usvaxbsr8/peptide_multi_class_dataset.csv.gz?dl=1",
        md5="701eb743e899f4d793f0e13c8fa5a1b4",
        split="splits_random_stratified_peptide.pickle",
        split_url="https://www.dropbox.com/s/j4zcnx2eipuo0xz/splits_random_stratified_peptide.pickle?dl=1",
    ),
    "struct": dict(
        folder="peptides-structural_lg_bb",
        raw="peptide_structure_dataset.csv.gz",
        url="https://www.dropbox.com/s/464u3303eu2u4zp/peptide_structure_dataset.csv.gz?dl=1",
        md5="9786061a34298a0684150f2e4ff13f47",
        split="splits_random_stratified_peptide_structure.pickle",
        split_url="https://www.dropbox.com/s/9dfifzft1hqgow6/splits_random_stratified_peptide_structure.pickle?dl=1",
    ),
}


def load_graph2linegraph():
    """Import the authors' helper by file path (importing graphgps would load everything)."""
    path = REPO / "lrgb" / "graphgps" / "loader" / "dataset" / "graph2linegraph.py"
    spec = importlib.util.spec_from_file_location("graph2linegraph", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.graph2LineGraph


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def fetch(url, target, expected_md5):
    """Download once, then always verify the MD5 hash the authors pinned."""
    if not target.exists():
        print(f"Downloading {target.name} ...", flush=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request) as response:
            target.write_bytes(response.read())
    actual = md5(target)
    if actual != expected_md5:
        sys.exit(f"MD5 mismatch for {target}: got {actual}, expected {expected_md5}. "
                 "The link may be dead or changed; place the right file there by hand.")


def to_line_graph(smiles, graph2LineGraph):
    g = smiles2graph(smiles)
    x = torch.from_numpy(g["node_feat"]).long()
    edge_index = torch.from_numpy(g["edge_index"]).long()
    edge_attr = torch.from_numpy(g["edge_feat"]).long()
    lg_x, lg_edges, lg_edge_attr, _, _ = graph2LineGraph(x, edge_index, edge_attr)
    return x, edge_index, lg_x, lg_edges, lg_edge_attr


def check(x, edge_index, lg_x, lg_edges, lg_edge_attr):
    """Count what each line-graph edge (u->v) => (v->w) is, molecule by molecule."""
    src, dst = lg_edges[:, 0], lg_edges[:, 1]
    u, v = edge_index[0, src], edge_index[1, src]
    v2, w = edge_index[0, dst], edge_index[1, dst]
    degree = torch.bincount(edge_index[0], minlength=x.size(0))
    u_turn = (w == u) & (src != dst)
    at_leaf = degree[v] == 1
    # Known quirk of graph2LineGraph: in a detached two-atom fragment (e.g. "CO"),
    # both atoms are leaves and each edge gets paired with itself instead of its reverse.
    self_loop = (src == dst) & (degree[u] == 1) & (degree[v] == 1)
    attr_wrong = (lg_edge_attr[:, :9] != x[v]).any(dim=1)
    return {
        "bad shape": int(lg_x.size(1) != 21 or lg_edge_attr.size(1) != 15),
        "broken chain": int(((v != v2) & ~self_loop).sum()),
        "illegal U-turn": int((u_turn & ~at_leaf).sum()),
        "nb edges": int((~u_turn & ~self_loop).sum()),
        "nb edges expected": int((degree * (degree - 1)).sum()),
        "bb edges": int((u_turn & at_leaf).sum()),
        "bb self-loops (2-atom quirk)": int(self_loop.sum()),
        "leaf atoms": int((degree == 1).sum()),
        "molecules with quirk": int(self_loop.any()),
        "edge attr atom mismatch": int((attr_wrong & ~self_loop).sum()),
        "quirk edge attr mismatch": int((attr_wrong & self_loop).sum()),
    }


def demo(graph2LineGraph):
    """Ethanol C-C-O: 3 atoms, 2 bonds, 4 directed edges; both ends are leaves."""
    x, edge_index, lg_x, lg_edges, _ = to_line_graph("CCO", graph2LineGraph)
    names = {0: "C0", 1: "C1", 2: "O2"}
    edge_name = [f"{names[int(a)]}->{names[int(b)]}" for a, b in edge_index.T]
    print("Directed edges (= line-graph nodes):", ", ".join(edge_name))
    print("Line-graph edges:")
    for a, b in lg_edges.tolist():
        kind = "begrudging U-turn" if edge_index[1, b] == edge_index[0, a] else "non-backtracking"
        print(f"  {edge_name[a]:>7} => {edge_name[b]:<7} {kind}")


def build(name, limit, graph2LineGraph):
    spec = SPECS[name]
    folder = DATASET_DIR / spec["folder"]
    raw_path = folder / "raw" / spec["raw"]
    fetch(spec["url"], raw_path, spec["md5"])
    fetch(spec["split_url"], folder / spec["split"], SPLIT_MD5)
    (folder / spec["md5"]).touch()  # release tag the authors' class looks for

    df = pd.read_csv(raw_path)
    if name == "struct":  # same z-score normalisation as the authors' class
        df.loc[:, STRUCT_TARGETS] = df.loc[:, STRUCT_TARGETS].apply(
            lambda col: (col - col.mean()) / col.std(), axis=0)
    rows = df if limit is None else df.head(limit)

    totals, data_list = {}, []
    for i, smiles in enumerate(tqdm(rows["smiles"], desc=f"peptides-{name}")):
        x, edge_index, lg_x, lg_edges, lg_edge_attr = to_line_graph(smiles, graph2LineGraph)
        for key, value in check(x, edge_index, lg_x, lg_edges, lg_edge_attr).items():
            totals[key] = totals.get(key, 0) + value
        if name == "func":
            y = torch.tensor([ast.literal_eval(df["labels"].iloc[i])], dtype=torch.float)
        else:
            y = torch.tensor([df.iloc[i][STRUCT_TARGETS].to_numpy(dtype=float)], dtype=torch.float)
        data = Data(x=lg_x, edge_index=lg_edges.T.contiguous(), edge_attr=lg_edge_attr, y=y)
        data.num_nodes = lg_x.size(0)
        data_list.append(data)

    print(f"\nChecks over {len(rows)} molecules:")
    for key, value in totals.items():
        print(f"  {key:<28}{value}")
    failed = (totals["bad shape"] or totals["broken chain"] or totals["illegal U-turn"]
              or totals["nb edges"] != totals["nb edges expected"]
              or totals["bb edges"] + totals["bb self-loops (2-atom quirk)"] != totals["leaf atoms"])
    if failed:
        sys.exit("FAILED: the line graph is not what the paper describes; nothing saved.")
    if totals["edge attr atom mismatch"]:
        print("WARNING: some line-graph edges carry the wrong middle-atom features.")
    if totals["bb self-loops (2-atom quirk)"]:
        print("NOTE: kept the authors' self-loop quirk for two-atom fragments (faithful reproduction).")

    if limit is not None:
        print("--limit given: checks only, nothing saved.")
        return
    processed = folder / "processed" / "geometric_data_processed.pt"
    processed.parent.mkdir(parents=True, exist_ok=True)
    torch.save(InMemoryDataset.collate(data_list), processed)
    print(f"Saved {len(data_list)} line graphs to {processed.relative_to(REPO)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", choices=["func", "struct", "both"], default="func")
    parser.add_argument("--limit", type=int, help="Only check the first N molecules; save nothing.")
    parser.add_argument("--demo", action="store_true", help="Print ethanol's line graph and exit.")
    args = parser.parse_args()

    graph2LineGraph = load_graph2linegraph()
    if args.demo:
        demo(graph2LineGraph)
        return
    for name in (["func", "struct"] if args.dataset == "both" else [args.dataset]):
        build(name, args.limit, graph2LineGraph)


if __name__ == "__main__":
    main()
