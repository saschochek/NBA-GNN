from __future__ import annotations
import os as _os
import sys as _sys
from pathlib import Path as _Path

# Run from anywhere: import graphgps and resolve configs/, datasets/, results/ from lrgb/.
_LRGB = _Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(_LRGB))
_os.chdir(_LRGB)
import argparse
import json
import os
import pickle
from pathlib import Path

BASE = Path("datasets")
SUB = Path("slic_compactness_30/edge_wt_only_coord")
ORIGINAL = BASE / "VOCSuperpixels" / SUB / "processed"
STAGE = BASE / "VOCSuperpixels_lg_full_stage"
LIVE = BASE / "VOCSuperpixels_lg"
BACKUP = BASE / "VOCSuperpixels_lg_before_full_backup"
EXPECTED = {"train": 8498, "val": 1428, "test": 1429}


def load_processed(path: Path):
    import torch
    from torch_geometric.data import InMemoryDataset
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # Older torch
        loaded = torch.load(path, map_location="cpu")
    if not isinstance(loaded, (tuple, list)) or len(loaded) != 2:
        raise RuntimeError(f"Unexpected format at {path}: expected (data, slices)")
    data, slices = loaded
    dataset = InMemoryDataset(root=None)
    dataset._data, dataset.slices = data, slices
    return dataset, loaded


def validate_graph(graph, split, idx):
    required = ("x", "edge_index", "edge_attr", "y")
    for key in required:
        if getattr(graph, key, None) is None:
            raise ValueError(f"{split}[{idx}] missing {key}")
    x = graph.x.detach().cpu().to(dtype=__import__('torch').float)
    edge_attr = graph.edge_attr.detach().cpu().to(dtype=__import__('torch').float)
    edge_index = graph.edge_index.detach().cpu().long()
    y = graph.y.detach().cpu().long()
    if x.ndim != 2 or x.shape[1] != 14:
        raise ValueError(f"{split}[{idx}] x shape {tuple(x.shape)} expected [N,14]")
    if edge_attr.ndim != 2 or edge_attr.shape[1] != 1:
        raise ValueError(f"{split}[{idx}] edge_attr shape {tuple(edge_attr.shape)} expected [E,1]")
    if edge_index.shape != (2, edge_attr.shape[0]):
        raise ValueError(f"{split}[{idx}] edge_index and edge_attr inconsistent")
    if y.numel() != x.shape[0]:
        raise ValueError(f"{split}[{idx}] labels count inconsistent")
    if edge_index.numel() and (edge_index.min().item() < 0 or edge_index.max().item() >= x.shape[0]):
        raise ValueError(f"{split}[{idx}] invalid edge endpoints")
    return (x.contiguous().clone(), edge_attr.contiguous().clone(),
            edge_index.contiguous().clone(), y.contiguous().clone())


def prepare():
    if STAGE.exists():
        raise FileExistsError(f"Stage already exists: {STAGE}. Refusing to overwrite.")
    for split in EXPECTED:
        if not (ORIGINAL / f"{split}.pt").is_file():
            raise FileNotFoundError(ORIGINAL / f"{split}.pt")
    # A failed run leaves the stage in place, requiring inspection, never silent cleanup.
    raw = STAGE / SUB / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    counts = {}
    for split, expected in EXPECTED.items():
        print(f"\nReading complete original {split} split ...", flush=True)
        dataset, loaded = load_processed(ORIGINAL / f"{split}.pt")
        count = len(dataset)
        if count != expected:
            raise ValueError(f"{split}: found {count}, expected {expected}")
        tuples = []
        for idx in range(count):
            tuples.append(validate_graph(dataset[idx], split, idx))
            if (idx+1) % 1000 == 0:
                print(f"  {split}: {idx+1}/{count}", flush=True)
        dest = raw / f"{split}.pickle"
        with dest.open("xb") as f:
            pickle.dump(tuples, f, protocol=pickle.HIGHEST_PROTOCOL)
        counts[split] = count
        print(f"Saved {dest} ({count} graphs, {dest.stat().st_size/1e6:.1f} MB)", flush=True)
        del tuples, dataset, loaded
    with (STAGE / "full_dataset_manifest.json").open("x") as f:
        json.dump({"source": str(ORIGINAL), "mode": "all original graphs, original ordering",
                   "expected_counts": EXPECTED, "actual_counts": counts,
                   "transformation": "raw tuples only; original NBA loader still must process"}, f, indent=2)
    print("\nStage is ready. Run: python prepare_pascal_full_nba.py activate", flush=True)


def activate():
    if BACKUP.exists():
        raise FileExistsError(f"Backup exists: {BACKUP}. Refusing to overwrite.")
    if not LIVE.is_dir() or not STAGE.is_dir():
        raise RuntimeError(f"Missing live or staged directory. live={LIVE.exists()}, stage={STAGE.exists()}")
    manifest = STAGE / "full_dataset_manifest.json"
    if not manifest.is_file():
        raise RuntimeError("Stage manifest missing: cannot activate incomplete preparation")
    d = json.loads(manifest.read_text())
    if d.get("actual_counts") != EXPECTED:
        raise RuntimeError("Stage count manifest inconsistent")
    for split in EXPECTED:
        path = STAGE / SUB / "raw" / f"{split}.pickle"
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty staged raw file: {path}")
    if (STAGE / SUB / "processed").exists():
        raise RuntimeError("Stage already contains processed files; refusing unexpected activation")
    os.rename(LIVE, BACKUP)
    try:
        os.rename(STAGE, LIVE)
    except Exception:
        os.rename(BACKUP, LIVE)
        raise
    print(f"Full raw NBA dataset activated at: {LIVE / SUB / 'raw'}")
    print(f"Preserved previous NBA dataset in: {BACKUP}")
    print("No preprocessing/training has been run yet.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["prepare", "activate"])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        activate()

if __name__ == "__main__":
    main()
