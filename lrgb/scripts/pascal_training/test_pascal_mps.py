"""One NBA-GCN+LapPE MPS optimizer step using the full processed train split.
"""
import os as _os
import sys as _sys
from pathlib import Path as _Path

_LRGB = _Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(_LRGB))
_os.chdir(_LRGB)
from argparse import Namespace
from pathlib import Path
import sys
import time

import torch
import graphgps
from torch_geometric import seed_everything
from torch_geometric.data import Batch, InMemoryDataset
from torch_geometric.graphgym.config import cfg, set_cfg, load_cfg
from torch_geometric.graphgym.loss import compute_loss
from torch_geometric.graphgym.model_builder import create_model

CONFIG = Path('configs/reproduction/pascal_nba_gcn_lappe_full.yaml')
TRAIN = Path('datasets/VOCSuperpixels_lg/slic_compactness_30/edge_wt_only_coord/processed/train.pt')


def main():
    print('Python:', sys.executable, flush=True)
    print('PyTorch:', torch.__version__, flush=True)
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS is unavailable in this Python environment')
    for p in (CONFIG, TRAIN):
        if not p.is_file():
            raise FileNotFoundError(p)

    set_cfg(cfg)
    cfg.train.mode = 'standard'
    load_cfg(cfg, Namespace(cfg_file=str(CONFIG), opts=[]))
    seed_everything(0)
    cfg.device = 'mps'
    cfg.accelerator = 'mps' 
    print(f"Config: layers={cfg.gnn.layers_mp}, hidden={cfg.gnn.dim_inner}, "
          f"LapPE={cfg.posenc_LapPE.enable}", flush=True)

    print('Opening processed training tensors with memory mapping...', flush=True)
    start = time.perf_counter()
    data, slices = torch.load(TRAIN, map_location='cpu', mmap=True, weights_only=False)
    ds = InMemoryDataset(root=None)
    ds._data, ds.slices = data, slices
    assert len(ds) == 8498, f'Expected 8498 graphs, got {len(ds)}'
    graph = ds.get(0)
    del ds, data, slices
    print(f'Loaded one graph: nodes={graph.num_nodes}, edges={graph.num_edges}; '
          f'file open time={time.perf_counter() - start:.2f}s', flush=True)

    for key in ('EigVals', 'EigVecs', 'lg_node_idx', 'org_graph_size'):
        if key not in graph:
            raise RuntimeError(f'Missing necessary NBA/LapPE graph attribute: {key}')

    cfg.share.dim_in = int(graph.x.shape[-1])
    cfg.share.dim_out = 21  # PascalVOC-SP classes (same override used in local main.py)
    print('Building original configured NBA-GCN...', flush=True)
    model = create_model().to('mps')
    params = sum(p.numel() for p in model.parameters())
    print(f'Model trainable parameters: {params:,}', flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.optim.base_lr),
                                  weight_decay=float(cfg.optim.weight_decay))

    batch = Batch.from_data_list([graph])
    del graph
    batch.split = 'train'
    print('Moving first batch to MPS...', flush=True)
    batch = batch.apply(
        lambda tensor: tensor.float() if tensor.is_floating_point() else tensor
    )
    batch = batch.to('mps')
    model.train()
    optimizer.zero_grad(set_to_none=True)

    print('Forward pass...', flush=True)
    start = time.perf_counter()
    pred, true = model(batch)
    loss, _ = compute_loss(pred, true)  # Use the repo's real training loss.
    print(f'Prediction shape={tuple(pred.shape)}, labels shape={tuple(true.shape)}', flush=True)
    print(f'Loss={loss.detach().cpu().item():.6f}', flush=True)
    if not bool(torch.isfinite(loss).item()):
        raise RuntimeError('Loss is not finite')

    print('Backward pass...', flush=True)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads:
        raise RuntimeError('No model gradients were computed')
    if not all(bool(torch.isfinite(g).all().item()) for g in grads):
        raise RuntimeError('Non-finite gradients found')
    print('Optimizer step...', flush=True)
    optimizer.step()
    torch.mps.synchronize()
    print(f'Step duration: {time.perf_counter() - start:.2f}s', flush=True)
    if hasattr(torch.mps, 'current_allocated_memory'):
        print('MPS allocated memory:',
              f'{torch.mps.current_allocated_memory() / (1024 ** 3):.3f} GiB',
              flush=True)
    print('SUCCESS: one NBA-GCN+LapPE forward / loss / backward / optimizer step on MPS!', flush=True)
    print('Only one graph was used; no epoch was run and no weights were saved.', flush=True)


if __name__ == '__main__':
    main()
