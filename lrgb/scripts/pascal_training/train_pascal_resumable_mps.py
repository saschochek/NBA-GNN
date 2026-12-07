"""NBA-GCN + LapPE PascalVOC-SP training for MPS."""
from __future__ import annotations
import os as _os
import sys as _sys
from pathlib import Path as _Path

_LRGB = _Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(_LRGB))
_os.chdir(_LRGB)
import argparse
import gc
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import graphgps 
from torch_geometric import seed_everything
from torch_geometric.data import Batch, InMemoryDataset
from torch_geometric.data.separate import separate
from torch_geometric.graphgym.config import cfg, load_cfg, set_cfg
from torch_geometric.graphgym.loss import compute_loss
from torch_geometric.graphgym.model_builder import create_model
from graphgps.optimizer.extra_optimizers import get_cosine_schedule_with_warmup

DEFAULT_CONFIG = Path('configs/reproduction/pascal_nba_gcn_lappe_full.yaml')
DATA = Path('datasets/VOCSuperpixels_lg/slic_compactness_30/edge_wt_only_coord/processed')
EXPECTED = {'train': 8498, 'val': 1428, 'test': 1429}
GIB = 1024**3


def memory():
    return (torch.mps.current_allocated_memory() / GIB,
            torch.mps.driver_allocated_memory() / GIB)


def cpu_copy(value):
    """Copy an optimizer/state tree to CPU for a portable checkpoint."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(v) for v in value)
    return value


def rng_snapshot():
    snap = {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state()}
    if hasattr(torch.mps, 'get_rng_state'):
        snap['mps'] = torch.mps.get_rng_state().cpu()
    else:
        raise RuntimeError('This script requires torch.mps.get_rng_state for exact RNG resume')
    return snap


def rng_restore(snap):
    random.setstate(snap['python'])
    np.random.set_state(snap['numpy'])
    torch.set_rng_state(snap['torch'])
    torch.mps.set_rng_state(snap['mps'])


def atomic_save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_split(split):
    path = DATA / (split + '.pt')
    if not path.is_file():
        raise FileNotFoundError(path)
    data, slices = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    ds = InMemoryDataset(root=None)
    ds._data, ds.slices = data, slices
    if len(ds) != EXPECTED[split]:
        raise AssertionError(f'{split} has {len(ds)} graphs; expected {EXPECTED[split]}')
    return ds


def extract(ds, i):
    return separate(cls=ds._data.__class__, batch=ds._data,
                    idx=int(i), slice_dict=ds.slices, decrement=False)


def make_batch(ds, ids, phase):
    graphs = [extract(ds, i) for i in ids]
    batch = Batch.from_data_list(graphs)
    batch.split = phase
    batch = batch.apply(lambda x: x.float() if x.is_floating_point() else x)
    return batch.to('mps')


def setup(config, seed):
    set_cfg(cfg)
    cfg.train.mode = 'standard' 
    load_cfg(cfg, argparse.Namespace(cfg_file=str(config), opts=[]))
    if not torch.backends.mps.is_available():
        raise RuntimeError('Apple MPS is unavailable')
    if str(cfg.optim.optimizer).lower() != 'adamw' or cfg.optim.scheduler != 'cosine_with_warmup':
        raise RuntimeError('Expected released AdamW + cosine_with_warmup YAML')
    if not cfg.posenc_LapPE.enable or int(cfg.posenc_LapPE.eigen.max_freqs) != 10:
        raise RuntimeError('Expected LapPE with 10 frequencies')
    if int(cfg.gnn.layers_mp) != 10 or int(cfg.gnn.dim_inner) != 198:
        raise RuntimeError('Expected released 10-layer, 198-dimensional NBA-GCN config')
    if int(cfg.optim.batch_accumulation) != 1:
        raise RuntimeError('This trainer supports batch_accumulation=1 only; original setting must match')
    if cfg.metric_best != 'f1' or cfg.metric_agg != 'argmax' or int(cfg.train.eval_period) != 1:
        raise RuntimeError('Expected validation F1 / argmax selection and eval every epoch')
    seed_everything(seed)
    cfg.device = cfg.accelerator = 'mps'
    ds = load_split('train')
    first = extract(ds, 0)
    cfg.share.dim_in = int(first.x.shape[-1])
    cfg.share.dim_out = 21
    del first, ds
    model = create_model().to('mps')
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.optim.base_lr),
                                   weight_decay=float(cfg.optim.weight_decay))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(cfg.optim.num_warmup_epochs),
        num_training_steps=int(cfg.optim.max_epoch))
    return model, optimizer, scheduler


def new_state(seed, batch_size, config_hash):
    return {
        'version': 1, 'seed': seed, 'batch_size': batch_size,
        'config_hash': config_hash, 'phase': 'train', 'epoch': 0,
        'cursor': 0, 'order': None,
        'best_val_f1': -1.0, 'best_epoch': -1,
        'metrics': {'loss_weighted': 0.0, 'count': 0, 'confusion': torch.zeros(21, 21, dtype=torch.long)},
    }


def reset_metrics():
    return {'loss_weighted': 0.0, 'count': 0,
            'confusion': torch.zeros(21, 21, dtype=torch.long)}


def update_metrics(state, loss_value, truth, predicted):
    n = int(truth.numel())
    state['metrics']['count'] += n
    state['metrics']['loss_weighted'] += float(loss_value) * n
    bins = torch.bincount(truth * 21 + predicted, minlength=21 * 21)
    state['metrics']['confusion'] += bins.reshape(21, 21)


def metric_values(m):
    mat = m['confusion'].double()
    tp = mat.diag()
    actual = mat.sum(dim=1)
    predicted = mat.sum(dim=0)
    active = (actual + predicted) > 0  # sklearn's default labels=union(y_true,y_pred)
    f1 = (2 * tp) / (actual + predicted).clamp(min=1)
    macro = float(f1[active].mean()) if bool(active.any()) else 0.0
    return {'loss': m['loss_weighted'] / max(1, m['count']),
            'macro_f1': macro,
            'accuracy': float(tp.sum() / mat.sum()) if int(mat.sum()) else 0.0,
            'nodes': int(m['count'])}


def append_log(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf8') as f:
        f.write(json.dumps(record, sort_keys=True) + '\n')


def checkpoint_payload(state, model, optim, scheduler):
    return {'progress': state,
            'model': cpu_copy(model.state_dict()),
            'optimizer': cpu_copy(optim.state_dict()),
            'scheduler': scheduler.state_dict(),
            'rng': rng_snapshot()}


def worker(args):
    if not args.config.is_file():
        raise FileNotFoundError(args.config)
    config_hash = hashlib.sha256(args.config.read_bytes()).hexdigest()
    run_dir = args.out / f'seed_{args.seed}'
    state_path = run_dir / 'latest.pt'
    best_path = run_dir / 'best_model.pt'
    log_path = run_dir / 'epochs.jsonl'

    model, optim, scheduler = setup(args.config, args.seed)
    if state_path.exists():
        saved = torch.load(state_path, map_location='cpu', weights_only=False)
        state = saved['progress']
        for k, value in [('seed', args.seed), ('batch_size', args.batch_size),
                         ('config_hash', config_hash)]:
            if state[k] != value:
                raise RuntimeError(f'Checkpoint {k}={state[k]!r}, requested={value!r}. '
                                   'Do not change training configuration when resuming.')
        model.load_state_dict(saved['model'])
        optim.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        rng_restore(saved['rng'])
        print(f"RESUME: seed={args.seed}, epoch={state['epoch']+1}, "
              f"phase={state['phase']}, cursor={state['cursor']}", flush=True)
    else:
        state = new_state(args.seed, args.batch_size, config_hash)
        print(f'NEW RUN seed={args.seed}; model params={sum(p.numel() for p in model.parameters()):,}', flush=True)

    if state['phase'] == 'done':
        print('DONE: run already completed; no work needed', flush=True)
        return

    if state['phase'] == 'train' and state['order'] is None:
        state['order'] = torch.randperm(EXPECTED['train']).tolist()

    if state['phase'] == 'test':
        model.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=False)['model'])

    phase = state['phase']
    indices = state['order'] if phase == 'train' else list(range(EXPECTED[phase]))
    ds = load_split(phase)
    steps = 0
    first_step_at = time.perf_counter()
    stop = False

    while state['cursor'] < len(indices) and steps < args.chunk_batches:
        if memory()[1] >= args.max_driver_gib:
            raise RuntimeError(f'MPS driver already exceeded threshold before step {steps+1}. '
                               'Reduce --chunk-batches or --batch-size.')
        chosen = indices[state['cursor']:state['cursor'] + args.batch_size]
        batch = make_batch(ds, chosen, phase)
        model.train(phase == 'train')
        if phase == 'train':
            optim.zero_grad(set_to_none=True)
            outputs, true = model(batch)
            loss, scores = compute_loss(outputs, true)
            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            if cfg.optim.clip_grad_norm:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
        else:
            with torch.no_grad():
                outputs, true = model(batch)
                loss, scores = compute_loss(outputs, true)
        # Match repo logger: use its pred_score (not necessarily raw outputs).
        truth_cpu = true.detach().view(-1).long().cpu()
        predicted_cpu = scores.detach().argmax(dim=-1).view(-1).long().cpu()
        if truth_cpu.numel() != predicted_cpu.numel():
            raise RuntimeError('Prediction/label size mismatch')
        update_metrics(state, float(loss.detach().item()), truth_cpu, predicted_cpu)
        state['cursor'] += len(chosen)
        steps += 1
        del batch, outputs, true, loss, scores, truth_cpu, predicted_cpu
        if phase == 'train':
            optim.zero_grad(set_to_none=True)
        gc.collect()
        torch.mps.synchronize()
        if args.clear_cache:
            torch.mps.empty_cache()
            torch.mps.synchronize()
        alloc, driver = memory()
        print(f"seed={args.seed} epoch={state['epoch']+1}/{cfg.optim.max_epoch} "
              f"{phase} {state['cursor']}/{len(indices)} "
              f"mps={alloc:.2f}/{driver:.2f} GiB", flush=True)
        if driver >= args.max_driver_gib:
            print('MEMORY SAFETY: checkpointing and restarting now', flush=True)
            stop = True
            break

    if state['cursor'] >= len(indices):
        record = {'seed': args.seed, 'epoch': state['epoch']+1,
                  'phase': phase, **metric_values(state['metrics']),
                  'elapsed_chunk_seconds': round(time.perf_counter()-first_step_at, 2)}
        if phase == 'val' and record['macro_f1'] > state['best_val_f1']:
            state['best_val_f1'] = record['macro_f1']
            state['best_epoch'] = state['epoch']+1
            atomic_save({'model': cpu_copy(model.state_dict()),
                         'epoch': state['best_epoch'], 'val_macro_f1': state['best_val_f1']}, best_path)
            print(f"NEW BEST: epoch {state['best_epoch']}, val F1={state['best_val_f1']:.6f}", flush=True)
        append_log(log_path, record)
        print('FINISHED PHASE:', json.dumps(record), flush=True)
        state['metrics'] = reset_metrics()
        state['cursor'] = 0
        if phase == 'train':
            state['phase'] = 'val'
            state['order'] = None
        elif phase == 'val':
            scheduler.step()
            state['epoch'] += 1
            if state['epoch'] >= int(cfg.optim.max_epoch):
                state['phase'] = 'test'
            else:
                state['phase'] = 'train'
                state['order'] = torch.randperm(EXPECTED['train']).tolist()
        else:
            state['phase'] = 'done'
            print(f"DONE: best epoch={state['best_epoch']}, best val F1={state['best_val_f1']:.6f}, "
                  f"test F1={record['macro_f1']:.6f}", flush=True)

    atomic_save(checkpoint_payload(state, model, optim, scheduler), state_path)
    print(f"CHECKPOINT: {state_path}; next phase={state['phase']}, "
          f"cursor={state['cursor']}; memory_stop={stop}", flush=True)


def parent(args):
    if not args.config.is_file():
        raise FileNotFoundError(args.config)
    for split in EXPECTED:
        if not (DATA / (split + '.pt')).is_file():
            raise FileNotFoundError(DATA / (split + '.pt'))
    run_dir = args.out / f'seed_{args.seed}'
    run_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    print(f'RUN: seed={args.seed}, batch={args.batch_size}, chunk={args.chunk_batches}, '
          f'config={args.config}, output={run_dir}', flush=True)
    while args.max_chunks is None or n < args.max_chunks:
        cmd = [sys.executable, str(Path(__file__).resolve()), '--worker',
               '--seed', str(args.seed), '--batch-size', str(args.batch_size),
               '--chunk-batches', str(args.chunk_batches),
               '--max-driver-gib', str(args.max_driver_gib),
               '--config', str(args.config.resolve()), '--out', str(args.out.resolve())]
        if args.clear_cache:
            cmd.append('--clear-cache')
        result = subprocess.run(cmd, check=False)
        if result.returncode:
            raise SystemExit(f'Worker exited with code {result.returncode}. '
                             'Inspect the last traceback; saved checkpoints remain intact.')
        n += 1
        saved = torch.load(run_dir / 'latest.pt', map_location='cpu', weights_only=False)
        state = saved['progress']
        del saved
        if state['phase'] == 'done':
            print(f'RUN COMPLETE: seed {args.seed}. See {run_dir / "epochs.jsonl"}', flush=True)
            return
    print(f'PILOT STOP: completed {n} worker chunks. Resume with identical options '
          f'and omit --max-chunks.', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--chunk-batches', type=int, default=4,
                   help='Maximum optimizer/eval steps per subprocess; 4 is conservative')
    p.add_argument('--max-driver-gib', type=float, default=10.0)
    p.add_argument('--max-chunks', type=int, default=None,
                   help='For a PILOT only, stop parent after N subprocess chunks')
    p.add_argument('--clear-cache', action='store_true',
                   help='Optional per-step cache cleanup; not sufficient alone for MPS growth')
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--out', type=Path, default=Path('results/pascal_resumable_mps'))
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.batch_size < 1 or a.batch_size > 30:
        p.error('batch size must be in [1,30]')
    if a.chunk_batches < 1:
        p.error('--chunk-batches must be positive')
    if a.max_chunks is not None and a.max_chunks < 1:
        p.error('--max-chunks must be positive')
    if not torch.backends.mps.is_available():
        p.error('MPS is unavailable')
    if a.worker:
        worker(a)
    else:
        parent(a)


if __name__ == '__main__':
    main()
