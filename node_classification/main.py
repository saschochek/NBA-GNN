import argparse
import hashlib
from pathlib import Path

from tqdm import tqdm

import torch
from torch.cuda.amp import autocast, GradScaler

from model.model import Model
from utils.datasets import Dataset
from utils.utils import Logger, get_parameter_groups, get_lr_scheduler_with_warmup


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--name', type=str, default=None, help='Experiment name. If None, model name is used.')
    parser.add_argument('--save_dir', type=str, default='results2', help='Base directory for saving information.')
    parser.add_argument('--dataset', type=str, default='cora', choices=['cora', 'citeseer', 'pubmed', 'texas', 'wisconsin', 'cornell'])

    # model architecture
    parser.add_argument('--model', type=str, default='GCN', choices=['GCN', 'SAGE', 'GAT', 'gated_GCN'])
    parser.add_argument('--nbtm', action='store_true', help='Apply non-backtracking architecture')
    parser.add_argument('--strict-nbtm', action='store_true',
                        help='Exclude immediate reversals in the edge-based architecture')
    parser.add_argument('--allow-leaf-reversals', action='store_true',
                        help='Allow immediate reversals at nodes with one outgoing non-self neighbor')
    parser.add_argument('--PE', action='store_true', help='Apply Laplacian positional encoding')
    parser.add_argument('--PE_k', type=int, default=5)
    parser.add_argument('--num_layers', type=int, default=5)
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--hidden_dim_multiplier', type=float, default=1)
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--normalization', type=str, default='LayerNorm', choices=['None', 'LayerNorm', 'BatchNorm'])
    parser.add_argument('--gated_n_steps', type=int, default=3)

    # regularization
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--weight_decay', type=float, default=0)

    # training parameters
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--num_steps', type=int, default=1000)
    parser.add_argument('--num_warmup_steps', type=int, default=None,
                        help='If None, warmup_proportion is used instead.')
    parser.add_argument('--warmup_proportion', type=float, default=0, help='Only used if num_warmup_steps is None.')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--seed-per-split', action='store_true',
                        help='Seed each split independently and record initial weight hashes')

    # node feature augmentation
    parser.add_argument('--use_sgc_features', default=False, action='store_true')
    parser.add_argument('--use_identity_features', default=False, action='store_true')
    parser.add_argument('--use_adjacency_features', default=False, action='store_true')
    parser.add_argument('--do_not_use_original_features', default=False, action='store_true')

    parser.add_argument('--num_runs', type=int, default=10)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--amp', default=False, action='store_true')
    parser.add_argument('--verbose', default=False, action='store_true')

    args = parser.parse_args()
    if args.strict_nbtm and not args.nbtm:
        parser.error('--strict-nbtm requires --nbtm')
    if args.allow_leaf_reversals and not args.strict_nbtm:
        parser.error('--allow-leaf-reversals requires --strict-nbtm')

    if args.name is None:
        args.name = args.model

    return args

def train_step(model, dataset, optimizer, scheduler, scaler, amp=False):
    model.train()

    with autocast(enabled=amp):
        logits = model(dataset)
        loss = dataset.loss_fn(input=logits[dataset.train_idx], target=dataset.labels[dataset.train_idx])

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()
    scheduler.step()


@torch.no_grad()
def evaluate(model, dataset, amp=False):
    model.eval()

    with autocast(enabled=amp):
        logits = model(dataset)
    metrics = dataset.compute_metrics(logits)

    return metrics


def main():
    args = get_args()

    torch.manual_seed(args.seed)

    dataset = Dataset(name=args.dataset,
                      add_self_loops=True, 
                      device=args.device,
                      use_sgc_features=args.use_sgc_features,
                      use_identity_features=args.use_identity_features,
                      use_adjacency_features=args.use_adjacency_features,
                      do_not_use_original_features=args.do_not_use_original_features, 
                      nbtm=args.nbtm, 
                      PE=args.PE, 
                      PE_k=args.PE_k,
                      strict_nbtm=args.strict_nbtm,
                      allow_leaf_reversals=args.allow_leaf_reversals)

    logger = Logger(args, metric=dataset.metric, num_data_splits=dataset.num_data_splits)
    if args.seed_per_split:
        initialization_path = Path(logger.save_dir) / 'initializations.tsv'
        initialization_path.write_text('split\tseed\tsha256\n', encoding='utf-8')

    for run in range(1, args.num_runs + 1):
        if args.seed_per_split:
            split_seed = args.seed + dataset.cur_data_split
            torch.manual_seed(split_seed)
        model = Model(model_name=args.model,
                      num_layers=args.num_layers,
                      input_dim=dataset.num_node_features,
                      hidden_dim=args.hidden_dim,
                      output_dim=dataset.num_targets,
                      hidden_dim_multiplier=args.hidden_dim_multiplier,
                      num_heads=args.num_heads,
                      normalization=args.normalization,
                      dropout=args.dropout, 
                      n_steps=args.gated_n_steps)

        if args.seed_per_split:
            fingerprint = hashlib.sha256()
            for tensor in model.state_dict().values():
                fingerprint.update(tensor.detach().contiguous().numpy().tobytes())
            with initialization_path.open('a', encoding='utf-8') as record:
                record.write(f'{dataset.cur_data_split + 1}\t{split_seed}\t{fingerprint.hexdigest()}\n')

        model.to(args.device)

        parameter_groups = get_parameter_groups(model)
        optimizer = torch.optim.AdamW(parameter_groups, lr=args.lr, weight_decay=args.weight_decay)
        scaler = GradScaler(enabled=args.amp)
        scheduler = get_lr_scheduler_with_warmup(optimizer=optimizer, num_warmup_steps=args.num_warmup_steps,
                                                 num_steps=args.num_steps, warmup_proportion=args.warmup_proportion)

        logger.start_run(run=run, data_split=dataset.cur_data_split + 1)
        with tqdm(total=args.num_steps, desc=f'Run {run}', disable=args.verbose) as progress_bar:
            for step in range(1, args.num_steps + 1):
                train_step(model=model, dataset=dataset, optimizer=optimizer, scheduler=scheduler,
                           scaler=scaler, amp=args.amp)
                metrics = evaluate(model=model, dataset=dataset, amp=args.amp)
                logger.update_metrics(metrics=metrics, step=step)

                progress_bar.update()
                progress_bar.set_postfix({metric: f'{value:.2f}' for metric, value in metrics.items()})

        logger.finish_run()
        model.cpu()
        dataset.next_data_split()

    logger.print_metrics_summary()


if __name__ == '__main__':
    main()
