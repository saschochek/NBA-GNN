"""Run a paper-guided Peptides-struct or PascalVOC-SP configuration in Docker."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
from uuid import uuid4


SETTINGS = {
    'peptides-struct': {
        'config_prefix': 'peptides-struct_lg_bb',
        'models': {'gcn': (20, 144, 0.1), 'gin': (10, 144, 0.1), 'gatedgcn': (8, 108, 0.1)},
        'batch_size': 200,
        'epochs': 300,
    },
    'pascalvoc-sp': {
        'config_prefix': 'vocsuperpixels_lg',
        'models': {'gcn': (12, 180, 0.7), 'gin': (12, 180, 0.7), 'gatedgcn': (10, 96, 0.25)},
        'batch_size': 30,
        'epochs': 200,
    },
}
MODEL_NAMES = {'gcn': 'GCN', 'gin': 'GINE', 'gatedgcn': 'GatedGCN'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--owner', required=True)
    parser.add_argument('--dataset', choices=SETTINGS, required=True)
    parser.add_argument('--model', choices=MODEL_NAMES, default='gcn')
    parser.add_argument('--lappe', action='store_true')
    parser.add_argument('--profile', choices=['smoke', 'full'], default='smoke')
    parser.add_argument('--dry-run', action='store_true', help='Print the trainer arguments without launching Docker.')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', args.owner):
        parser.error('--owner must be a lowercase name containing only letters, numbers, hyphens or underscores')

    repo = Path(__file__).resolve().parents[1]
    run_root = repo / 'runs' / args.owner / 'lrgb'
    data_root = run_root / 'datasets'
    settings = SETTINGS[args.dataset]
    layers, width, dropout = settings['models'][args.model]
    smoke = args.profile == 'smoke'
    config_name = f"{settings['config_prefix']}-{MODEL_NAMES[args.model]}"
    if not args.lappe:
        config_name += '-wolp'
    config_path = f'configs/tuned/{config_name}.yaml'
    if not (repo / 'lrgb' / config_path).is_file():
        parser.error(f'Configuration file is missing: {config_path}')

    trainer_args = [
        'main.py', '--cfg', config_path, '--repeat', '1' if smoke else '3',
        'seed', '0', 'device', 'cuda:0', 'dataset.dir', '/data', 'out_dir', '/work/outputs',
        'wandb.use', 'False', 'gnn.layers_mp', str(layers), 'gnn.dim_inner', str(width),
        'gnn.dropout', str(dropout), 'train.batch_size', str(settings['batch_size']),
        'optim.max_epoch', str(1 if smoke else settings['epochs']),
        'optim.num_warmup_epochs', '0' if smoke else '50',
        'posenc_LapPE.enable', str(args.lappe),
    ]
    if args.dataset == 'peptides-struct':
        trainer_args += ['dataset.name', 'peptides-structural_lg']
        raw_root = data_root / 'peptides-structural_lg'
        required = [
            raw_root / 'raw/peptide_structure_dataset.csv.gz',
            raw_root / 'splits_random_stratified_peptide_structure.pickle',
            raw_root / '9786061a34298a0684150f2e4ff13f47',
        ]
        caches = [raw_root / 'processed/geometric_data_linegraph_processed.pt']
    else:
        raw_root = data_root / 'VOCSuperpixels_lg/slic_compactness_30/edge_wt_only_coord'
        splits = ('train', 'val', 'test')
        required = [raw_root / 'raw' / f'{split}.pickle' for split in splits]
        processed = 'processed_compact' if args.lappe else 'processed_compact_no_lappe'
        caches = [raw_root / processed / f'{split}.pt' for split in splits]

    if args.dry_run:
        print(subprocess.list2cmdline(trainer_args))
        return 0

    for path in required:
        if not path.is_file():
            parser.error(f'Staged dataset file is missing: {path}')
    if not smoke:
        for path in caches:
            if not path.is_file() or path.stat().st_size == 0:
                parser.error(f'Run the matching smoke profile to prepare this cache: {path}')

    tag = '-lappe' if args.lappe else ''
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    run_id = f'{args.dataset}-nba-{args.model}{tag}-{args.profile}-{timestamp}-{uuid4().hex[:6]}'
    run_dir = run_root / run_id
    run_dir.mkdir(parents=True)
    data_mount = f'type=bind,source={data_root},target=/data'
    if not smoke:
        data_mount += ',readonly'
    command = [
        'docker', 'run', '--rm', '--name', f'nba-{run_id}', '--gpus', 'all', '--shm-size', '1g',
        '--mount', f'type=bind,source={repo},target=/repo,readonly',
        '--mount', data_mount, '--mount', f'type=bind,source={run_dir},target=/work',
        '--workdir', '/repo/lrgb', '--entrypoint', 'python', 'nba-gnn-lrgb-cuda:local',
        '-u', '-B', '/repo/scripts/profile_resources.py', '--output', '/work/resources.json',
        '--device', 'cuda:0', '--', *trainer_args,
    ]
    (run_dir / 'command.json').write_text(json.dumps(command, indent=2) + '\n', encoding='utf-8')
    print(f'Run folder: {run_dir}', flush=True)
    exit_code = subprocess.run(command, check=False).returncode
    (run_dir / 'exit_code.txt').write_text(f'{exit_code}\n', encoding='utf-8')
    if exit_code:
        print(f'Docker exited with code {exit_code}. Run files: {run_dir}', flush=True)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
