"""Run the paired edge-GraphSAGE depth experiment with Docker."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import subprocess
from time import perf_counter
from uuid import uuid4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--owner', required=True)
    parser.add_argument('--dataset', choices=('cornell', 'wisconsin', 'texas', 'cora'), default='cornell')
    parser.add_argument('--smoke', action='store_true', help='Run two steps on one split at depth four.')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--leaf-only', action='store_true', help='Run the leaf exception at depth four.')
    modes.add_argument('--leaf-study', action='store_true', help='Run all three transition rules at depth four.')
    raw_options = parser.add_mutually_exclusive_group()
    raw_options.add_argument('--raw-dir', type=Path, help='Reuse the raw files from an existing dataset download.')
    raw_options.add_argument('--cornell-raw', type=Path, help='Alias for --raw-dir when using Cornell.')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', args.owner):
        parser.error('--owner must contain lowercase letters, numbers, hyphens, or underscores')
    if args.cornell_raw is not None and args.dataset != 'cornell':
        parser.error('--cornell-raw requires the Cornell dataset')
    raw_dir = args.raw_dir or args.cornell_raw
    if raw_dir is not None and not (raw_dir / f'{args.dataset}_split_0.6_0.2_0.npz').is_file():
        parser.error(f'Expected raw {args.dataset} split files in {raw_dir}')

    repo = Path(__file__).resolve().parents[1]
    profile = 'smoke' if args.smoke else 'full'
    experiment = 'leaf' if args.leaf_only or args.leaf_study else 'depth'
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    run_dir = repo / 'runs' / args.owner / f'{args.dataset}-{experiment}-{profile}-{timestamp}-{uuid4().hex[:6]}'
    run_dir.mkdir(parents=True)
    if raw_dir is not None:
        dataset_dir = run_dir / 'DATA' / args.dataset
        if args.dataset == 'cora':
            dataset_dir /= 'geom-gcn'
        shutil.copytree(raw_dir, dataset_dir / 'raw')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    patch = subprocess.check_output(['git', 'diff', 'HEAD', '--', 'node_classification'], cwd=repo)
    (run_dir / 'trainer.patch').write_bytes(patch)
    (run_dir / 'run.json').write_text(json.dumps({
        'git_commit': commit,
        'experiment': experiment,
        'profile': profile,
        'dataset': args.dataset,
        f'{args.dataset}_raw': str(raw_dir.resolve()) if raw_dir is not None else None,
    }, indent=2) + '\n', encoding='utf-8')
    print(f'Run folder: {run_dir}', flush=True)

    docker_args = [
        'docker', 'run', '--rm', '--gpus', 'all',
        '--mount', f'type=bind,source={repo},target=/repo,readonly',
        '--mount', f'type=bind,source={run_dir},target=/work',
        '--workdir', '/work', '--entrypoint', 'python', 'nba-gnn-cuda:local',
        '-u', '-B', '/repo/node_classification/main.py',
    ]
    num_steps, num_splits = (2, 1) if args.smoke else (100, 10)
    depths = (4,) if args.smoke or experiment == 'leaf' else (2, 4, 8)
    if args.leaf_only:
        rules = ('leaf',)
    elif args.leaf_study:
        rules = ('allowed', 'strict', 'leaf')
    else:
        rules = ('allowed', 'strict')
    for depth in depths:
        initializations = []
        for rule in rules:
            name = f'depth-{depth}-{rule}'
            command = [
                *docker_args, '--dataset', args.dataset, '--model', 'SAGE', '--nbtm',
                '--device', 'cuda:0', '--num_layers', str(depth), '--hidden_dim', '512',
                '--normalization', 'LayerNorm', '--dropout', '0.2', '--lr', '3e-5',
                '--weight_decay', '0', '--num_steps', str(num_steps), '--num_runs', str(num_splits),
                '--seed', '0', '--seed-per-split', '--name', name, '--save_dir', '/work/outputs',
            ]
            if rule in ('strict', 'leaf'):
                command.append('--strict-nbtm')
            if rule == 'leaf':
                command.append('--allow-leaf-reversals')
            metadata = {'command': command}
            metadata_path = run_dir / f'{name}.json'
            metadata_path.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
            log_path = run_dir / f'{name}.log'
            print(f'Running {name}', flush=True)
            start = perf_counter()
            with log_path.open('w', encoding='utf-8') as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
            metadata.update(exit_code=result.returncode, wall_seconds=perf_counter() - start)
            metadata_path.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
            if result.returncode:
                raise SystemExit(f'{name} exited with code {result.returncode}. See {log_path}')
            output = run_dir / 'outputs' / args.dataset / f'{name}_01'
            initialization = (output / 'initializations.tsv').read_text(encoding='utf-8')
            if len(initialization.splitlines()) != num_splits + 1:
                raise SystemExit(f'{name} did not record all {num_splits} initializations.')
            initializations.append(initialization)
            print(f'Finished {name} in {metadata["wall_seconds"]:.1f}s', flush=True)
        if len(rules) > 1:
            if any(record != initializations[0] for record in initializations[1:]):
                raise SystemExit(f'The initializations differed at depth {depth}. See {run_dir}')
            print(f'Verified matched initializations at depth {depth}.', flush=True)


if __name__ == '__main__':
    main()
