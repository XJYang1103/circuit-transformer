#!/usr/bin/env python3
"""Compare two specialized draft heads with balanced single-device timings."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from assess_dfs_long_draft import load_cases, measure, summarize
from circuit_transformer.dfs_block import dfs_block_verified_greedy
from circuit_transformer.dfs_long_draft import LongDraftHead
from train_dfs_rollout_heads import load_models


def check_measurements(measurements, names, file):
    if set(measurements) != set(names):
        raise ValueError(f'Wrong methods for {file}')
    for runs in measurements.values():
        if len(runs) != 2 or not all(run['equivalent'] for run in runs):
            raise ValueError(f'Incomplete or inequivalent results for {file}')
        if {k: v for k, v in runs[0].items() if k != 'seconds'} != {
                k: v for k, v in runs[1].items() if k != 'seconds'}:
            raise AssertionError(f'Non-timing outputs differ across rounds for {file}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('backbone', 'initial-head', 'trained-heads', 'test-root', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--limit-per-group', type=int, help='Small paired run for checking deployment')
    parser.add_argument('--resume', action='store_true', help='Append to a verified incomplete result file')
    args = parser.parse_args()
    if args.limit_per_group is not None and not 1 <= args.limit_per_group <= 10240:
        parser.error('--limit-per-group must be within [1, 10240]')
    torch.set_num_threads(4)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    model, reference, step, initial = load_models(args.backbone, args.initial_head, device)
    del reference
    methods = {}
    checkpoints = {}
    names = ('block_5', 'block_7')
    for cap, name in zip((5, 7), names):
        path = args.trained_heads / f'cap-{cap}-best.pt'
        trained = torch.load(path, map_location='cpu', weights_only=True)
        if (trained.get('format') != 'circuit-dfs-long-draft-v1' or trained['cap'] != cap
                or trained['base_step'] != step or trained['model_config'] != initial['model_config']):
            raise ValueError(f'Incompatible checkpoint {path}')
        head = LongDraftHead(**trained['model_config']).to(device).eval()
        head.load_state_dict(trained['state_dict'])
        methods[name] = partial(dfs_block_verified_greedy, model, block_size=cap,
                                long_head=head, include_generated_tokens=True)
        checkpoints[name] = dict(path=str(path), step=trained['step'])

    groups = ('random_circuits', 'IWLS_FFWs')
    files = {group: sorted((args.test_root / group).glob('*.json')) for group in groups}
    if any(len(files[group]) != 10240 for group in groups):
        raise ValueError('Expected the two complete test groups of 10240 circuits each')
    records = [dict(file=str(file.resolve()), group=group) for group in groups
               for file in files[group][:args.limit_per_group]]
    manifest = args.output / 'manifest.jsonl'
    result_file = args.output / 'results.jsonl'
    rows = []
    if args.resume:
        if (args.output / 'summary.json').exists():
            raise ValueError('The requested run already has a final summary')
        if [json.loads(line) for line in manifest.read_text().splitlines()] != records:
            raise ValueError('The original and current test manifests differ')
        payload = result_file.read_text()
        if payload and not payload.endswith('\n'):
            raise ValueError('The result file has an incomplete final line')
        for index, line in enumerate(payload.splitlines()):
            row = json.loads(line)
            if index >= len(records) or any(row[key] != records[index][key] for key in ('file', 'group')):
                raise ValueError(f'Existing result is out of manifest order on line {index + 1}')
            check_measurements(row['methods'], names, row['file'])
            rows.append(row)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        with manifest.open('x') as log:
            for record in records:
                log.write(json.dumps(record) + '\n')
    num_inputs = model.config['num_inputs']
    cases = load_cases(manifest, num_inputs, model.config['max_tree_depth'], 199, None)
    for case in (cases[0], cases[len(cases) // 2]):
        for method in methods.values():
            measure(method, case, device, num_inputs)
    first = len(rows)
    print(f'Timed testing started, {first}/{len(cases)} already verified, two rounds per circuit', flush=True)

    with result_file.open('a' if args.resume else 'x', buffering=1) as log:
        for index, case in enumerate(cases[first:], first):
            order = names if index % 2 == 0 else names[::-1]
            measurements = {name: [] for name in names}
            for name in order + order[::-1]:
                measurements[name].append(measure(methods[name], case, device, num_inputs))
            check_measurements(measurements, names, case['file'])
            row = dict(file=case['file'], group=case['group'], original_ands=case['original_ands'],
                       methods=measurements)
            rows.append(row)
            log.write(json.dumps(row) + '\n')
            if (index + 1) % 50 == 0 or index + 1 == len(cases):
                print(f'Test {index + 1}/{len(cases)}', flush=True)
    summary = dict(gpu=torch.cuda.get_device_name(device), base_step=step, checkpoints=checkpoints, batch_size=1,
                   repeats=2, all=summarize(rows, names))
    if first:
        summary['before_resume'] = summarize(rows[:first], names)
        if first < len(rows):
            summary['after_resume'] = summarize(rows[first:], names)
    for group in groups:
        summary[group] = summarize([row for row in rows if row['group'] == group], names)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('Finished full paired test', flush=True)


if __name__ == '__main__':
    main()
