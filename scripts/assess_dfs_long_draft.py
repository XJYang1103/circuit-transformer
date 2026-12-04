#!/usr/bin/env python3
"""Benchmark rooted DFS draft lengths on the same circuits and checkpoint."""

import argparse
import copy
from functools import partial
import json
import os
from pathlib import Path
from statistics import median
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from circuit_transformer.block import source_features
from circuit_transformer.dfs_block import DFSBlockTransformer, dfs_block_verified_greedy
from circuit_transformer.dfs_long_draft import LongDraftHead
from circuit_transformer.model import LogicNetworkEnv, encode_aig
from circuit_transformer.utils import compute_tts, count_num_ands, read_aiger


@torch.no_grad()
def single_skip_forced(model, roots, max_nodes=199):
    """Evaluate the same next-token head with the historical forced-literal skip."""
    num_inputs = model.config['num_inputs']
    depth = model.config['max_tree_depth']
    tokens, positions = source_features(roots, num_inputs, depth)
    source = (tokens + [1], positions + [[0] * (2 * depth)])
    truth = compute_tts(roots, num_inputs)
    env = LogicNetworkEnv(truth, num_inputs, max_tree_depth=depth,
                          max_inference_tree_depth=min(16, depth), max_length=max_nodes + 1)
    calls, forced = 0, 0
    with model.inference_session(source) as cache:
        while not env.success and env.t < max_nodes:
            mask = env.action_masks[-1][2:]
            allowed = np.flatnonzero(mask)
            if not len(allowed):
                break
            if len(allowed) == 1 and allowed[0] + 2 < model.gate_start:
                token = int(allowed[0]) + 2
                forced += 1
            else:
                scores = model._first(model._search_hidden(source, env))[0].cpu().numpy()
                token = int(np.argmax(np.where(mask, scores, -np.inf))) + 2
                calls += 1
            env.step(token)
        stats = {key: cache[key] for key in ('encoder_calls', 'decoder_tokens', 'reused_prefix_tokens')}
    stats.update(backbone_queries=calls, forced_literals=forced, completed=int(env.success),
                 generated_tokens=list(env.tokens))
    if env.success:
        if compute_tts(env.roots, num_inputs) != truth:
            raise AssertionError('Single-token greedy generated a nonequivalent circuit')
        if count_num_ands(env.roots) < count_num_ands(roots):
            return env.roots, stats
    return roots, stats


def load_cases(path, num_inputs, depth, max_nodes, limit):
    seen = set()
    cases = []
    for line in path.read_text().splitlines()[:limit]:
        record = json.loads(line)
        file = Path(record['file'])
        if file in seen:
            raise ValueError(f'Duplicated benchmark circuit {file}')
        seen.add(file)
        source = json.loads(file.read_text())[0]
        roots, info = read_aiger(aiger_str=source)
        roots = roots if isinstance(roots, list) else [roots]
        tokens, positions = encode_aig(roots, num_inputs)
        if (info[1] != num_inputs or len(tokens) > max_nodes or min(tokens) < 2
                or max(positions).bit_length() > 2 * depth):
            raise ValueError(f'Incompatible benchmark circuit {file}')
        cases.append(dict(file=str(file), group=record['group'], roots=roots,
                          truth=compute_tts(roots, num_inputs), original_ands=count_num_ands(roots)))
    if not cases or (limit is not None and len(cases) != limit):
        raise ValueError(f'Unexpected case count {len(cases)} in {path}')
    return cases


def measure(method, case, device, num_inputs):
    roots = copy.deepcopy(case['roots'])
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    result, stats = method(roots)
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    equivalent = compute_tts(result, num_inputs) == case['truth']
    if not equivalent:
        raise AssertionError(f"Returned circuit is not logically equivalent for {case['file']}")
    return dict(seconds=seconds, equivalent=equivalent, ands=count_num_ands(result),
                output_tokens=encode_aig(result, num_inputs)[0], **stats)


def summarize(rows, method_names):
    result = dict(samples=len(rows), input_ands=sum(row['original_ands'] for row in rows), methods={})
    for name in method_names:
        repetitions = [row['methods'][name] for row in rows]
        values = [runs[0] for runs in repetitions]
        for runs in repetitions:
            reference = {key: value for key, value in runs[0].items() if key != 'seconds'}
            if any({key: value for key, value in run.items() if key != 'seconds'} != reference for run in runs):
                raise AssertionError(f'Inconsistent non-timing results across repeats for {name}')
        repeat_seconds = [sum(runs[index]['seconds'] for runs in repetitions)
                          for index in range(len(repetitions[0]))]
        method = dict(total_seconds=median(repeat_seconds), repeat_total_seconds=repeat_seconds,
                      median_case_seconds=median(run['seconds'] for runs in repetitions for run in runs),
                      completed_cases=sum(value['completed'] for value in values),
                      equivalent_cases=sum(value['equivalent'] for value in values),
                      ands=sum(value['ands'] for value in values),
                      improved_cases=sum(value['ands'] < row['original_ands'] for value, row in zip(values, rows)),
                      backbone_queries=sum(value['backbone_queries'] for value in values),
                      encoder_calls=sum(value['encoder_calls'] for value in values),
                      decoder_tokens=sum(value['decoder_tokens'] for value in values),
                      reused_prefix_tokens=sum(value['reused_prefix_tokens'] for value in values))
        if name != 'single_skip_forced':
            proposed = [sum(position) for position in zip(*(value['draft_proposed_by_position'] for value in values))]
            accepted = [sum(position) for position in zip(*(value['draft_accepted_by_position'] for value in values))]
            if sum(proposed) != sum(value['drafted_tokens'] for value in values):
                raise AssertionError(f'Draft count mismatch for {name}')
            if sum(accepted) != sum(value['accepted_draft_tokens'] for value in values):
                raise AssertionError(f'Accepted draft count mismatch for {name}')
            method.update(drafted_tokens=sum(proposed), accepted_draft_tokens=sum(accepted),
                          draft_by_position={position: dict(proposed=p, accepted=a, acceptance=a / p if p else None)
                                             for position, (p, a) in enumerate(zip(proposed, accepted), start=2)})
        for baseline in ('single_skip_forced', 'block_3', 'reference_' + name):
            if baseline not in result['methods']:
                continue
            comparisons = [row['methods'][baseline][0] for row in rows]
            pairs = list(zip(values, comparisons))
            method[f'vs_{baseline}'] = dict(
                speedup=result['methods'][baseline]['total_seconds'] / method['total_seconds'],
                matching_output_tokens=sum(value['output_tokens'] == base['output_tokens'] for value, base in pairs),
                matching_completion=sum(value['completed'] == base['completed'] for value, base in pairs))
            if 'generated_tokens' in values[0] and 'generated_tokens' in comparisons[0]:
                method[f'vs_{baseline}']['matching_generated_tokens'] = sum(
                    value['generated_tokens'] == base['generated_tokens'] for value, base in pairs)
        result['methods'][name] = method
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--draft-head', type=Path)
    parser.add_argument('--reference-draft-head', type=Path,
                        help='Interleave the same long caps using a reference head checkpoint')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--block-sizes', type=int, choices=range(3, 9), nargs='+', default=(3, 4, 5, 8))
    parser.add_argument('--adaptive-confidence', type=float,
                        help='Add an up-to-eight-node mode with this minimum extension confidence')
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--skip-single-baseline', action='store_true')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--max-nodes', type=int, default=199)
    args = parser.parse_args()
    caps = sorted(set(args.block_sizes))
    if args.repeats < 1 or (args.limit is not None and args.limit < 1) or args.max_nodes < 1:
        parser.error('Repeat, sample and node counts must be positive')
    if args.adaptive_confidence is not None and not 0 <= args.adaptive_confidence <= 1:
        parser.error('Adaptive confidence must be in [0, 1]')
    if (caps[-1] > 3 or args.adaptive_confidence is not None) and args.draft_head is None:
        parser.error('Block sizes greater than three require a draft-head checkpoint')
    if args.reference_draft_head is not None and caps[-1] <= 3:
        parser.error('A reference draft head requires at least one block size above three')
    if args.output.exists():
        parser.error('Select a fresh output directory')
    device = torch.device(args.device)
    if device.type != 'cuda':
        parser.error('Use a CUDA device for the timed comparison')
    torch.set_num_threads(4)
    torch.cuda.set_device(device)

    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    if checkpoint.get('format') != 'circuit-dfs-fragment-training-v1':
        parser.error('Expected a rooted DFS fragment checkpoint')
    model = DFSBlockTransformer(**checkpoint['model_config']).to(device).eval()
    model.load_state_dict(checkpoint['model'])
    base_step = checkpoint['step']
    del checkpoint
    num_inputs = model.config['num_inputs']
    cases = load_cases(args.manifest, num_inputs, model.config['max_tree_depth'], args.max_nodes, args.limit)

    def load_head(path):
        draft = torch.load(path, map_location='cpu', weights_only=True)
        if draft.get('format') != 'circuit-dfs-long-draft-v1' or draft['base_step'] != base_step:
            parser.error('Draft-head checkpoint does not match the backbone checkpoint')
        head = LongDraftHead(**draft['model_config']).to(device).eval()
        head.load_state_dict(draft['state_dict'])
        return head

    head = load_head(args.draft_head) if args.draft_head is not None else None
    reference_head = load_head(args.reference_draft_head) if args.reference_draft_head is not None else None

    methods = {}
    if not args.skip_single_baseline:
        methods['single_skip_forced'] = partial(single_skip_forced, model, max_nodes=args.max_nodes)
    if reference_head is not None:
        methods.update({f'reference_block_{cap}': partial(dfs_block_verified_greedy, model, max_nodes=args.max_nodes,
                        block_size=cap, long_head=reference_head, include_generated_tokens=True)
                        for cap in caps if cap > 3})
    methods.update({f'block_{cap}': partial(dfs_block_verified_greedy, model, max_nodes=args.max_nodes,
                                           block_size=cap, long_head=head, include_generated_tokens=True)
                    for cap in caps})
    if args.adaptive_confidence is not None:
        methods[f'adaptive_8_confidence_{args.adaptive_confidence:g}'] = partial(
            dfs_block_verified_greedy, model, max_nodes=args.max_nodes, block_size=8, long_head=head,
            min_draft_confidence=args.adaptive_confidence, include_generated_tokens=True)
    for method in methods.values():
        method(copy.deepcopy(cases[0]['roots']))
    torch.cuda.synchronize(device)

    args.output.mkdir(parents=True, exist_ok=False)
    rows = [dict(file=case['file'], group=case['group'], original_ands=case['original_ands'],
                 methods={name: [] for name in methods}) for case in cases]
    order = list(methods)
    for repeat in range(args.repeats):
        for index, (row, case) in enumerate(zip(rows, cases)):
            start = (index + repeat) % len(order)
            for name in order[start:] + order[:start]:
                row['methods'][name].append(measure(methods[name], case, device, num_inputs))
            if (index + 1) % 10 == 0 or index + 1 == len(cases):
                print(f'Repeat {repeat + 1}/{args.repeats}, circuits {index + 1}/{len(cases)}', flush=True)
        with (args.output / 'results.jsonl').open('w') as handle:
            for row in rows:
                handle.write(json.dumps(row) + '\n')

    summary = dict(gpu=torch.cuda.get_device_name(device), device=str(device),
                   cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), batch_size=1,
                   num_inputs=num_inputs, mixed_precision=model.config['mixed_precision'], repeats=args.repeats,
                   max_nodes=args.max_nodes, checkpoint=str(args.checkpoint), base_step=base_step,
                   adaptive_confidence=args.adaptive_confidence,
                   reference_draft_head=str(args.reference_draft_head) if reference_head is not None else None,
                   draft_head=str(args.draft_head) if head is not None else None, manifest=str(args.manifest),
                   all=summarize(rows, order))
    for group in dict.fromkeys(row['group'] for row in rows):
        summary[group] = summarize([row for row in rows if row['group'] == group], order)
    path = args.output / 'summary.json'
    path.write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Benchmark complete: {path}', flush=True)


if __name__ == '__main__':
    main()
