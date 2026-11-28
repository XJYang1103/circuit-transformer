#!/usr/bin/env python3
"""Small, explicitly diagnostic held-out comparison; not a matched ablation."""
import argparse
import copy
import json
import random
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from circuit_transformer.block import BlockTransformer, PartialTree, block_search, target_nodes, source_features
from circuit_transformer.model import CircuitTransformer, encode_aig
from circuit_transformer.utils import compute_tts, count_num_ands, read_aiger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--samples', type=int, default=5)
    parser.add_argument('--playouts', type=int, default=8)
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--seed', type=int, default=20261128)
    parser.add_argument('--compare-legacy', action='store_true',
                        help='Compare uncached and cached Block inference with identical weights/search')
    parser.add_argument('--candidate-order', choices=['joint', 'stratified'], default='stratified')
    parser.add_argument('--no-merge-completed', action='store_true',
                        help='Disable completed-circuit functional sharing for legacy comparisons')
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    if args.device.startswith('cuda'):
        torch.cuda.set_device(torch.device(args.device))
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = dict(checkpoint['model_config'])
    config['mixed_precision'] = args.device.startswith('cuda')
    model = BlockTransformer(**config).to(args.device).eval()
    model.load_state_dict(checkpoint['model'])
    checkpoint_step = checkpoint['step']
    del checkpoint
    baseline = CircuitTransformer(ckpt_path=args.baseline, device=args.device, verbose=0,
                                  inference_batch_size=1, mixed_precision=args.device.startswith('cuda'))
    cases = []
    paths = sorted(Path(args.data_dir).rglob('*.json'))
    random.Random(args.seed).shuffle(paths)
    for path in paths:
        raw = json.loads(path.read_text())
        roots, info = read_aiger(aiger_str=raw[0])
        targets, _ = read_aiger(aiger_str=raw[2])
        roots = roots if isinstance(roots, list) else [roots]
        targets = targets if isinstance(targets, list) else [targets]
        if info[1] != 8 or info[3] not in (1, 2):
            continue
        tokens, positions = encode_aig(roots, 8)
        if len(tokens) > 199 or min(tokens) < 2 or max(int(p).bit_length() for p in positions) > 64:
            continue
        try:
            labels = target_nodes(targets, 8)
            state = PartialTree(8, len(targets))
            blocks = singles = 0
            while slots := state.slots():
                if len(slots) == 3:
                    blocks += 1
                else:
                    singles += 1
                state = state.assign(slots, tuple(labels[a] for a in slots))
        except ValueError:
            continue
        cases.append((path, roots, targets, blocks, singles))
        if len(cases) >= args.samples:
            break
    if not cases:
        raise RuntimeError('No compatible held-out cases')
    def sync():
        if args.device.startswith('cuda'):
            torch.cuda.synchronize(torch.device(args.device))
    # Warm up both networks without counting their first CUDA kernel setup.
    warm_source = source_features(cases[0][1])
    with model.inference_session(warm_source, enabled=False):
        model.policy(warm_source, PartialTree(8, len(cases[0][1])))
    with model.inference_session(warm_source):
        model.policy(warm_source, PartialTree(8, len(cases[0][1])))
    baseline.optimize([copy.deepcopy(cases[0][1])])
    sync()
    rows = []
    settings = [(str(p), p, True) for p in sorted(set((1, args.playouts)))]
    if args.compare_legacy:
        settings = [(f'{mode}_{p}', p, mode == 'cached')
                    for p in sorted(set((1, args.playouts))) for mode in ('legacy', 'cached')]
    for path, roots, targets, blocks, singles in cases:
        truth = compute_tts(roots, 8)
        stats = dict(calls=0, model_seconds=0.)
        original_inference = baseline._transformer_inference
        def measured_baseline(*a, **kw):
            sync()
            start = time.perf_counter()
            result = original_inference(*a, **kw)
            sync()
            stats['model_seconds'] += time.perf_counter() - start
            stats['calls'] += 1
            return result
        baseline._transformer_inference = measured_baseline
        start = time.perf_counter()
        try:
            environments = baseline.optimize([copy.deepcopy(roots)], return_envs=True)
        finally:
            baseline._transformer_inference = original_inference
        sync()
        base_seconds = time.perf_counter() - start
        env = environments[0]
        base_aig = env.roots if env.success else roots
        base_record = dict(seconds=base_seconds, model_calls=stats['calls'], model_seconds=stats['model_seconds'],
                           completed=bool(env.success), ands=count_num_ands(base_aig),
                           equivalent=compute_tts(base_aig, 8) == truth)
        block_results = {}
        for key, playouts, optimized in settings:
            timing = dict(seconds=0.)
            original_policy = model.policy
            def measured_policy(*a, **kw):
                sync()
                start = time.perf_counter()
                result = original_policy(*a, **kw)
                sync()
                timing['seconds'] += time.perf_counter() - start
                return result
            model.policy = measured_policy
            sync()
            start = time.perf_counter()
            try:
                result, search = block_search(model, copy.deepcopy(roots), playouts=playouts,
                                               optimized_inference=optimized, candidate_order=args.candidate_order,
                                               merge_completed=not args.no_merge_completed)
            finally:
                model.policy = original_policy
            sync()
            seconds = time.perf_counter() - start
            block_results[key] = dict(seconds=seconds, model_seconds=timing['seconds'],
                ands=count_num_ands(result), equivalent=compute_tts(result, 8) == truth,
                faster_than_baseline_ratio=base_seconds / seconds, **search)
        row = dict(file=str(path), original_ands=count_num_ands(roots), reference_ands=count_num_ands(targets),
                   teacher_single_tokens=3 * blocks + singles, teacher_block_calls=blocks + singles,
                   teacher_blocks=blocks, teacher_singles=singles,
                   teacher_call_reduction=(2 * blocks) / (3 * blocks + singles),
                   baseline_greedy=base_record, block_search=block_results)
        rows.append(row)
        with (output / 'results.jsonl').open('a') as handle:
            handle.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)
    summary = dict(checkpoint=args.checkpoint, checkpoint_step=checkpoint_step, baseline=args.baseline,
                   samples=len(rows), device=args.device, seed=args.seed, candidate_order=args.candidate_order,
                   merge_completed=not args.no_merge_completed,
                   limitations=['Small deterministic sample; not a statistical speedup claim.',
                                'Different trained checkpoints and search methods, not a matched architecture ablation.',
                                'Source input fallback is not counted as successful new generation.',
                                'Single-run timings on the selected device; no statistical confidence interval.'],
                   original_ands=sum(r['original_ands'] for r in rows),
                   baseline_seconds=sum(r['baseline_greedy']['seconds'] for r in rows),
                   baseline_completed=sum(r['baseline_greedy']['completed'] for r in rows),
                   baseline_ands=sum(r['baseline_greedy']['ands'] for r in rows),
                   teacher_call_reduction=1 - sum(r['teacher_block_calls'] for r in rows) / sum(r['teacher_single_tokens'] for r in rows),
                   block={})
    for key, playouts, optimized in settings:
        parts = [r['block_search'][key] for r in rows]
        seconds = sum(r['seconds'] for r in parts)
        summary['block'][key] = dict(seconds=seconds,
            baseline_seconds_over_block_seconds=summary['baseline_seconds'] / seconds,
            ands=sum(r['ands'] for r in parts), completed_playouts=sum(r['completed'] for r in parts),
            cases_with_completed_playout=sum(r['completed'] > 0 for r in parts),
            model_calls=sum(r['model_calls'] for r in parts),
            model_seconds=sum(r['model_seconds'] for r in parts),
            equivalent_cases=sum(r['equivalent'] for r in parts))
        if optimized:
            summary['block'][key].update({name: sum(r[name] for r in parts)
                for name in ('encoder_calls', 'decoder_tokens', 'full_decoder_tokens', 'reused_prefix_tokens')})
    if args.compare_legacy:
        summary['optimization'] = {}
        for p in sorted(set((1, args.playouts))):
            summary['optimization'][str(p)] = dict(
                speedup=summary['block'][f'legacy_{p}']['seconds'] / summary['block'][f'cached_{p}']['seconds'],
                matching_search_counts=sum(all(r['block_search'][f'legacy_{p}'][k] == r['block_search'][f'cached_{p}'][k]
                    for k in ('model_calls', 'completed', 'rejected', 'block_edges', 'single_edges')) for r in rows))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
