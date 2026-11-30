#!/usr/bin/env python3
"""Run a trained rooted DFS fragment policy with original equivalence masks."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from circuit_transformer.dfs_block import DFSBlockTransformer, dfs_block_search, dfs_block_verified_greedy
from circuit_transformer.dfs_long_draft import LongDraftHead
from circuit_transformer.utils import compute_tts, count_num_ands, read_aiger
from scripts.optimize_block import serialize_with_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--mode', choices=['mcts', 'verified'], default='mcts',
                        help='Macro-action MCTS or batched verification of greedy DFS')
    parser.add_argument('--playouts', type=int, help='MCTS traversals (default: 8)')
    parser.add_argument('--block-size', type=int, choices=range(1, 9),
                        help='Maximum rooted fragment length in verified mode (default: 3)')
    parser.add_argument('--draft-head', help='Trained extension head for verified fragments longer than three nodes')
    parser.add_argument('--min-draft-confidence', type=float,
                        help='Stop extending after node three when the best legal draft probability is below this value')
    args = parser.parse_args()
    if args.playouts is not None and (args.mode != 'mcts' or args.playouts < 1):
        parser.error('--playouts requires MCTS mode and a positive traversal count')
    if args.mode != 'verified' and (args.block_size is not None or args.draft_head):
        parser.error('--block-size and --draft-head require verified mode')
    block_size = args.block_size if args.block_size is not None else 3
    if block_size > 3 and not args.draft_head:
        parser.error('Verified fragments longer than three nodes require --draft-head')
    if args.min_draft_confidence is not None and (args.mode != 'verified' or block_size <= 3
                                                  or not 0 <= args.min_draft_confidence <= 1):
        parser.error('--min-draft-confidence requires verified mode, a block size above 3, and a value from 0 to 1')
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != 'circuit-dfs-fragment-training-v1':
        parser.error('Expected the new DFS-fragment checkpoint, not a (b,e,f) checkpoint')
    config = dict(checkpoint['model_config'])
    config['mixed_precision'] = args.device.startswith('cuda')
    model = DFSBlockTransformer(**config).to(args.device)
    model.load_state_dict(checkpoint['model'])
    base_step = checkpoint['step']
    del checkpoint
    long_head = None
    if args.draft_head:
        draft = torch.load(args.draft_head, map_location='cpu', weights_only=True)
        if draft.get('format') != 'circuit-dfs-long-draft-v1' or draft.get('base_step') != base_step:
            parser.error('Draft head checkpoint was trained for a different base checkpoint')
        expected = dict(backbone_width=model.backbone.width, position_width=2 * config['max_tree_depth'], num_nodes=model.n)
        if any(draft['model_config'].get(name) != value for name, value in expected.items()):
            parser.error('Draft head dimensions differ from the base model')
        long_head = LongDraftHead(**draft['model_config']).to(args.device).eval()
        long_head.load_state_dict(draft['state_dict'])
    path = Path(args.input)
    if path.suffix == '.json':
        roots, info = read_aiger(aiger_str=json.loads(path.read_text())[0])
    else:
        roots, info = read_aiger(filename=str(path))
    if info[1] != config['num_inputs']:
        parser.error('Circuit input count differs from the checkpoint')
    output = Path(args.output)
    if output.suffix != '.aag' or output.exists():
        parser.error('Use a fresh .aag output path')
    started = time.monotonic()
    if args.mode == 'verified':
        result, stats = dfs_block_verified_greedy(model, roots, block_size=block_size, long_head=long_head,
                                                  min_draft_confidence=args.min_draft_confidence)
        stats['block_size'] = block_size
    else:
        result, stats = dfs_block_search(model, roots, playouts=args.playouts or 8)
    text = serialize_with_inputs(result, info[1])
    restored, _ = read_aiger(aiger_str=text)
    if compute_tts(restored, info[1]) != compute_tts(roots, info[1]):
        raise AssertionError('Final serialized circuit is not equivalent')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    stats.update(mode=args.mode, equivalent=True, original_ands=count_num_ands(roots), result_ands=count_num_ands(result),
                 elapsed_seconds=time.monotonic() - started)
    output.with_suffix('.stats.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
