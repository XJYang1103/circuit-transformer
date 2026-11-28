#!/usr/bin/env python3
"""Optimize an AAG or dataset JSON with a trained joint Block policy and MCTS."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from circuit_transformer.block import BlockTransformer, block_search
from circuit_transformer.utils import compute_tts, count_num_ands, read_aiger, write_aiger


def serialize_with_inputs(roots, num_inputs):
    """Retain unused input pins, including their original variable indices.

    The legacy writer reserves gate IDs with num_inputs, but its header and
    input declarations still contain only used pins. Fill the unused pins so
    re-reading a simplified result does not renumber its variables.
    """
    lines = write_aiger(roots, with_symbol_table=False, num_inputs=num_inputs).splitlines()
    header = lines[0].split()
    used = int(header[2])
    header[2] = str(num_inputs)
    return '\n'.join([' '.join(header)] + [str(2 * (i + 1)) for i in range(num_inputs)]
                     + lines[1 + used:]) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--playouts', type=int, default=128)
    parser.add_argument('--max-nodes', type=int, default=199)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != 'circuit-block-training-v1':
        parser.error('Expected a Block model checkpoint, not the original token model')
    config = dict(checkpoint['model_config'])
    config['mixed_precision'] = args.device.startswith('cuda')
    model = BlockTransformer(**config).to(args.device)
    model.load_state_dict(checkpoint['model'])
    del checkpoint
    path = Path(args.input)
    if path.suffix == '.json':
        roots, info = read_aiger(aiger_str=json.loads(path.read_text())[0])
    else:
        roots, info = read_aiger(filename=str(path))
    if info[1] != config['num_inputs']:
        parser.error('Input count differs from the checkpoint vocabulary')
    started = time.monotonic()
    result, stats = block_search(model, roots, num_inputs=config['num_inputs'],
                                 playouts=args.playouts, max_nodes=args.max_nodes)
    if compute_tts(roots, info[1]) != compute_tts(result, info[1]):
        raise AssertionError('Final logical equivalence check failed')
    output = Path(args.output)
    if output.suffix != '.aag':
        parser.error('Use an .aag output path')
    if output.exists() or output.with_suffix('.stats.json').exists():
        parser.error('Output already exists')
    output.parent.mkdir(parents=True, exist_ok=True)
    serialized = serialize_with_inputs(result, info[1])
    reparsed, _ = read_aiger(aiger_str=serialized)
    if compute_tts(roots, info[1]) != compute_tts(reparsed, info[1]):
        raise AssertionError('Serialized circuit changed the input variable mapping')
    output.write_text(serialized)
    stats.update(original_ands=count_num_ands(roots), result_ands=count_num_ands(result),
                  equivalent=True, elapsed_seconds=time.monotonic() - started)
    output.with_suffix('.stats.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
