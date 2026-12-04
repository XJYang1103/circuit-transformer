#!/usr/bin/env python3
"""Fine-tune 5- and 7-node DFS draft heads on verified rollout prefixes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from functools import partial
import multiprocessing as mp
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from assess_dfs_long_draft import measure, summarize
from circuit_transformer.dfs_block import DFSBlockTransformer, dfs_block_verified_greedy
from circuit_transformer.dfs_block_data import DFSData
from circuit_transformer.dfs_long_draft import LongDraftHead
from circuit_transformer.model import int_to_node
from circuit_transformer.utils import compute_tts, count_num_ands
from train_dfs_long_draft import save_checkpoint


def unpack_source(row, num_inputs):
    tokens = iter(row['source'][:int(row['source_length']) - 1])
    gate_start = 2 + 2 * num_inputs

    def subtree(token):
        node = int_to_node(int(token), num_inputs)
        if token >= gate_start:
            node.left = subtree(next(tokens))
            node.right = subtree(next(tokens))
        return node

    return [subtree(token) for token in tokens]


def select_cases(data, split, count, seed, num_inputs):
    dataset = DFSData(data, split)
    if not 1 <= count <= len(dataset):
        raise ValueError(f'Invalid {split} sample count: {count}')
    for index in np.random.default_rng(seed).choice(len(dataset), count, replace=False):
        index = int(index)
        yield f'{split}:{index}', unpack_source(dataset[index], num_inputs)


@torch.no_grad()
def collect_circuit(model, head, roots):
    rows = []

    def record(context, tokens, positions, masks, scores):
        labels = np.full(6, -100, dtype=np.int64)
        for offset, (token, mask, logits) in enumerate(zip(tokens, masks, scores)):
            best = int(np.argmax(np.where(mask, logits, -np.inf))) + 2
            if offset >= 2 and mask.sum() > 1:
                labels[offset] = best - 2
            if token != best:
                break
        if (labels >= 0).any():
            padded_tokens = np.zeros(6, dtype=np.int64)
            padded_positions = np.zeros((6, head.positions.in_features), dtype=np.float32)
            padded_masks = np.ones((6, model.n), dtype=bool)
            length = len(tokens)
            padded_tokens[:length] = tokens
            padded_positions[:length] = positions
            padded_masks[:length] = masks
            rows.append((context[0].cpu().numpy(), padded_tokens, padded_positions, padded_masks, labels))

    dfs_block_verified_greedy(model, roots, block_size=7, long_head=head, on_verified_draft=record)
    return rows


def load_models(backbone_path, head_path, device):
    base = torch.load(backbone_path, map_location='cpu', weights_only=True, mmap=True)
    model = DFSBlockTransformer(**base['model_config'])
    model.load_state_dict(base['model'])
    base_step = base['step']
    del base
    model.requires_grad_(False).to(device).eval()
    initial = torch.load(head_path, map_location='cpu', weights_only=True)
    if initial['base_step'] != base_step or initial['cap'] < 7:
        raise ValueError('Expected a compatible initial draft head trained through position 7')
    head = LongDraftHead(**initial['model_config']).to(device).eval()
    head.load_state_dict(initial['state_dict'])
    return model, head, base_step, initial


def initialize_rollout_worker(backbone_path, head_path):
    global worker_models
    torch.set_num_threads(1)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    model, head, _, _ = load_models(backbone_path, head_path, device)
    worker_models = model, head


def collect_worker_circuit(roots):
    return collect_circuit(*worker_models, roots)


def collect_rollouts(model, head, cases, split, pool=None):
    roots = (roots for _, roots in cases)
    if pool is None:
        fragments = map(partial(collect_circuit, model, head), roots)
    else:
        fragments = pool.map(collect_worker_circuit, roots)
    rows = []
    for index, circuit_rows in enumerate(fragments, 1):
        rows.extend(circuit_rows)
        if index % 10 == 0 or index == len(cases):
            print(f'{split} rollouts {index}/{len(cases)}, supervised fragments {len(rows)}', flush=True)
    if not rows:
        raise ValueError(f'No supervised fragments in {split} rollouts')
    return TensorDataset(*(torch.from_numpy(np.stack(column)) for column in zip(*rows)))


def run_epoch(head, loader, cap, device, optimizer=None):
    totals = torch.zeros(2, device=device)
    for context, tokens, positions, masks, labels in loader:
        context, tokens, positions, masks, labels = (
            tensor.to(device, non_blocking=True) for tensor in (context, tokens, positions, masks, labels))
        state = head.initial_state(context)
        predictions = []
        for offset in range(1, cap - 1):
            state, logits = head.advance(state, tokens[:, offset - 1], positions[:, offset])
            if offset >= 2:
                predictions.append(logits)
        labels = labels[:, 2:cap - 1]
        count = (labels >= 0).sum()
        predictions = torch.stack(predictions, dim=1).masked_fill(~masks[:, 2:cap - 1], -1e9)
        loss = F.cross_entropy(predictions.flatten(0, 1), labels.flatten(), reduction='sum')
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            (loss / count.clamp_min(1)).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        totals += torch.stack((loss.detach(), count))
    loss, count = totals.tolist()
    if not count:
        raise ValueError(f'No supervised tokens for cap {cap}')
    return {'loss': loss / count, 'tokens': int(count)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('backbone', 'init-head', 'data', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--train-examples', type=int, default=128)
    parser.add_argument('--validation-examples', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--rollout-workers', type=int, default=1,
                        help='Number of independent single-GPU rollout workers')
    parser.add_argument('--resume-heads', type=Path,
                        help='Directory containing cap-5-best.pt and cap-7-best.pt')
    parser.add_argument('--seed', type=int, default=20261201)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.rollout_workers) < 1:
        parser.error('epochs, batch size and rollout workers must be positive')

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    model, reference, base_step, initial = load_models(args.backbone, args.init_head, device)
    args.output.mkdir(parents=True, exist_ok=False)
    num_inputs = model.config['num_inputs']
    train_cases = list(select_cases(args.data, 'train', args.train_examples, args.seed, num_inputs))
    validation_cases = list(select_cases(args.data, 'validation', args.validation_examples, args.seed, num_inputs))
    with (args.output / 'config.json').open('w') as log:
        json.dump({**vars(args), 'train_ids': [key for key, _ in train_cases],
                   'validation_ids': [key for key, _ in validation_cases]}, log, default=str, indent=2)
    if args.rollout_workers > 1:
        with ProcessPoolExecutor(args.rollout_workers, mp_context=mp.get_context('spawn'),
                                 initializer=initialize_rollout_worker,
                                 initargs=(args.backbone, args.init_head)) as pool:
            train = collect_rollouts(model, reference, train_cases, 'train', pool)
            validation = collect_rollouts(model, reference, validation_cases, 'validation', pool)
    else:
        train = collect_rollouts(model, reference, train_cases, 'train')
        validation = collect_rollouts(model, reference, validation_cases, 'validation')
    val_loader = DataLoader(validation, batch_size=args.batch_size, pin_memory=True)
    methods = {}
    for cap in (5, 7):
        head = LongDraftHead(**initial['model_config']).to(device)
        starting_head = initial
        if args.resume_heads is not None:
            starting_head = torch.load(args.resume_heads / f'cap-{cap}-best.pt',
                                       map_location='cpu', weights_only=True)
            if (starting_head.get('format') != 'circuit-dfs-long-draft-v1'
                    or starting_head['base_step'] != base_step or starting_head['cap'] != cap
                    or starting_head['model_config'] != initial['model_config']):
                raise ValueError(f'Invalid starting checkpoint for cap {cap}')
        head.load_state_dict(starting_head['state_dict'])
        optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4)
        loader = DataLoader(train, batch_size=args.batch_size, pin_memory=True, shuffle=True,
                            generator=torch.Generator().manual_seed(args.seed))
        best_loss = float('inf')
        checkpoint = args.output / f'cap-{cap}-best.pt'
        for epoch in range(1, args.epochs + 1):
            head.train()
            training_metrics = run_epoch(head, loader, cap, device, optimizer)
            head.eval()
            with torch.no_grad():
                validation_metrics = run_epoch(head, val_loader, cap, device)
            print(json.dumps(dict(event='epoch', cap=cap, epoch=epoch, train=training_metrics,
                                  validation=validation_metrics)), flush=True)
            if validation_metrics['loss'] < best_loss:
                best_loss = validation_metrics['loss']
                save_checkpoint(checkpoint, dict(format='circuit-dfs-long-draft-v1', model_config=initial['model_config'],
                                state_dict=head.state_dict(), base_step=base_step, step=epoch * len(loader),
                                cap=cap, init_head_step=starting_head['step'], validation=validation_metrics))
        head.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)['state_dict'])
        for label, weights in (('reference', reference), ('trained', head.eval())):
            methods[f'{label}_block_{cap}'] = partial(dfs_block_verified_greedy, model, block_size=cap,
                                                     long_head=weights, include_generated_tokens=True)

    print('Validating end-to-end decode on the validation split', flush=True)
    for method in methods.values():
        method(validation_cases[0][1])
    order = list(methods)
    with (args.output / 'validation-results.jsonl').open('w') as log:
        results = []
        for index, (key, roots) in enumerate(validation_cases):
            case = dict(file=key, group='validation', roots=roots, truth=compute_tts(roots, num_inputs),
                        original_ands=count_num_ands(roots))
            offset = index % len(order)
            runs = {name: [measure(methods[name], case, device, num_inputs)] for name in order[offset:] + order[:offset]}
            result = dict(file=key, group='validation', original_ands=case['original_ands'], methods=runs)
            results.append(result)
            log.write(json.dumps(result) + '\n')
            log.flush()
    (args.output / 'validation-summary.json').write_text(json.dumps(summarize(results, order), indent=2) + '\n')
    print('Finished training and validation', flush=True)


if __name__ == '__main__':
    main()
