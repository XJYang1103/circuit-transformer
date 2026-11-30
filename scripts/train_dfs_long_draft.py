#!/usr/bin/env python3
"""Fit a recurrent DFS draft head while keeping the existing model frozen."""

import argparse
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from circuit_transformer.dfs_block import DFSBlockTransformer
from circuit_transformer.dfs_block_data import DFSData, collate, to_device
from circuit_transformer.dfs_long_draft import LongDraftHead


def rooted_tails(target, gate_start, cap):
    rows, roots = (target >= gate_start).nonzero(as_tuple=True)
    indices = roots[:, None] + torch.arange(1, cap, device=target.device)
    tokens = F.pad(target, (0, cap - 1))[rows[:, None], indices]
    # A gate adds one pending DFS slot. A literal consumes one.
    delta = torch.where(tokens >= gate_start, 1, -1)
    pending_before = F.pad(delta.cumsum(dim=1)[:, :-1], (1, 0)) + 2
    valid = ((pending_before > 0) & (tokens >= 2)).cumprod(dim=1).bool()
    extended = valid[:, 2]
    return rows[extended], roots[extended], indices[extended], tokens[extended], valid[extended]


def batch_objective(model, head, batch, cap, distillation_weight):
    target, positions = batch['target'], batch['target_pos']
    rows, roots, indices, tokens, valid = rooted_tails(target, model.gate_start, cap)
    if not len(roots):
        return None, None

    safe_indices = indices.clamp_max(target.shape[1] - 1)
    tail_positions = positions[rows[:, None], safe_indices]
    with torch.no_grad():
        logits, cache = model.backbone(dict(
            inputs=batch['source'], enc_pos_encoding=batch['source_pos'],
            targets=target, dec_pos_encoding=positions,
            dec_action_mask=torch.ones((*target.shape, model.n + 2), dtype=torch.bool, device=target.device),
        ))
        context = model._gate_context(cache['outputs'][rows, roots], target[rows, roots], positions[rows, roots])
        teacher = logits[rows[:, None], safe_indices[:, 2:], 2:].float()
        teacher_prob = teacher.softmax(dim=-1)
        teacher_log_prob = teacher.log_softmax(dim=-1)

    state = head.initial_state(context)
    predictions = []
    safe_tokens = tokens.clamp_min(2)
    for offset in range(1, cap - 1):
        state, logits = head.advance(state, safe_tokens[:, offset - 1], tail_positions[:, offset])
        if offset >= 2:
            predictions.append(logits)

    labels = safe_tokens[:, 2:] - 2
    mask = valid[:, 2:]
    log_prob = torch.stack(predictions, dim=1).float().log_softmax(dim=-1)
    gold_nll = -log_prob.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    teacher_kl = (teacher_prob * (teacher_log_prob - log_prob)).sum(dim=-1)
    counts = mask.sum(dim=0)
    gold_nll = (gold_nll * mask).sum(dim=0)
    teacher_kl = (teacher_kl * mask).sum(dim=0)
    loss = ((1 - distillation_weight) * gold_nll + distillation_weight * teacher_kl).sum() / counts.sum()
    with torch.no_grad():
        predicted = log_prob.argmax(dim=-1)
        metrics = torch.stack((counts, gold_nll, teacher_kl,
                               ((predicted == labels) & mask).sum(dim=0),
                               ((predicted == teacher.argmax(dim=-1)) & mask).sum(dim=0))).detach()
    return loss, metrics


def describe(metrics, distillation_weight):
    count, nll, kl, gold, teacher = metrics.cpu().tolist()
    total = sum(count)
    if not total:
        raise ValueError('No rooted DFS targets at offsets 4 and beyond')
    return dict(loss=((1 - distillation_weight) * sum(nll) + distillation_weight * sum(kl)) / total,
                gold_nll=sum(nll) / total, teacher_kl=sum(kl) / total,
                gold_accuracy=sum(gold) / total, teacher_accuracy=sum(teacher) / total,
                tokens_by_offset=[int(value) for value in count],
                teacher_accuracy_by_offset=[hits / samples if samples else None for hits, samples in zip(teacher, count)])


def save_checkpoint(path, payload):
    temp = path.with_suffix('.tmp')
    torch.save(payload, temp)
    temp.replace(path)


def train(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Select one training GPU with CUDA_VISIBLE_DEVICES')
    device = torch.device('cuda:0')
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    base = torch.load(args.backbone, map_location='cpu', weights_only=True, mmap=True)
    if base['format'] != 'circuit-dfs-fragment-training-v1':
        raise ValueError('Expected a rooted DFS fragment training checkpoint')
    model = DFSBlockTransformer(**base['model_config'])
    model.load_state_dict(base['model'])
    base_step = base['step']
    del base
    model.requires_grad_(False).eval().to(device)
    head_config = dict(backbone_width=model.backbone.width, position_width=2 * model.config['max_tree_depth'],
                       num_nodes=model.n, state_width=args.state_width)
    head = LongDraftHead(**head_config).to(device)
    init_step = None
    if args.init_head is not None:
        initial = torch.load(args.init_head, map_location='cpu', weights_only=True)
        if (initial.get('format') != 'circuit-dfs-long-draft-v1' or initial['model_config'] != head_config
                or initial['base_step'] != base_step or initial['cap'] != args.cap):
            raise ValueError('Initial draft head does not match the frozen model, head dimensions, or length')
        head.load_state_dict(initial['state_dict'])
        init_step = initial['step']
        del initial
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate)
    train_data, validation_data = DFSData(args.data, 'train'), DFSData(args.data, 'validation')
    generator = torch.Generator().manual_seed(args.seed)
    if args.epochs is not None:
        examples = args.train_examples if args.train_examples is not None else len(train_data)
        epochs = args.epochs
    else:
        examples = (args.steps if args.steps is not None else 300) * args.batch_size
        epochs = 1
    if examples > len(train_data):
        raise ValueError('Requested distinct training examples exceed the training split')
    steps_per_epoch = math.ceil(examples / args.batch_size)
    total_steps = steps_per_epoch * epochs
    train_indices = torch.randperm(len(train_data), generator=generator)[:examples].tolist()
    val_indices = torch.randperm(len(validation_data), generator=generator)[:args.validation_size].tolist()
    val_loader = DataLoader(Subset(validation_data, val_indices), batch_size=args.batch_size, collate_fn=collate, pin_memory=True)
    started = time.monotonic()

    def training_batches():
        for epoch in range(epochs):
            indices = train_indices
            if epoch:
                indices = [train_indices[i] for i in torch.randperm(len(train_indices), generator=generator).tolist()]
            loader = DataLoader(Subset(train_data, indices), batch_size=args.batch_size, collate_fn=collate,
                                pin_memory=True)
            for batch in loader:
                yield epoch + 1, batch

    with (output / 'metrics.jsonl').open('x', buffering=1) as log:
        def emit(event, **values):
            record = json.dumps(dict(event=event, elapsed_seconds=round(time.monotonic() - started, 2), **values))
            log.write(record + '\n')
            print(record, flush=True)

        def validate(step):
            head.eval()
            totals = torch.zeros(5, args.cap - 3, device=device)
            with torch.no_grad():
                for batch in val_loader:
                    _, metrics = batch_objective(model, head, to_device(batch, device), args.cap, args.distillation_weight)
                    if metrics is not None:
                        totals += metrics
            result = describe(totals, args.distillation_weight)
            emit('validation', step=step, circuits=len(val_indices), **result)
            head.train()
            return result

        emit('start', gpu=torch.cuda.get_device_name(device), base_step=base_step, base_checkpoint=str(args.backbone),
             train_split=len(train_data), validation_split=len(validation_data), training_examples=len(train_indices),
             epochs=epochs, total_steps=total_steps, presentations=epochs * len(train_indices),
             init_head=str(args.init_head) if args.init_head else None, init_head_step=init_step,
             validation_examples=len(val_indices), batch_size=args.batch_size, cap=args.cap,
             distilled_teacher_weight=args.distillation_weight, learning_rate=args.learning_rate, seed=args.seed,
             parameters=sum(parameter.numel() for parameter in head.parameters()))
        baseline = validate(0)
        last_report = time.monotonic()
        totals = torch.zeros(5, args.cap - 3, device=device)
        circuits = 0
        best_loss = baseline['loss'] if args.init_head is not None else float('inf')
        if args.init_head is not None:
            save_checkpoint(output / 'best.pt', dict(format='circuit-dfs-long-draft-v1', model_config=head_config,
                            state_dict=head.state_dict(), base_step=base_step, step=0, cap=args.cap,
                            init_head_step=init_step, validation=baseline))
        updates = 0
        for step, (epoch, batch) in enumerate(training_batches(), 1):
            optimizer.zero_grad(set_to_none=True)
            batch = to_device(batch, device)
            loss, metrics = batch_objective(model, head, batch, args.cap, args.distillation_weight)
            if loss is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                updates += 1
                totals += metrics
            circuits += len(batch['source'])
            epoch_end = step % steps_per_epoch == 0
            checkpoint_due = step % args.checkpoint_every == 0 or epoch_end
            if step % args.log_every == 0 or checkpoint_due:
                torch.cuda.synchronize()
                emit('train', step=step, epoch=epoch, updates=updates,
                     circuits_per_second=circuits / (time.monotonic() - last_report),
                     peak_gpu_gib=torch.cuda.max_memory_allocated() / 2**30, **describe(totals, args.distillation_weight))
                totals.zero_()
                circuits = 0
                last_report = time.monotonic()
            if checkpoint_due:
                result = validate(step)
                payload = dict(format='circuit-dfs-long-draft-v1', model_config=head_config,
                               state_dict=head.state_dict(), base_step=base_step, step=step, epoch=epoch,
                               init_head_step=init_step, cap=args.cap,
                               validation=result)
                save_checkpoint(output / f'step-{step}.pt', payload)
                if result['loss'] < best_loss:
                    best_loss = result['loss']
                    save_checkpoint(output / 'best.pt', payload)
                    emit('best_checkpoint', step=step, path=str(output / 'best.pt'))
                last_report = time.monotonic()
        emit('finished', step=total_steps, epochs=epochs, updates=updates, best_validation_loss=best_loss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backbone', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument('--steps', type=int, help='Single-pass optimizer steps (default: 300)')
    schedule.add_argument('--epochs', type=int, help='Number of complete shuffled passes on the selected examples')
    parser.add_argument('--train-examples', type=int, help='Distinct training circuits for --epochs (default: all)')
    parser.add_argument('--init-head', type=Path, help='Warm-start the head weights from an earlier run')
    parser.add_argument('--cap', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--validation-size', type=int, default=512)
    parser.add_argument('--state-width', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--distillation-weight', type=float, default=0.75)
    parser.add_argument('--checkpoint-every', type=int, default=100)
    parser.add_argument('--log-every', type=int, default=20)
    parser.add_argument('--seed', type=int, default=20261130)
    args = parser.parse_args()
    if args.cap < 4 or not 0 <= args.distillation_weight <= 1:
        parser.error('Expected cap >= 4 and distillation-weight within [0, 1]')
    if any(v is not None and v < 1 for v in (args.epochs, args.steps, args.train_examples, args.batch_size,
                                              args.validation_size, args.checkpoint_every, args.log_every)):
        parser.error('Training counts and intervals must be positive')
    if args.train_examples is not None and args.epochs is None:
        parser.error('--train-examples requires --epochs')
    train(args)


if __name__ == '__main__':
    main()
