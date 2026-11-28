#!/usr/bin/env python3
"""Prepare addressed (b,e,f) examples or train the joint Block policy with DDP."""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from circuit_transformer.block import BlockTransformer
from circuit_transformer.block_training import PackedBlocks, collate_packed, prepare_data, unpack_positions, validate_data_extension, resume_batch_offset


def atomic_save(payload, path):
    temporary = str(path) + '.tmp'
    torch.save(payload, temporary)
    os.replace(temporary, path)


def train(args):
    torch.set_num_threads(args.cpu_threads)
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    local = int(os.environ.get('LOCAL_RANK', 0))
    if args.device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; do not silently run the requested GPU job on CPU')
        torch.cuda.set_device(local)
        device = torch.device('cuda', local)
    else:
        device = torch.device('cpu')
    if world > 1:
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
    output = Path(args.output)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        if (output / 'latest.pt').exists() and not args.resume:
            raise ValueError('Output already has a checkpoint: use --resume or a fresh directory')
        (output / 'config.json').write_text(json.dumps(vars(args), indent=2))
    if world > 1:
        dist.barrier()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    dataset, validation = PackedBlocks(args.data, 'train'), PackedBlocks(args.data, 'validation')
    sampler = DistributedSampler(dataset, world, rank, shuffle=True, seed=args.seed, drop_last=True)
    valid_sampler = DistributedSampler(validation, world, rank, shuffle=False, drop_last=False)
    loader_options = dict(batch_size=args.micro_batch, num_workers=args.workers,
                          collate_fn=collate_packed, pin_memory=device.type == 'cuda')
    if args.workers:
        loader_options.update(persistent_workers=True, prefetch_factor=2, multiprocessing_context='spawn')
    loader = DataLoader(dataset, sampler=sampler, drop_last=True, **loader_options)
    valid_loader = DataLoader(validation, sampler=valid_sampler, **loader_options)
    if len(loader) < args.accumulation:
        raise ValueError('Dataset is too small for a complete optimizer step')
    model = BlockTransformer(embedding_width=args.width, num_layers=args.layers,
                             num_attention_heads=args.heads, intermediate_size=4 * args.width,
                             mixed_precision=device.type == 'cuda').to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(.9, .98), eps=1e-8,
                                  weight_decay=.01)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == 'cuda')
    step = epoch = offset = 0
    elapsed_before, best = 0., float('inf')
    max_steps = args.max_steps
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if checkpoint['model_config'] != model.config:
            raise ValueError('Resume model configuration mismatch')
        extending = checkpoint['data_manifest'] != dataset.manifest
        if extending:
            if not args.allow_data_extension:
                raise ValueError('Resume dataset manifest mismatch')
            validate_data_extension(checkpoint['data_manifest'], dataset.manifest)
        if checkpoint['effective_batch'] != args.micro_batch * world * args.accumulation:
            raise ValueError('Resume requires the same effective batch')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scaler.load_state_dict(checkpoint['scaler'])
        step, epoch, offset = checkpoint['step'], checkpoint['epoch'], checkpoint['offset']
        offset = resume_batch_offset(checkpoint, args.micro_batch, world)
        elapsed_before, best = checkpoint['elapsed_seconds'], checkpoint['best_validation_loss']
        if extending:
            # A new permutation over the enlarged corpus starts at its first
            # batch; preserve model/optimizer/scaler/LR warmup progress.
            epoch, offset = 0, 0
            max_steps = args.max_steps
        else:
            max_steps = max_steps or checkpoint['max_steps']
        del checkpoint
    parallel = DistributedDataParallel(model, device_ids=[local] if device.type == 'cuda' else None) if world > 1 else model
    if rank == 0:
        print(json.dumps(dict(event='start', world=world, train_examples=len(dataset),
                              validation_examples=len(validation), parameters=sum(p.numel() for p in model.parameters()),
                              effective_batch=args.micro_batch * world * args.accumulation,
                              hours=args.hours, resumed_step=step)), flush=True)
    start, last_save, last_log = time.monotonic(), time.monotonic(), time.monotonic()
    window_examples, window_loss, window_steps = 0, 0., 0
    validation_loss = None
    log = open(output / 'metrics.jsonl', 'a', buffering=1) if rank == 0 else None

    def emit(record):
        if rank == 0:
            record['step'] = step
            print(json.dumps(record), flush=True)
            log.write(json.dumps(record) + '\n')

    def save(name='latest.pt'):
        nonlocal last_save
        if world > 1:
            dist.barrier()
        if rank == 0:
            atomic_save(dict(format='circuit-block-training-v1', model_config=model.config,
                             model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                             step=step, epoch=epoch, offset=offset, max_steps=max_steps,
                             elapsed_seconds=elapsed_before + time.monotonic() - start,
                             best_validation_loss=best, data_manifest=dataset.manifest,
                             effective_batch=args.micro_batch * world * args.accumulation,
                             args=vars(args)), output / name)
            emit(dict(event='checkpoint', file=name))
        if world > 1:
            dist.barrier()
        last_save = time.monotonic()

    def validate():
        parallel.eval()
        totals = torch.zeros(6, device=device)
        with torch.no_grad():
            for i, batch in enumerate(valid_loader):
                if i >= args.validation_batches:
                    break
                batch = unpack_positions(batch, device)
                loss, metrics = parallel(batch)
                count = len(batch['label'])
                totals[0] += loss * count
                totals[1] += count
                totals[2:] += metrics
        if world > 1:
            dist.all_reduce(totals)
        values = totals.cpu().tolist()
        parallel.train()
        return dict(event='validation', loss=values[0] / max(values[1], 1),
                    accuracy=values[2] / max(values[1], 1), blocks=int(values[3]),
                    block_accuracy=values[4] / max(values[3], 1),
                    class_accuracy=values[5] / max(values[3], 1), examples=int(values[1]))

    stopping = False
    try:
        while not stopping:
            sampler.set_epoch(epoch)
            parallel.train()
            optimizer.zero_grad(set_to_none=True)
            micro_count = 0
            for index, batch in enumerate(loader):
                if index < offset:
                    continue
                sync = (micro_count + 1) % args.accumulation == 0
                manager = parallel.no_sync() if world > 1 and not sync else contextlib.nullcontext()
                with manager:
                    batch = unpack_positions(batch, device)
                    loss, _ = parallel(batch)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite loss; refusing to continue')
                    scaler.scale(loss / args.accumulation).backward()
                micro_count += 1
                window_loss += float(loss.detach()) / args.accumulation
                window_examples += len(batch['label']) * world
                if not sync:
                    continue
                step += 1
                progress = max(0., (step - args.warmup_steps) / max(1, max_steps - args.warmup_steps)) if max_steps else 0.
                lr = args.lr * min(1., step / max(1, args.warmup_steps)) * (.1 + .9 * .5 * (1 + math.cos(math.pi * min(1., progress))))
                for group in optimizer.param_groups:
                    group['lr'] = lr
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                offset = index + 1
                window_steps += 1
                if step % args.log_every == 0:
                    if device.type == 'cuda':
                        torch.cuda.synchronize()
                    seconds = time.monotonic() - last_log
                    throughput = window_examples / seconds
                    if not max_steps and step >= args.calibration_steps:
                        remaining = max(0., args.hours * 3600 - elapsed_before - (time.monotonic() - start))
                        # Reserve 10% for validation and checkpoint I/O. Wall
                        # time is also checked independently at every step.
                        max_steps = step + int(.9 * remaining * window_steps / seconds)
                        emit(dict(event='budget_calibrated', max_steps=max_steps,
                                  examples_per_second=throughput, estimated_examples=max_steps * args.micro_batch * world * args.accumulation))
                    emit(dict(event='train', loss=window_loss / window_steps, lr=lr,
                              examples_per_second=throughput, epoch=epoch,
                              hours_elapsed=(elapsed_before + time.monotonic() - start) / 3600,
                              peak_gpu_gib=torch.cuda.max_memory_allocated(device) / 2**30 if device.type == 'cuda' else 0,
                              loss_scale=scaler.get_scale(), skipped_step=scaler.get_scale() < old_scale))
                    window_examples = window_steps = 0
                    window_loss, last_log = 0., time.monotonic()
                if step % args.validate_every == 0:
                    record = validate()
                    validation_loss = record['loss']
                    emit(record)
                    if validation_loss < best:
                        best = validation_loss
                        save('best.pt')
                    # Exclude validation/save overhead from the next throughput.
                    last_log = time.monotonic()
                    window_examples = window_steps = 0
                    window_loss = 0.
                stop = torch.tensor(int((max_steps > 0 and step >= max_steps) or
                                        elapsed_before + time.monotonic() - start >= args.hours * 3600), device=device)
                if world > 1:
                    dist.broadcast(stop, 0)
                stopping = bool(stop.item())
                if time.monotonic() - last_save >= args.save_minutes * 60 or stopping:
                    save()
                if stopping:
                    break
            if not stopping:
                # Discard an incomplete final accumulation, with no optimizer
                # update and no gradients carried across epoch boundaries.
                optimizer.zero_grad(set_to_none=True)
                window_loss = 0.
                window_examples = window_steps = 0
                last_log = time.monotonic()
                epoch, offset = epoch + 1, 0
                if args.refresh_data_dir:
                    manifest_path = Path(args.refresh_data_dir) / 'manifest.json'
                    ready = [False]
                    if rank == 0 and manifest_path.exists():
                        try:
                            json.loads(manifest_path.read_text())
                            ready[0] = True
                        except (OSError, json.JSONDecodeError):
                            pass  # The encoder may still be writing its manifest.
                    if world > 1:
                        dist.broadcast_object_list(ready, src=0)
                    if ready[0]:
                        refreshed = PackedBlocks(args.refresh_data_dir, 'train')
                        if refreshed.manifest != dataset.manifest:
                            validate_data_extension(dataset.manifest, refreshed.manifest)
                            dataset = refreshed
                            sampler = DistributedSampler(dataset, world, rank, shuffle=True,
                                                         seed=args.seed, drop_last=True)
                            loader = DataLoader(dataset, sampler=sampler, drop_last=True, **loader_options)
                            emit(dict(event='dataset_extended', train_examples=len(dataset),
                                      data_dir=args.refresh_data_dir, epoch=epoch))
        record = validate()
        emit(record)
        if record['loss'] < best:
            best = record['loss']
            save('best.pt')
        save()
        if rank == 0:
            (output / 'finished.json').write_text(json.dumps(dict(step=step, epoch=epoch,
                elapsed_seconds=elapsed_before + time.monotonic() - start,
                validation=record, reason='step_or_time_budget'), indent=2))
    finally:
        if log:
            log.close()
        if world > 1:
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare')
    prepare.add_argument('--data-dir', required=True)
    prepare.add_argument('--output', required=True)
    prepare.add_argument('--max-files', type=int, default=300000)
    prepare.add_argument('--contexts', type=int, default=4)
    prepare.add_argument('--workers', type=int, default=8)
    prepare.add_argument('--max-length', type=int, default=200)
    prepare.add_argument('--seed', type=int, default=20261127)
    prepare.add_argument('--prepare-hours', type=float, default=0,
                         help='Stop encoding at this budget, keeping completed examples (0: no limit)')
    fit = sub.add_parser('train')
    fit.add_argument('--data', required=True)
    fit.add_argument('--output', required=True)
    fit.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    fit.add_argument('--micro-batch', type=int, default=64)
    fit.add_argument('--accumulation', type=int, default=4)
    fit.add_argument('--workers', type=int, default=4)
    fit.add_argument('--cpu-threads', type=int, default=4)
    fit.add_argument('--width', type=int, default=512)
    fit.add_argument('--layers', type=int, default=12)
    fit.add_argument('--heads', type=int, default=8)
    fit.add_argument('--lr', type=float, default=2e-4)
    fit.add_argument('--warmup-steps', type=int, default=1000)
    fit.add_argument('--hours', type=float, default=60)
    fit.add_argument('--max-steps', type=int, default=0)
    fit.add_argument('--calibration-steps', type=int, default=30)
    fit.add_argument('--log-every', type=int, default=10)
    fit.add_argument('--validate-every', type=int, default=1000)
    fit.add_argument('--validation-batches', type=int, default=40)
    fit.add_argument('--save-minutes', type=float, default=30)
    fit.add_argument('--seed', type=int, default=20261127)
    fit.add_argument('--resume')
    fit.add_argument('--allow-data-extension', action='store_true',
                     help='Resume on an appended training-shard prefix; validation must remain identical')
    fit.add_argument('--refresh-data-dir',
                     help='At epoch boundaries, adopt a completed enlarged corpus from this directory')
    args = parser.parse_args()
    if args.command == 'prepare':
        if min(args.max_files, args.contexts, args.workers, args.max_length) < 1:
            parser.error('Preparation sizes and worker count must be positive')
        torch.set_num_threads(1)
        result = prepare_data(args.data_dir, args.output, args.max_files, args.contexts,
                              args.workers, args.max_length, seed=args.seed,
                              max_seconds=args.prepare_hours * 3600 if args.prepare_hours > 0 else None)
        print(json.dumps(result, indent=2), flush=True)
    else:
        if min(args.micro_batch, args.accumulation, args.log_every, args.validate_every, args.hours, args.validation_batches) <= 0 or args.workers < 0:
            parser.error('Training sizes/intervals must be positive and workers nonnegative')
        train(args)


if __name__ == '__main__':
    main()
