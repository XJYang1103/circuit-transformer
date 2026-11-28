#!/usr/bin/env python3
"""Prepare and train rooted DFS fragments on GPU 0, without waiting for all data."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.data import DataLoader

from circuit_transformer.dfs_block import DFSBlockTransformer
from circuit_transformer.dfs_block_data import DFSData, collate, prepare, to_device


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def save(path, payload):
    temp = str(path) + '.tmp'
    torch.save(payload, temp)
    os.replace(temp, path)


def fit(config, run, resume=None):
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('GPU 0 unavailable; refusing an accidental CPU long run')
    torch.cuda.set_device(0)
    device = torch.device('cuda:0')
    torch.manual_seed(config['seed'])
    output = run / 'training'
    output.mkdir(exist_ok=bool(resume))
    model = DFSBlockTransformer(**config['model'], mixed_precision=True)
    model.initialize_backbone(config['pretrained_backbone'])
    model.to(device)
    base = list(model.backbone.parameters())
    base_ids = {id(p) for p in base}
    heads = [p for p in model.parameters() if id(p) not in base_ids]
    optimizer = torch.optim.AdamW([dict(params=base, lr=config['backbone_lr']),
                                  dict(params=heads, lr=config['head_lr'])], betas=(.9, .98), eps=1e-8, weight_decay=.01)
    scaler = torch.amp.GradScaler('cuda')
    deadline = datetime.fromisoformat(config['deadline_utc']).timestamp()
    data = run / 'data'
    step, epoch, offset, best, max_steps = 0, 0, 0, float('inf'), 0
    resume_manifest = None
    elapsed_before = 0.
    if resume:
        c = torch.load(resume, map_location=device, weights_only=True)
        if c['format'] != 'circuit-dfs-fragment-training-v1' or c['model_config'] != model.config:
            raise ValueError('Not a matching DFS fragment checkpoint')
        if c['effective_batch'] != config['micro_batch'] * config['accumulation']:
            raise ValueError('Resume requires the same effective batch')
        if c['config']['deadline_utc'] != config['deadline_utc']:
            raise ValueError('Resume must preserve the configured absolute deadline')
        model.load_state_dict(c['model'])
        optimizer.load_state_dict(c['optimizer'])
        scaler.load_state_dict(c['scaler'])
        step, epoch, best, max_steps = c['step'], c['epoch'], c['best_validation_loss'], c['max_steps']
        consumed = c['offset'] * c['config']['micro_batch']
        offset, remainder = divmod(consumed, config['micro_batch'])
        if remainder:
            raise ValueError('Resume data position does not align with the new batch')
        resume_manifest, elapsed_before = c['data_manifest'], c['elapsed_seconds']
        del c
    log = (output / 'metrics.jsonl').open('a', buffering=1)
    start = last_log = last_save = time.monotonic()
    window_examples = window_steps = 0
    window_loss = 0.
    def emit(event, **values):
        record = dict(event=event, step=step, utc=datetime.now(timezone.utc).isoformat(), **values)
        print(json.dumps(record), flush=True)
        log.write(json.dumps(record) + '\n')
    def checkpoint(name='latest.pt'):
        nonlocal last_save
        save(output / name, dict(format='circuit-dfs-fragment-training-v1', model_config=model.config,
             model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
             step=step, epoch=epoch, offset=offset, max_steps=max_steps, best_validation_loss=best,
             data_manifest=dataset.manifest, effective_batch=config['micro_batch'] * config['accumulation'],
             config=config, elapsed_seconds=elapsed_before + time.monotonic() - start))
        emit('checkpoint', file=name)
        last_save = time.monotonic()
    def loader(dataset, indices=None):
        return DataLoader(dataset, batch_size=config['micro_batch'], sampler=indices,
                          num_workers=config['train_workers'], collate_fn=collate, pin_memory=True,
                          multiprocessing_context='spawn' if config['train_workers'] else None,
                          drop_last=indices is not None)
    validation = DFSData(data, 'validation')
    def validate():
        model.eval()
        totals = torch.zeros(8, device=device)
        with torch.no_grad():
            for batch in loader(validation):
                _, metrics = model(to_device(batch, device))
                totals += metrics
        v = totals.cpu().tolist()
        model.train()
        record = dict(loss=(v[0] + .1 * v[1]) / max(v[2], 1), node_nll=v[0] / max(v[2], 1),
                      fragment_accuracy=v[4] / max(v[3], 1), gate_fragment_accuracy=v[6] / max(v[5], 1),
                      first_accuracy=v[7] / max(v[3], 1), fragments=int(v[3]), nodes=int(v[2]),
                      average_fragment_nodes=v[2] / max(v[3], 1), circuits=len(validation))
        emit('validation', **record)
        return record
    dataset = DFSData(data, 'train', resume_manifest)
    emit('start', device=torch.cuda.get_device_name(0), world_size=1,
         effective_batch=config['micro_batch'] * config['accumulation'],
         train_circuits=len(dataset), validation_circuits=len(validation),
         parameters=sum(p.numel() for p in model.parameters()), pretrained=config['pretrained_backbone'])
    stopping = False
    try:
        while not stopping:
            updated = DFSData(data, 'train')
            if updated.manifest['train'][:len(dataset.manifest['train'])] != dataset.manifest['train']:
                raise RuntimeError('Producer changed an existing training shard')
            if offset == 0 and len(updated) != len(dataset):
                dataset = updated
                emit('dataset_extended', train_circuits=len(dataset))
            generator = torch.Generator().manual_seed(config['seed'] + epoch)
            indices = torch.randperm(len(dataset), generator=generator).tolist()[offset * config['micro_batch']:]
            model.train()
            optimizer.zero_grad(set_to_none=True)
            micro = 0
            for index, batch in enumerate(loader(dataset, indices), start=offset):
                batch = to_device(batch, device)
                loss, metrics = model(batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite DFS-fragment loss')
                scaler.scale(loss / config['accumulation']).backward()
                micro += 1
                window_loss += float(loss.detach()) / config['accumulation']
                window_examples += len(batch['source'])
                if micro % config['accumulation']:
                    continue
                step += 1
                progress = max(0., (step - config['warmup_steps']) / max(1, max_steps - config['warmup_steps'])) if max_steps else 0.
                factor = min(1., step / config['warmup_steps']) * (.1 + .45 * (1 + math.cos(math.pi * min(progress, 1.))))
                for group, rate in zip(optimizer.param_groups, [config['backbone_lr'], config['head_lr']]):
                    group['lr'] = rate * factor
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                offset = index + 1
                window_steps += 1
                if step % 10 == 0:
                    torch.cuda.synchronize()
                    seconds = time.monotonic() - last_log
                    if not max_steps and step >= 100:
                        max_steps = step + max(1, int(.9 * (deadline - time.time()) * window_steps / seconds))
                        emit('budget_calibrated', max_steps=max_steps)
                    emit('train', loss=window_loss / max(window_steps, 1), epoch=epoch,
                         circuits_per_second=window_examples / seconds, train_circuits=len(dataset),
                         backbone_lr=optimizer.param_groups[0]['lr'], head_lr=optimizer.param_groups[1]['lr'],
                         peak_gpu_gib=torch.cuda.max_memory_allocated() / 2**30,
                         loss_scale=scaler.get_scale(), skipped_step=scaler.get_scale() < previous_scale)
                    window_examples = window_steps = 0
                    window_loss, last_log = 0., time.monotonic()
                if step % config['validate_every'] == 0:
                    result = validate()
                    if result['loss'] < best:
                        best = result['loss']
                        checkpoint('best.pt')
                    last_log = time.monotonic()
                    window_examples = window_steps = 0
                    window_loss = 0.
                stopping = time.time() >= deadline or (max_steps > 0 and step >= max_steps)
                if step == 10 or time.monotonic() - last_save >= 600 or stopping:
                    checkpoint()
                if stopping:
                    break
            if not stopping:
                epoch, offset = epoch + 1, 0
                # Incomplete accumulation is not carried into the next epoch.
                optimizer.zero_grad(set_to_none=True)
                window_examples = window_steps = 0
                window_loss, last_log = 0., time.monotonic()
        result = validate()
        if result['loss'] < best:
            best = result['loss']
            checkpoint('best.pt')
        checkpoint()
        write_json(output / 'finished.json', dict(step=step, validation=result, reason='deadline_or_step_budget'))
    finally:
        log.close()


def launch(config, run):
    run.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    source = run / 'source'
    shutil.copytree(root / 'circuit_transformer', source / 'circuit_transformer', ignore=shutil.ignore_patterns('__pycache__'))
    (source / 'scripts').mkdir()
    shutil.copy2(__file__, source / 'scripts/train_dfs_block.py')
    write_json(run / 'source_sha256.json', {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*.py')})
    write_json(run / 'config.json', config)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    state = dict(pid=os.getpid(), started_utc=datetime.now(timezone.utc).isoformat(),
                 config=config, active_gpus=[0], world_size=1)
    def status(phase, **extra):
        state.update(phase=phase, updated_utc=datetime.now(timezone.utc).isoformat(), **extra)
        write_json(run / 'status.json', state)
    command = [sys.executable, str(source / 'scripts/train_dfs_block.py')]
    with open(run / 'prepare.log', 'a') as preparation_log, open(run / 'train.log', 'a') as training_log:
        producer = subprocess.Popen(command + ['prepare', '--config', str(run / 'config.json'), '--run', str(run)],
                                    cwd=source, env=env, stdout=preparation_log, stderr=subprocess.STDOUT, start_new_session=True)
        status('preparing_bootstrap', prepare_pid=producer.pid)
        try:
            bootstrap_deadline = time.monotonic() + 1800
            while True:
                if producer.poll() not in (None, 0):
                    raise RuntimeError('Data encoding failed; see prepare.log')
                path = run / 'data/manifest.json'
                if path.exists():
                    manifest = json.loads(path.read_text())
                    if sum(s['records'] for s in manifest['train']) >= config['micro_batch'] * config['accumulation']:
                        break
                if time.monotonic() > bootstrap_deadline:
                    raise RuntimeError('No initial trainable shard within 30 minutes')
                time.sleep(2)
            trainer = subprocess.Popen(command + ['train', '--config', str(run / 'config.json'), '--run', str(run)],
                                      cwd=source, env=env, stdout=training_log, stderr=subprocess.STDOUT, start_new_session=True)
            status('training', child_pid=trainer.pid, prepare_pid=producer.pid)
            code = trainer.wait()
            if code:
                raise RuntimeError(f'Training exited with status {code}; see train.log')
            status('completed')
        except BaseException as exc:
            status('failed', error=repr(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['launch', 'prepare', 'train'])
    parser.add_argument('--config', required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--resume')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    run = Path(args.run).resolve()
    if args.command == 'launch':
        launch(config, run)
    elif args.command == 'prepare':
        torch.set_num_threads(1)
        prepare(config['selected_files'], run / 'data', config['max_train_circuits'],
                config['validation_circuits'], config['prepare_workers'], config['seed'])
    else:
        fit(config, run, args.resume)


if __name__ == '__main__':
    main()
