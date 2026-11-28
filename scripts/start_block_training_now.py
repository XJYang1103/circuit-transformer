#!/usr/bin/env python3
"""Start training on completed shards while the existing encoder continues.

Own the existing job after its preparation-only supervisor is retired. Train a
1000-step initial stage, then resume on all encoded shards, with identical
validation data and unchanged optimizer/scaler progress.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np


def continue_training(run, state):
    """Resume immediately; adopt the full corpus later at an epoch boundary."""
    config = state['config']
    previous = state['pid']
    raw = (Path('/proc') / str(previous) / 'cmdline').read_bytes()
    if b'start_block_training_now.py' not in raw:
        raise RuntimeError('Supervisor PID mismatch')
    data = run / 'data'
    view = run / 'continued_data'
    view.mkdir(exist_ok=False)
    manifest = json.loads((run / 'initial_data/manifest.json').read_text())
    manifest['train'] = []
    for entry in manifest['validation']:
        (view / entry['file']).symlink_to(data / entry['file'])
    for path in sorted(data.glob('train-*.npy')):
        if time.time() - path.stat().st_mtime < 10:
            break
        try:
            array = np.load(path, mmap_mode='r', allow_pickle=False)
            count = len(array)
            del array
        except (ValueError, OSError):
            break
        (view / path.name).symlink_to(path)
        manifest['train'].append(dict(file=path.name, records=count))
    from circuit_transformer.block_training import validate_data_extension
    validate_data_extension(json.loads((run / 'initial_data/manifest.json').read_text()), manifest)
    (view / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    snapshot = run / 'source'
    root = Path(__file__).resolve().parents[1]
    # Update the orchestration/data-refresh code before resuming; model weights
    # and their architecture are unchanged.
    for relative in ('scripts/train_block.py', 'circuit_transformer/block_training.py'):
        shutil.copy2(root / relative, snapshot / relative)
    hashes = {str(p.relative_to(snapshot)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in snapshot.rglob('*.py')}
    (run / 'source_sha256.json').write_text(json.dumps(hashes, indent=2))
    finished = json.loads((run / 'initial_training/finished.json').read_text())
    elapsed = finished['elapsed_seconds']
    started = datetime.fromisoformat(state['started_utc']).timestamp()
    remaining = started + config['total_hours'] * 3600 - time.time()
    hours = min(config['hours'], (remaining - 300 + elapsed) / 3600)
    if hours <= elapsed / 3600:
        raise RuntimeError('No training time remains')
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
               str(snapshot / 'scripts/train_block.py'), 'train', '--data', str(view),
               '--output', str(run / 'training'), '--hours', str(hours),
               '--resume', str(run / 'initial_training/latest.pt'), '--allow-data-extension',
               '--refresh-data-dir', str(data)]
    for flag, key in (('width', 'width'), ('layers', 'layers'), ('heads', 'heads'),
                      ('micro-batch', 'micro_batch'), ('accumulation', 'accumulation'),
                      ('workers', 'train_workers'), ('lr', 'lr'), ('warmup-steps', 'warmup_steps'),
                      ('validate-every', 'validate_every'), ('validation-batches', 'validation_batches'),
                      ('save-minutes', 'save_minutes'), ('seed', 'seed')):
        command.extend(['--' + flag, str(config[key])])
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               CUDA_VISIBLE_DEVICES=config['gpus'], PYTHONUNBUFFERED='1')
    os.kill(previous, signal.SIGTERM)
    def status(phase, **extra):
        state.update(phase=phase, pid=os.getpid(), updated_utc=datetime.now(timezone.utc).isoformat(), **extra)
        temp = run / 'status.json.tmp'
        temp.write_text(json.dumps(state, indent=2))
        temp.replace(run / 'status.json')
    try:
        with open(run / 'train.log', 'a', buffering=1) as log:
            child = subprocess.Popen(command, env=env, cwd=snapshot, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            status('training', child_pid=child.pid, command=command, data_manifest=manifest,
                   active_examples=sum(s['records'] for s in manifest['train']),
                   data_refresh_enabled=True)
            try:
                code = child.wait(timeout=max(1, hours * 3600 - elapsed + 300))
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                raise RuntimeError('Training exceeded its time budget')
            if code:
                raise RuntimeError(f'Training exited with status {code}; see train.log')
        status('completed', result=json.loads((run / 'training/finished.json').read_text()))
    except BaseException as exc:
        status('failed', error=repr(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    run = Path(args.run).resolve()
    state = json.loads((run / 'status.json').read_text())
    if state['phase'] == 'waiting_for_full_data':
        continue_training(run, state)
        return
    if state['phase'] != 'preparing':
        raise RuntimeError('Only a preparation-stage job may be taken over')
    config = state['config']
    previous, producer = state['pid'], state['child_pid']
    command = (Path('/proc') / str(previous) / 'cmdline').read_bytes()
    if b'run_block_job.py' not in command:
        raise RuntimeError('Original supervisor PID mismatch')
    producer_command = (Path('/proc') / str(producer) / 'cmdline').read_bytes()
    if b'train_block.py' not in producer_command or b'prepare' not in producer_command:
        raise RuntimeError('Encoder PID mismatch')
    data, view = run / 'data', run / 'initial_data'
    view.mkdir(exist_ok=False)
    manifest = dict(format='circuit-block-packed-v1', seed=config['seed'], max_length=config['max_length'],
                    contexts_per_circuit=config['contexts'], selected_circuits=config['max_files'],
                    train=[], validation=[], initial_training_prefix=True)
    for split in ('validation', 'train'):
        for path in sorted(data.glob(split + '-*.npy')):
            # Ignore a shard which is still being written. Only a complete,
            # stable prefix is eligible for the initial corpus.
            if time.time() - path.stat().st_mtime < 10:
                break
            try:
                array = np.load(path, mmap_mode='r', allow_pickle=False)
                count = len(array)
                del array
            except (ValueError, OSError):
                break
            (view / path.name).symlink_to(path)
            manifest[split].append(dict(file=path.name, records=count))
    if sum(s['records'] for s in manifest['train']) < 1024 or not manifest['validation']:
        raise RuntimeError('Insufficient completed shards to start training')
    expected_validation = max(1, int(config['max_files'] * .02)) * config['contexts']
    if sum(s['records'] for s in manifest['validation']) != expected_validation:
        raise RuntimeError('Validation encoding must finish before initial training starts')
    (view / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    # The encoder is in a separate session and remains alive when its original
    # supervisor exits. Stop only the supervisor, never its encoder process.
    os.kill(previous, signal.SIGTERM)
    root = Path(__file__).resolve().parents[1]
    snapshot = run / 'source'
    for relative in ('scripts/train_block.py', 'circuit_transformer/block_training.py'):
        shutil.copy2(root / relative, snapshot / relative)
    hashes = {str(p.relative_to(snapshot)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in snapshot.rglob('*.py')}
    (run / 'source_sha256.json').write_text(json.dumps(hashes, indent=2))
    state.update(pid=os.getpid(), prepare_pid=producer, previous_supervisor_pid=previous,
                 initial_examples=sum(s['records'] for s in manifest['train']),
                 snapshot_updated_before_first_training=True)
    started_wall = datetime.fromisoformat(state['started_utc']).timestamp()
    deadline = started_wall + config['total_hours'] * 3600
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               CUDA_VISIBLE_DEVICES=config['gpus'], PYTHONUNBUFFERED='1')

    def status(phase, **extra):
        state.update(phase=phase, updated_utc=datetime.now(timezone.utc).isoformat(), **extra)
        temporary = run / 'status.json.tmp'
        temporary.write_text(json.dumps(state, indent=2))
        temporary.replace(run / 'status.json')
        print(json.dumps(dict(phase=phase, **extra)), flush=True)

    def train_command(directory, destination, hours):
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
                   str(snapshot / 'scripts/train_block.py'), 'train', '--data', str(directory),
                   '--output', str(destination), '--hours', str(hours)]
        for flag, key in (('width', 'width'), ('layers', 'layers'), ('heads', 'heads'),
                          ('micro-batch', 'micro_batch'), ('accumulation', 'accumulation'),
                          ('workers', 'train_workers'), ('lr', 'lr'), ('warmup-steps', 'warmup_steps'),
                          ('validate-every', 'validate_every'), ('validation-batches', 'validation_batches'),
                          ('save-minutes', 'save_minutes'), ('seed', 'seed')):
            command.extend(['--' + flag, str(config[key])])
        return command

    def launch(command, phase, timeout):
        with open(run / 'train.log', 'a', buffering=1) as log:
            child = subprocess.Popen(command, env=env, cwd=snapshot, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            status(phase, child_pid=child.pid, command=command)
            try:
                result = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                raise RuntimeError(f'{phase} exceeded its wall-time allowance')
            if result:
                raise RuntimeError(f'{phase} failed with exit status {result}; see train.log')

    try:
        initial = train_command(view, run / 'initial_training', config['hours'])
        initial.extend(['--max-steps', '1000', '--validate-every', '250', '--save-minutes', '5'])
        launch(initial, 'training_initial_data', min(7200, deadline - time.time()))
        status('waiting_for_full_data', child_pid=producer)
        preparation_deadline = started_wall + 6 * 3600
        while not (data / 'manifest.json').exists():
            if time.time() > preparation_deadline:
                raise RuntimeError('Encoding exceeded its 6h wall-time allowance')
            try:
                os.kill(producer, 0)
            except ProcessLookupError:
                raise RuntimeError('Encoder exited without a data manifest; see prepare.log')
            time.sleep(10)
        full = json.loads((data / 'manifest.json').read_text())
        from circuit_transformer.block_training import validate_data_extension
        validate_data_extension(manifest, full)
        result = json.loads((run / 'initial_training/finished.json').read_text())
        elapsed_initial = result['elapsed_seconds']
        active_hours = min(config['hours'], (deadline - time.time() - 300 + elapsed_initial) / 3600)
        if active_hours <= elapsed_initial / 3600:
            raise RuntimeError('No training time remains')
        complete = train_command(data, run / 'training', active_hours)
        complete.extend(['--resume', str(run / 'initial_training/latest.pt'), '--allow-data-extension'])
        state['data_manifest'] = full
        launch(complete, 'training', max(1, active_hours * 3600 - elapsed_initial + 300))
        status('completed', result=json.loads((run / 'training/finished.json').read_text()),
               elapsed_seconds=time.time() - started_wall)
    except BaseException as exc:
        status('failed', error=repr(exc))
        raise


if __name__ == '__main__':
    # Allow the script to run directly from the checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
