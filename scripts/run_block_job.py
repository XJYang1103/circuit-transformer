#!/usr/bin/env python3
"""Durable preparation -> dual-V100 training job with a frozen code snapshot.

Launch this script detached; status.json and job.log provide the handoff. All
outputs are inside one directory, and existing runs are never overwritten.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    origin = Path(__file__).resolve().parents[1]
    config = json.loads(Path(args.config).read_text())
    output = Path(config['output']).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'status.json').exists():
        raise ValueError('Use a fresh run directory; existing jobs are never overwritten')
    start = time.monotonic()
    state = dict(pid=os.getpid(), started_utc=datetime.now(timezone.utc).isoformat(),
                 output=str(output), config=config)
    def status(phase, **extra):
        state.update(phase=phase, updated_utc=datetime.now(timezone.utc).isoformat(), **extra)
        temporary = output / 'status.json.tmp'
        temporary.write_text(json.dumps(state, indent=2))
        temporary.replace(output / 'status.json')
        print(json.dumps(state), flush=True)
    status('snapshot')
    snapshot = output / 'source'
    snapshot.mkdir()
    shutil.copytree(origin / 'circuit_transformer', snapshot / 'circuit_transformer',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (snapshot / 'scripts').mkdir()
    for name in ('train_block.py', 'optimize_block.py'):
        shutil.copy2(origin / 'scripts' / name, snapshot / 'scripts' / name)
    hashes = {str(p.relative_to(snapshot)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in snapshot.rglob('*.py')}
    (output / 'source_sha256.json').write_text(json.dumps(hashes, indent=2))
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    data = output / 'data'
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               CUDA_VISIBLE_DEVICES=config['gpus'], PYTHONUNBUFFERED='1')
    prepare = [sys.executable, str(snapshot / 'scripts/train_block.py'), 'prepare',
               '--data-dir', config['data_dir'], '--output', str(data),
               '--max-files', str(config['max_files']), '--contexts', str(config['contexts']),
               '--workers', str(config['prepare_workers']), '--max-length', str(config['max_length']),
               '--seed', str(config['seed']), '--prepare-hours', str(config.get('prepare_hours', 5.5))]
    def stage(command, logfile, timeout):
        with open(output / logfile, 'a', buffering=1) as handle:
            child = subprocess.Popen(command, cwd=snapshot, env=env,
                                     stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            status(state['phase'], child_pid=child.pid, command=command)
            try:
                code = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                # torchrun forwards SIGTERM to its worker process group.
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                raise RuntimeError(f'{logfile} exceeded its wall-time allowance')
            if code:
                raise RuntimeError(f'{logfile} exited with status {code}')
    try:
        status('preparing')
        # Reserve 60h training plus up to 6h for indexing/encoding on the HDD.
        stage(prepare, 'prepare.log', max(3600., (config['total_hours'] - config['hours']) * 3600))
        elapsed = time.monotonic() - start
        hours = min(config['hours'], (config['total_hours'] * 3600 - elapsed - 300) / 3600)
        if hours <= 0:
            raise RuntimeError('No training time remains in the total job budget')
        train = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
                 str(snapshot / 'scripts/train_block.py'), 'train', '--data', str(data),
                 '--output', str(output / 'training'), '--hours', str(hours)]
        for flag, key in (('width', 'width'), ('layers', 'layers'), ('heads', 'heads'),
                          ('micro-batch', 'micro_batch'), ('accumulation', 'accumulation'),
                          ('workers', 'train_workers'), ('lr', 'lr'), ('warmup-steps', 'warmup_steps'),
                          ('validate-every', 'validate_every'), ('validation-batches', 'validation_batches'),
                          ('save-minutes', 'save_minutes'), ('seed', 'seed')):
            train.extend(['--' + flag, str(config[key])])
        status('training', planned_training_hours=hours,
               data_manifest=json.loads((data / 'manifest.json').read_text()))
        stage(train, 'train.log', hours * 3600 + 300)
        status('completed', elapsed_seconds=time.monotonic() - start,
               result=json.loads((output / 'training/finished.json').read_text()))
    except BaseException as exc:
        status('failed', error=repr(exc), elapsed_seconds=time.monotonic() - start)
        raise


if __name__ == '__main__':
    main()
