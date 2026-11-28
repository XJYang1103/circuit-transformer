#!/usr/bin/env python3
"""Move the running Block job to one GPU using a recent atomic checkpoint."""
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

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run = Path(args.run).resolve()
    state = json.loads((run / 'status.json').read_text())
    if state['phase'] != 'training' or state.get('world_size') == 1:
        raise RuntimeError('Expected the active two-GPU training job')
    previous, trainer = state['pid'], state['child_pid']
    for pid, needle in ((previous, b'start_block_training_now.py'), (trainer, b'torch.distributed.run')):
        if needle not in (Path('/proc') / str(pid) / 'cmdline').read_bytes():
            raise RuntimeError('Process identity mismatch; refusing to stop another job')
    path = run / 'training/latest.pt'
    timeout = time.monotonic() + 600
    while not path.exists() or time.time() - path.stat().st_mtime > 180:
        if time.monotonic() >= timeout:
            raise RuntimeError('No recent checkpoint arrived; dual-GPU training was left running')
        time.sleep(2)
    staged = run / 'training/single-handoff-source.pt'
    os.link(path, staged)
    checkpoint = torch.load(staged, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != 'circuit-block-training-v1' or checkpoint['effective_batch'] != 512:
        raise RuntimeError('Unexpected checkpoint format or batch')
    data = run / 'data'
    if checkpoint['data_manifest'] != json.loads((data / 'manifest.json').read_text()):
        raise RuntimeError('Checkpoint must use the completed corpus')
    step, elapsed = checkpoint['step'], checkpoint['elapsed_seconds']
    # Preserve the exact source checkpoint even as the new trainer replaces
    # latest.pt. A hard link consumes no additional checkpoint-sized disk space.
    preserved = run / f'training/dual-gpu-step-{step}.pt'
    if preserved.exists():
        raise RuntimeError('Handoff checkpoint already exists')
    staged.rename(preserved)
    del checkpoint
    config = state['config']
    started = datetime.fromisoformat(state['started_utc']).timestamp()
    remaining_wall = started + config['total_hours'] * 3600 - time.time() - 300
    hours = min(config['hours'], (remaining_wall + elapsed) / 3600)
    if hours <= elapsed / 3600:
        raise RuntimeError('No time remains in the original deadline')
    root = Path(__file__).resolve().parents[1]
    snapshot = run / 'source'
    shutil.copy2(run / 'source_sha256.json', run / 'source_sha256_before_single.json')
    for relative in ('scripts/train_block.py', 'circuit_transformer/block_training.py'):
        shutil.copy2(root / relative, snapshot / relative)
    hashes = {str(p.relative_to(snapshot)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in snapshot.rglob('*.py')}
    (run / 'source_sha256.json').write_text(json.dumps(hashes, indent=2))
    shutil.copy2(run / 'training/config.json', run / 'training/config_dual_gpu.json')
    command = [sys.executable, str(snapshot / 'scripts/train_block.py'), 'train',
               '--data', str(data), '--output', str(run / 'training'), '--hours', str(hours),
               '--resume', str(preserved), '--accumulation', '4', '--micro-batch', '128',
               '--validation-batches', str(config['validation_batches'] * 2)]
    for flag, key in (('width', 'width'), ('layers', 'layers'), ('heads', 'heads'),
                      ('workers', 'train_workers'), ('lr', 'lr'), ('warmup-steps', 'warmup_steps'),
                      ('validate-every', 'validate_every'), ('save-minutes', 'save_minutes'), ('seed', 'seed')):
        command.extend(['--' + flag, str(config[key])])
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               CUDA_VISIBLE_DEVICES=str(args.gpu), PYTHONUNBUFFERED='1')
    def status(phase, **extra):
        state.update(phase=phase, pid=os.getpid(), updated_utc=datetime.now(timezone.utc).isoformat(), **extra)
        temp = run / 'status.json.tmp'
        temp.write_text(json.dumps(state, indent=2))
        temp.replace(run / 'status.json')
        print(json.dumps(dict(phase=phase, **extra)), flush=True)
    # Retire the old monitor before stopping torchrun so it cannot report an
    # intentional handoff as a failed training job.
    os.kill(previous, signal.SIGTERM)
    status('switching_to_single_gpu', checkpoint_step=step, checkpoint=str(preserved),
           deadline_policy='original_deadline', active_gpus=[args.gpu])
    try:
        os.killpg(trainer, signal.SIGTERM)
        for _ in range(60):
            if not (Path('/proc') / str(trainer)).exists():
                break
            time.sleep(.5)
        else:
            raise RuntimeError('Previous torchrun did not terminate cleanly')
        with open(run / 'train.log', 'a', buffering=1) as log:
            child = subprocess.Popen(command, cwd=snapshot, env=env, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            status('training', child_pid=child.pid, command=command, world_size=1,
                   effective_batch=512, micro_batch=128, accumulation=4,
                   data_refresh_enabled=False)
            try:
                result = child.wait(timeout=max(1, hours * 3600 - elapsed + 300))
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                raise RuntimeError('Single-GPU training exceeded the original deadline')
            if result:
                raise RuntimeError(f'Single-GPU training exited with status {result}')
        status('completed', result=json.loads((run / 'training/finished.json').read_text()))
    except BaseException as exc:
        status('failed', error=repr(exc))
        raise


if __name__ == '__main__':
    main()
