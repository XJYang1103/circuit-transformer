"""Packed Block examples and reproducible, resumable two-GPU training.

No action-mask generation from future teacher labels: the context is exactly
the partial tree visible to inference. Train/validation are split by circuit.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .block import PartialTree, target_nodes
from .model import encode_aig
from .utils import compute_tts, npn_transform, read_aiger


def validate_data_extension(previous, current):
    """Allow only additional training shards with an identical validation set."""
    for key in ('format', 'seed', 'max_length', 'contexts_per_circuit', 'selected_circuits', 'validation'):
        if previous.get(key) != current.get(key):
            raise ValueError(f'Dataset extension changed {key}')
    old, new = previous['train'], current['train']
    if not old or len(new) < len(old) or new[:len(old)] != old:
        raise ValueError('Dataset extension must preserve the original training shard prefix')


def resume_batch_offset(checkpoint, micro_batch, world):
    """Preserve the consumed global sampler prefix when replica count changes.

    DistributedSampler interleaves one shared permutation across replicas. A
    saved offset is a PER-REPLICA microbatch count, not an optimizer step count.
    """
    previous_micro = checkpoint['args']['micro_batch']
    previous_accumulation = checkpoint['args']['accumulation']
    replicas, remainder = divmod(checkpoint['effective_batch'], previous_micro * previous_accumulation)
    if remainder or replicas < 1:
        raise ValueError('Checkpoint has an inconsistent effective batch')
    consumed = checkpoint['offset'] * previous_micro * replicas
    offset, remainder = divmod(consumed, micro_batch * world)
    if remainder:
        raise ValueError('Consumed data prefix does not align with the new microbatch layout')
    return offset


def record_dtype(max_length=200):
    return np.dtype([
        ('source', 'u1', (max_length,)), ('source_pos', '<u8', (max_length,)),
        ('context', 'u1', (max_length + 1,)), ('context_pos', '<u8', (max_length + 1,)),
        ('query_pos', '<u8', (3,)), ('kind', 'u1'), ('label', '<u2'),
        ('source_length', '<u2'), ('lengths', '<u2')])


def address_code(addr):
    value = addr[0] + 1
    for side in addr[1:]:
        value = value * 4 + side + 1
    return value


def encode_file(task):
    path, max_length, contexts, seed = task
    try:
        with open(path) as handle:
            original, _, optimized, _ = json.load(handle)
        roots, info = read_aiger(aiger_str=original)
        target, target_info = read_aiger(aiger_str=optimized)
        n, outputs = info[1], info[3]
        if n != 8 or outputs not in (1, 2) or target_info[1] != n or target_info[3] != outputs:
            return None, 'shape'
        roots = roots if isinstance(roots, list) else [roots]
        target = target if isinstance(target, list) else [target]
        if compute_tts(roots, n) != compute_tts(target, n):
            return None, 'not_equivalent'
        rng = np.random.default_rng(seed)
        phase, permutation, inversions = rng.random(n) < .5, rng.permutation(n), rng.random(outputs) < .5
        roots = npn_transform(roots, phase, permutation, inversions)
        target = npn_transform(target, phase, permutation, inversions)
        roots = roots if isinstance(roots, list) else [roots]
        target = target if isinstance(target, list) else [target]
        source, source_pos = encode_aig(roots, n)
        labels = target_nodes(target, n)
        if len(source) > max_length or len(labels) > max_length or any(t < 2 for t in source):
            return None, 'length_or_constant'
        if any(len(addr) > 32 for addr in labels) or any(int(p).bit_length() > 64 for p in source_pos):
            return None, 'depth'
        state, trajectory = PartialTree(n, outputs, max_nodes=max_length), []
        while slots := state.slots():
            tokens = tuple(labels[a] for a in slots)
            trajectory.append((state, slots, tokens))
            state = state.assign(slots, tokens)
        blocks = [i for i, (_, slots, _) in enumerate(trajectory) if len(slots) == 3]
        singles = [i for i, (_, slots, _) in enumerate(trajectory) if len(slots) == 1]
        # Sample 3 Block contexts + 1 single context per eligible circuit.
        # Singleton-only trees remain represented and usable at inference.
        selected = []
        for i in range(contexts):
            pool = blocks if i % 4 != 3 and blocks else singles
            selected.append(int(rng.choice(pool)))
        records = np.zeros(contexts, dtype=record_dtype(max_length))
        for row, index in zip(records, selected):
            partial, slots, tokens = trajectory[index]
            row['source'][:len(source)] = source
            row['source_pos'][:len(source)] = source_pos
            row['source_length'] = len(source)
            addresses = list(partial.walk())
            for j, address in enumerate(addresses):
                row['context'][j] = partial.nodes.get(address, 20)
                row['context_pos'][j] = address_code(address)
            row['context'][len(addresses)] = 20
            row['lengths'] = len(addresses) + 1
            row['query_pos'][:len(slots)] = [address_code(a) for a in slots]
            row['kind'] = len(slots) == 3
            ids = [t - 2 for t in tokens]
            row['label'] = ids[0] if len(slots) == 1 else ids[0] * 324 + ids[1] * 18 + ids[2]
        return records, None
    except (ValueError, AssertionError, IndexError) as exc:
        return None, type(exc).__name__ + ': ' + str(exc)[:120]


def prepare_data(data_dir, output, max_files=300000, contexts=4, workers=8,
                 max_length=200, validation_fraction=.02, seed=20261127,
                 max_seconds=None):
    import multiprocessing as mp
    from collections import Counter
    output = Path(output)
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'manifest.json').exists() or any(output.glob('*.npy')):
        raise ValueError('Use a fresh data output directory; existing shards are never overwritten')
    rng = random.Random(seed)
    paths = []
    # Shuffle each shard and the traversal order, avoiding a many-million-entry
    # list for the full dataset. The exact selected paths are persisted.
    for root, dirs, names in os.walk(data_dir):
        dirs[:] = sorted(d for d in dirs if not d.startswith('.') and not os.path.islink(os.path.join(root, d)))
        rng.shuffle(dirs)
        names = sorted(n for n in names if n.endswith('.json'))
        rng.shuffle(names)
        for name in names:
            paths.append(os.path.join(root, name))
            if len(paths) == max_files:
                break
        if len(paths) == max_files:
            break
    if not paths:
        raise ValueError('No JSON training files')
    # Split before any contexts are extracted; validation never shares a source
    # circuit or an augmented copy of a circuit with the training split.
    rng.shuffle(paths)
    valid_count = max(1, int(len(paths) * validation_fraction))
    if len(paths) <= valid_count:
        raise ValueError('Not enough circuits for a disjoint validation split')
    manifest = dict(format='circuit-block-packed-v1', seed=seed, max_length=max_length,
                    contexts_per_circuit=contexts, selected_circuits=len(paths),
                    train=[], validation=[], skipped={}, processed={}, truncated_by_time=False)
    with open(output / 'selected_files.jsonl', 'w') as handle:
        for i, path in enumerate(paths):
            handle.write(json.dumps(dict(path=path, split='validation' if i < valid_count else 'train')) + '\n')
    for split, files in (('validation', paths[:valid_count]), ('train', paths[valid_count:])):
        skipped, buffer, records, shard, accepted = Counter(), [], 0, 0, 0
        tasks = ((p, max_length, contexts, seed ^ int.from_bytes(hashlib.blake2b(p.encode(), digest_size=4).digest(), 'little')) for p in files)
        def flush():
            nonlocal buffer, records, shard
            if not buffer:
                return
            name = f'{split}-{shard:05d}.npy'
            np.save(output / name, np.concatenate(buffer), allow_pickle=False)
            manifest[split].append(dict(file=name, records=records))
            buffer, records, shard = [], 0, shard + 1
        # Spawn avoids inheriting any initialized CUDA state.
        with mp.get_context('spawn').Pool(workers) as pool:
            for i, (encoded, error) in enumerate(pool.imap(encode_file, tasks, chunksize=32), 1):
                if error:
                    skipped[error] += 1
                    if error == 'not_equivalent':
                        raise ValueError('Source and optimized circuit are not equivalent')
                else:
                    buffer.append(encoded)
                    records += len(encoded)
                    accepted += 1
                if records >= 20000:
                    flush()
                if i % 2000 == 0:
                    print(json.dumps(dict(phase='prepare', split=split, scanned=i,
                                          accepted=accepted, skipped=dict(skipped))), flush=True)
                if max_seconds is not None and time.monotonic() - started >= max_seconds and accepted >= 256:
                    manifest['truncated_by_time'] = True
                    break
        flush()
        if not manifest[split]:
            raise ValueError(f'No usable examples in {split}')
        manifest['skipped'][split] = dict(skipped)
        manifest['processed'][split] = dict(scanned=i, accepted_circuits=accepted)
    manifest['preparation_seconds'] = time.monotonic() - started
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest


class PackedBlocks(Dataset):
    def __init__(self, directory, split):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / 'manifest.json').read_text())
        self.shards = self.manifest[split]
        self.offsets = np.cumsum([s['records'] for s in self.shards]).tolist()
        self.maps = {}

    def __len__(self):
        return self.offsets[-1]

    def __getitem__(self, index):
        shard = bisect.bisect_right(self.offsets, index)
        if shard not in self.maps:
            self.maps[shard] = np.load(self.directory / self.shards[shard]['file'], mmap_mode='r', allow_pickle=False)
        local = index - (self.offsets[shard - 1] if shard else 0)
        return self.maps[shard][local].copy()


def collate_packed(rows):
    batch = np.array(rows, dtype=rows[0].dtype)
    sl, cl = int(batch['source_length'].max()), int(batch['lengths'].max())
    result = {}
    for name in ('source', 'source_pos', 'context', 'context_pos', 'query_pos', 'kind', 'label', 'lengths'):
        value = batch[name]
        if name.startswith('source'):
            value = value[:, :sl]
        if name.startswith('context'):
            value = value[:, :cl]
        # Unsigned code bits are preserved when bit 63 is set.
        value = value.view(np.int64) if value.dtype == np.uint64 else value.astype(np.int64)
        result[name] = torch.from_numpy(value.copy())
    return result


def unpack_positions(batch, device, depth=32):
    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    bits = torch.arange(2 * depth, device=device)
    for key in ('source_pos', 'context_pos', 'query_pos'):
        batch[key] = ((batch[key][..., None] >> bits) & 1).float()
    return batch
