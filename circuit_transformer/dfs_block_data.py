"""Full DFS circuit pairs, immutable shards and atomic growing manifests."""
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from .block import source_features
from .block_training import PackedBlocks
from .dfs_block import fragment_starts
from .model import encode_aig
from .utils import compute_tts, npn_transform, read_aiger


def dtype(length=200):
    return np.dtype([('source', 'u1', (length,)), ('source_pos', '<u8', (length,)),
                     ('target', 'u1', (length,)), ('target_pos', '<u8', (length,)),
                     ('starts', '?', (length,)), ('source_length', '<u2'), ('target_length', '<u2')])


def encode_pair(task):
    path, length, seed = task
    try:
        raw = json.loads(Path(path).read_text())
        roots, info = read_aiger(aiger_str=raw[0])
        target, target_info = read_aiger(aiger_str=raw[2])
        if info[1] != 8 or info[3] not in (1, 2) or target_info[1:4] != info[1:4]:
            return None, 'shape'
        roots = roots if isinstance(roots, list) else [roots]
        target = target if isinstance(target, list) else [target]
        if compute_tts(roots, 8) != compute_tts(target, 8):
            return None, 'not_equivalent'
        rng = np.random.default_rng(seed)
        phase, perm, inversions = rng.random(8) < .5, rng.permutation(8), rng.random(len(roots)) < .5
        roots = npn_transform(roots, phase, perm, inversions)
        target = npn_transform(target, phase, perm, inversions)
        roots = roots if isinstance(roots, list) else [roots]
        target = target if isinstance(target, list) else [target]
        source_tokens, source_pos = encode_aig(roots, 8)
        target_tokens, target_pos = encode_aig(target, 8)
        if max(len(source_tokens), len(target_tokens)) >= length or min(source_tokens + target_tokens) < 2:
            return None, 'length_or_constant'
        if max(int(p).bit_length() for p in source_pos + target_pos) > 64:
            return None, 'depth'
        starts = fragment_starts(target_tokens)
        # Positions are determined by the prefix, not three fixed sibling slots.
        for index in starts:
            if target_tokens[index] >= 18:
                root = target_pos[index]
                expected = root * 16 + 5 if target_tokens[index + 1] >= 18 else root * 4 + 2
                if target_pos[index + 1] != root * 4 + 1 or target_pos[index + 2] != expected:
                    raise ValueError('Target does not match rooted DFS fragment grammar')
        row = np.zeros(1, dtype=dtype(length))
        for name, tokens, positions in [('source', source_tokens, source_pos), ('target', target_tokens, target_pos)]:
            row[name][0, :len(tokens)] = tokens
            row[name][0, len(tokens)] = 1
            row[name + '_pos'][0, :len(tokens)] = positions
            row[name + '_length'][0] = len(tokens) + 1
        row['starts'][0, starts] = True
        return row, None
    except (ValueError, AssertionError, IndexError) as exc:
        return None, type(exc).__name__ + ':' + str(exc)[:80]


def prepare(selected_files, output, max_train=300000, max_validation=4096, workers=6, seed=20261128):
    """Reuse the old circuit-level split, never its incompatible Block labels."""
    from collections import Counter
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Data preparation requires a fresh directory')
    paths = {'train': [], 'validation': []}
    with open(selected_files) as handle:
        for line in handle:
            item = json.loads(line)
            split = item['split']
            limit = max_train if split == 'train' else max_validation
            if len(paths[split]) < limit:
                paths[split].append(item['path'])
            if len(paths['train']) >= max_train and len(paths['validation']) >= max_validation:
                break
    if min(len(v) for v in paths.values()) == 0:
        raise ValueError('Need both circuit-disjoint splits')
    manifest = dict(format='circuit-dfs-fragment-v1', seed=seed, max_length=200,
                    train=[], validation=[], selected={k: len(v) for k, v in paths.items()}, skipped={}, complete=False)
    def publish():
        temporary = output / 'manifest.json.tmp'
        temporary.write_text(json.dumps(manifest, indent=2))
        temporary.replace(output / 'manifest.json')
    # Validation bootstrap and training bootstrap are available within minutes.
    batches = [('validation', paths['validation'][:512]), ('train', paths['train'][:4096]),
               ('validation', paths['validation'][512:]), ('train', paths['train'][4096:])]
    skipped = Counter()
    with mp.get_context('spawn').Pool(workers) as pool:
        for split, files in batches:
            def tasks():
                for path in files:
                    digest = int.from_bytes(hashlib.blake2b(path.encode(), digest_size=4).digest(), 'little')
                    yield path, 200, seed ^ digest
            buffer = []
            def flush():
                if not buffer:
                    return
                name = f'{split}-{len(manifest[split]):05d}.npy'
                temporary = output / (name + '.tmp')
                with temporary.open('wb') as handle:
                    np.save(handle, np.concatenate(buffer), allow_pickle=False)
                temporary.replace(output / name)
                manifest[split].append(dict(file=name, records=len(buffer)))
                manifest['skipped'] = dict(skipped)
                publish()
                print(json.dumps(dict(event='data_shard', split=split, file=name,
                    train=sum(s['records'] for s in manifest['train']),
                    validation=sum(s['records'] for s in manifest['validation']), skipped=dict(skipped))), flush=True)
                buffer.clear()
            for encoded, error in pool.imap(encode_pair, tasks(), chunksize=16):
                if error:
                    skipped[error] += 1
                    if error == 'not_equivalent':
                        raise ValueError('Non-equivalent training pair')
                else:
                    buffer.append(encoded)
                if len(buffer) >= 1024:
                    flush()
            flush()
    manifest['complete'] = True
    publish()


class DFSData(PackedBlocks):
    def __init__(self, directory, split, manifest=None):
        super().__init__(directory, split)
        if manifest is not None:
            self.manifest = manifest
            self.shards = manifest[split]
            self.offsets = np.cumsum([s['records'] for s in self.shards]).tolist()


def collate(rows):
    array = np.array(rows, dtype=rows[0].dtype)
    source_len, target_len = int(array['source_length'].max()), int(array['target_length'].max())
    batch = {}
    for name in ('source', 'source_pos', 'target', 'target_pos', 'starts'):
        size = source_len if name.startswith('source') else target_len
        value = array[name][:, :size]
        if name == 'starts':
            value = value.astype(bool)
        else:
            value = value.view(np.int64) if value.dtype == np.uint64 else value.astype(np.int64)
        batch[name] = torch.from_numpy(value.copy())
    return batch


def to_device(batch, device):
    batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
    bits = torch.arange(64, device=device)
    for name in ('source_pos', 'target_pos'):
        batch[name] = ((batch[name][..., None] >> bits) & 1).float()
    return batch
