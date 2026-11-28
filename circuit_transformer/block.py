"""Joint (b,e,f) policies on explicitly addressed partial circuit trees.

This is a separate decoding environment: the legacy DFS state machine is never
used to pretend that three nonconsecutive tree positions are consecutive tokens.
Token IDs 2..2+2*n+1 are unchanged; 0/1 are PAD/EOS, not Block labels.
"""
from __future__ import annotations

import copy
import math
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import encode_aig, node_to_int
from .pytorch_transformer import Seq2SeqTransformer
from .utils import Node, NodeWithInv, compute_input_tt, compute_tts

Address = tuple[int, ...]  # output index, then left=0 / right=1


@lru_cache(maxsize=16)
def input_integers(num_inputs):
    return tuple(int(t.to01()[::-1], 2) for t in compute_input_tt(num_inputs))


def position(address, depth=32):
    if len(address) > depth:
        raise ValueError('Tree exceeds the configured positional depth')
    value = address[0] + 1
    for side in address[1:]:
        value = value * 4 + side + 1
    return np.array([(value >> i) & 1 for i in range(2 * depth)], dtype=np.float32)


def block_class(tokens, num_inputs=8):
    """C1..C6 as zero-based IDs; sibling order remains explicit."""
    gate = [int(t >= 2 + 2 * num_inputs) for t in tokens]
    return 3 * gate[0] + gate[1] + gate[2]


def variable_relation(tokens, num_inputs=8):
    """Variable identity and polarity remain available at every input slot."""
    return tuple(((int(t) - 2) // 2, (int(t) - 2) % 2)
                 if t < 2 + 2 * num_inputs else None for t in tokens)


@dataclass
class PartialTree:
    num_inputs: int = 8
    num_outputs: int = 2
    max_depth: int = 32
    max_nodes: int = 199
    nodes: dict[Address, int] = field(default_factory=dict)

    @property
    def gate_start(self):
        return 2 + 2 * self.num_inputs

    def walk(self):
        def visit(addr):
            yield addr
            if self.nodes.get(addr, 0) >= self.gate_start:
                yield from visit(addr + (0,))
                yield from visit(addr + (1,))
        for out in range(self.num_outputs):
            yield from visit((out,))

    def slots(self):
        """Prefer the specified motif. Establish c with a separate single action.

        When both children of a gate are holes, its right child is selected
        first. If it becomes a gate, (left, right.left, right.right) is ready.
        No future label is consulted by this scheduler.
        """
        addresses = list(self.walk())
        for a in addresses:
            if (self.nodes.get(a, 0) >= self.gate_start
                    and a + (0,) not in self.nodes
                    and self.nodes.get(a + (1,), 0) >= self.gate_start
                    and a + (1, 0) not in self.nodes
                    and a + (1, 1) not in self.nodes):
                return (a + (0,), a + (1, 0), a + (1, 1))
        for a in addresses:
            if a not in self.nodes:
                if len(a) > 1 and a[-1] == 0 and a[:-1] + (1,) not in self.nodes:
                    return (a[:-1] + (1,),)
                return (a,)
        return ()

    def assign(self, slots, tokens):
        if len(slots) != len(tokens) or len(set(slots)) != len(slots):
            raise ValueError('Invalid slot assignment')
        holes = set(self.walk()) - self.nodes.keys()
        for addr, token in zip(slots, tokens):
            if addr not in holes or not 2 <= int(token) < self.gate_start + 2:
                raise ValueError('Assignments must fill existing holes with X/G tokens')
            if len(addr) > self.max_depth or (token >= self.gate_start and len(addr) >= self.max_depth):
                raise ValueError('Tree depth exceeded')
        new = copy.copy(self)
        new.nodes = dict(self.nodes)
        new.nodes.update(zip(slots, map(int, tokens)))
        # Count holes too: these are the minimum number of nodes at completion.
        if len(list(new.walk())) > self.max_nodes:
            raise ValueError('Completion cannot fit within the node budget')
        return new

    def possible(self, target_tts):
        """Exact per-row feasibility with independent, unrestricted hole functions.

        lo/hi are the minimum/maximum possible output bit at each truth-table
        row. AND is monotone and NAND reverses the bounds. This certifies a
        possible Boolean completion, not a completion within the size budget.
        """
        full = (1 << (1 << self.num_inputs)) - 1
        inputs = input_integers(self.num_inputs)
        def bounds(addr):
            token = self.nodes.get(addr)
            if token is None:
                return 0, full
            if token < self.gate_start:
                value = inputs[token - 2]
                return value, value
            l0, l1 = bounds(addr + (0,))
            r0, r1 = bounds(addr + (1,))
            lo, hi = l0 & r0, l1 & r1
            return (lo, hi) if token == self.gate_start else (full ^ hi, full ^ lo)
        for out, target in enumerate(target_tts):
            value = int(target.to01()[::-1], 2)
            lo, hi = bounds((out,))
            if (lo & (full ^ value)) or (value & (full ^ hi)):
                return False
        return True

    def transition(self, slots, tokens, target_tts):
        """Transactional update; every intermediate partial state is checked."""
        if len(slots) != len(tokens) or len(set(slots)) != len(slots):
            raise ValueError('Invalid Block assignment')
        if len(target_tts) != self.num_outputs:
            raise ValueError('Target output count mismatch')
        state = self
        for addr, token in zip(slots, tokens):
            state = state.assign((addr,), (token,))
            if not state.possible(target_tts):
                raise ValueError('Block has no logically equivalent completion')
        return state

    def to_aig(self):
        if self.slots():
            raise ValueError('Cannot export an incomplete tree')
        def visit(addr):
            token = self.nodes[addr]
            if token < self.gate_start:
                return NodeWithInv(Node((token - 2) // 2, None, None), bool(token % 2))
            return NodeWithInv(Node(None, visit(addr + (0,)), visit(addr + (1,))), bool(token % 2))
        return [visit((i,)) for i in range(self.num_outputs)]


def target_nodes(roots, num_inputs):
    result = {}
    def visit(root, address):
        if root.var == -1:
            raise ValueError('Explicit constants are outside the 18-token vocabulary')
        result[address] = node_to_int(root, num_inputs)
        if not root.is_leaf():
            visit(root.left, address + (0,))
            visit(root.right, address + (1,))
    for i, root in enumerate(roots):
        visit(root, (i,))
    return result


def merge_equivalent_subtrees(roots, num_inputs):
    """Canonicalize COMPLETE subtrees by full truth table, including inverses.

    Only inputs seed this table; the source circuit is never seeded as a free
    target-function lookup. Postorder construction prevents cycles. Partial
    states are not merged, since their future completions can differ.
    """
    full = (1 << (1 << num_inputs)) - 1
    inputs = input_integers(num_inputs)
    table, memo = {}, {}
    for variable in range(num_inputs):
        node = Node(variable, None, None)
        table[inputs[2 * variable]] = NodeWithInv(node, False)
        table[inputs[2 * variable + 1]] = NodeWithInv(node, True)
    def visit(root):
        key = (id(root.parent), bool(root.inverted))
        if key in memo:
            return memo[key]
        if root.var is not None:
            if not -1 <= root.var < num_inputs:
                raise ValueError('Only complete subtrees with valid inputs may be merged')
            value = (full if root.inverted else 0) if root.var == -1 else inputs[2 * root.var + int(root.inverted)]
            result = table.get(value, root)
        else:
            if root.left is None or root.right is None:
                raise ValueError('Only complete subtrees may be functionally merged')
            left, left_value = visit(root.left)
            right, right_value = visit(root.right)
            value = left_value & right_value
            if root.inverted:
                value ^= full
            result = table.get(value)
            if result is None:
                result = NodeWithInv(Node(None, left, right), root.inverted)
        table[value] = result
        table[value ^ full] = NodeWithInv(result.parent, not result.inverted)
        memo[key] = (result, value)
        return result, value
    return [visit(root)[0] for root in roots]


def features(source, state, slots):
    tokens, addresses = [], []
    hole = state.gate_start + 2
    for addr in state.walk():
        tokens.append(state.nodes.get(addr, hole))
        addresses.append(position(addr, state.max_depth))
    # A final query placeholder: after the backbone's right shift the query
    # output sees ALL partial-tree tokens, and none of the labels being filled.
    tokens.append(hole)
    addresses.append(np.zeros(2 * state.max_depth, np.float32))
    queries = np.zeros((3, 2 * state.max_depth), np.float32)
    for i, addr in enumerate(slots):
        queries[i] = position(addr, state.max_depth)
    return dict(source=np.array(source[0], np.int64), source_pos=np.array(source[1], np.float32),
                context=np.array(tokens, np.int64), context_pos=np.array(addresses),
                query_pos=queries, kind=np.int64(len(slots) == 3))


def source_features(roots, num_inputs=8, max_depth=32):
    tokens, positions = encode_aig(roots, num_inputs)
    # encode_aig's integer encoding is least-significant-bit first, as above.
    return tokens, [[(p >> i) & 1 for i in range(2 * max_depth)] for p in positions]


def collate_blocks(samples):
    result = {}
    for key in ('source', 'source_pos', 'context', 'context_pos'):
        result[key] = nn.utils.rnn.pad_sequence(
            [torch.as_tensor(s[key]) for s in samples], batch_first=True)
    for key in ('query_pos', 'kind', 'label'):
        if key in samples[0]:
            result[key] = torch.as_tensor(np.stack([s[key] for s in samples]))
    result['lengths'] = torch.tensor([len(s['context']) for s in samples])
    return result


class BlockTransformer(nn.Module):
    """One encoder/decoder call, followed by a fully joint 18^3 softmax.

    Six class masses are exact marginals of this joint distribution. Their
    auxiliary loss helps classification without independent token heads.
    """
    def __init__(self, num_inputs=8, embedding_width=512, num_layers=12,
                 num_attention_heads=8, intermediate_size=2048, max_tree_depth=32,
                 mixed_precision=False):
        super().__init__()
        self.config = dict(num_inputs=num_inputs, embedding_width=embedding_width,
                           num_layers=num_layers, num_attention_heads=num_attention_heads,
                           intermediate_size=intermediate_size, max_tree_depth=max_tree_depth,
                           mixed_precision=mixed_precision)
        self.n = 2 * num_inputs + 2
        self.backbone = Seq2SeqTransformer(
            enc_vocab_size=self.n + 3, dec_vocab_size=self.n + 3,
            embedding_width=embedding_width, num_layers=num_layers,
            num_attention_heads=num_attention_heads, intermediate_size=intermediate_size,
            max_tree_depth=max_tree_depth, mixed_precision=mixed_precision)
        self.backbone.return_cache = True
        self.query_projection = nn.Linear(3 * 2 * max_tree_depth, embedding_width)
        self.kind_embedding = nn.Embedding(2, embedding_width)
        self.fusion = nn.Sequential(nn.Linear(embedding_width, embedding_width), nn.GELU(), nn.LayerNorm(embedding_width))
        self.joint_head = nn.Linear(embedding_width, self.n ** 3)
        self.single_head = nn.Linear(embedding_width, self.n)
        ids = torch.arange(self.n ** 3)
        b, e, f = ids // self.n ** 2, ids // self.n % self.n, ids % self.n
        self.register_buffer('classes', 3 * (b >= self.n - 2).long()
                             + (e >= self.n - 2).long() + (f >= self.n - 2).long())
        # Plain transient state: never serialized with model parameters. One
        # source and one most-recent prefix keep memory bounded during MCTS.
        self._policy_session = None
        self._legacy_policy = False

    def forward(self, batch, class_weight=0.1):
        b, length = batch['context'].shape
        _, cache = self.backbone(dict(
            inputs=batch['source'], enc_pos_encoding=batch['source_pos'],
            targets=batch['context'], dec_pos_encoding=batch['context_pos'],
            dec_action_mask=torch.ones(b, length, self.n + 3, dtype=torch.bool, device=batch['context'].device)))
        hidden = cache['outputs'][torch.arange(b, device=batch['lengths'].device), batch['lengths'] - 1].float()
        hidden = self.fusion(hidden + self.query_projection(batch['query_pos'].flatten(1).float())
                             + self.kind_embedding(batch['kind']))
        joint, single = self.joint_head(hidden).float(), self.single_head(hidden).float()
        class_logits = torch.stack([joint[:, self.classes == i].logsumexp(-1) for i in range(6)], -1)
        if 'label' not in batch:
            return joint, single, class_logits
        labels, kind = batch['label'], batch['kind'].float()
        block_labels = labels.clamp_max(self.n ** 3 - 1)
        single_labels = labels.clamp_max(self.n - 1)
        joint_loss = F.cross_entropy(joint, block_labels, reduction='none')
        single_loss = F.cross_entropy(single, single_labels, reduction='none')
        class_loss = F.cross_entropy(class_logits, self.classes[block_labels], reduction='none')
        loss = (kind * (joint_loss + class_weight * class_loss) + (1 - kind) * single_loss).mean()
        correct = kind * (joint.argmax(-1) == labels) + (1 - kind) * (single.argmax(-1) == labels)
        return loss, torch.stack((correct.sum(), kind.sum(),
                                 ((joint.argmax(-1) == labels) * kind).sum(),
                                 ((class_logits.argmax(-1) == self.classes[block_labels]) * kind).sum())).detach()

    @contextmanager
    def inference_session(self, source, enabled=True):
        """Share immutable source memory and safely reuse matching prefixes.

        Partial-tree edits and MCTS backtracking invalidate every decoder K/V
        at and after the first changed input token OR tree position. Only the
        unchanged causal prefix may be retained. No cache is shared across
        source circuits or across sessions, and only one prefix is retained.
        """
        if self.training:
            raise RuntimeError('Inference caching requires model.eval()')
        old_session, old_legacy = self._policy_session, self._legacy_policy
        session = dict(source=source, encoder_calls=0, decoder_tokens=0,
                       full_decoder_tokens=0, reused_prefix_tokens=0)
        self._policy_session = session if enabled else None
        self._legacy_policy = not enabled
        try:
            yield session
        finally:
            self._policy_session, self._legacy_policy = old_session, old_legacy

    def _cached_hidden(self, sample, source, session):
        device = next(self.parameters()).device
        trunk, dtype = self.backbone, self.backbone.compute_dtype
        if session['source'] is not source:
            if not all(np.array_equal(a, b) for a, b in zip(session['source'], source)):
                raise ValueError('An inference session cannot be reused for another source')
        if 'memory' not in session:
            sources = torch.as_tensor(sample['source'][None], device=device)
            source_positions = torch.as_tensor(sample['source_pos'][None], device=device)
            boolean_mask = sources != 0
            embedded = trunk._embed(sources, trunk.enc_embedding_lookup)
            embedded = embedded * boolean_mask[..., None] + trunk._position(source_positions, sources.shape[1])
            memory = trunk.encoder_layer(embedded, boolean_mask[:, None, :], dtype=dtype)
            session.update(memory=memory, mask=boolean_mask[:, None, :],
                           cross_cache={str(i): layer.cross_attention.project_memory(memory, dtype)
                                        for i, layer in enumerate(trunk.decoder_layer.layers)})
            session['encoder_calls'] += 1
        # Match the original training/inference right shift exactly. The final
        # placeholder is not an accepted event and must not enter the cache.
        tokens = np.concatenate((np.zeros(1, np.int64), sample['context'][:-1]))
        positions = np.concatenate((np.zeros_like(sample['context_pos'][:1]), sample['context_pos'][:-1]))
        prefix = 0
        if 'tokens' in session:
            common = min(len(tokens), len(session['tokens']))
            matches = ((tokens[:common] == session['tokens'][:common])
                       & np.all(positions[:common] == session['positions'][:common], axis=-1))
            changes = np.flatnonzero(~matches)
            prefix = int(changes[0]) if len(changes) else common
        session['full_decoder_tokens'] += len(tokens)
        session['reused_prefix_tokens'] += prefix
        if prefix < len(tokens):
            if prefix:
                kv = {i: {name: value[:, :prefix] for name, value in layer.items()}
                      for i, layer in session['kv'].items()}
            else:
                shape = (1, 0, trunk.heads, trunk.width // trunk.heads)
                kv = {str(i): {name: torch.empty(shape, device=device, dtype=dtype)
                               for name in ('key', 'value')}
                      for i in range(len(trunk.decoder_layer.layers))}
            suffix = torch.as_tensor(tokens[None, prefix:], device=device)
            suffix_positions = torch.as_tensor(positions[None, prefix:], device=device)
            inputs = trunk._embed(suffix, trunk.dec_embedding_lookup) + trunk._position(suffix_positions, suffix.shape[1])
            query_indices = torch.arange(prefix, len(tokens), device=device)
            causal = torch.arange(len(tokens), device=device)[None, :] <= query_indices[:, None]
            outputs = trunk.decoder_layer(inputs, causal[None], session['memory'], session['mask'],
                                           kv, dtype, cross_cache=session['cross_cache'])
            previous_outputs = session['outputs'][:, :prefix] if prefix else outputs[:, :0]
            session.update(kv=kv, outputs=torch.cat((previous_outputs, outputs), dim=1))
            session['decoder_tokens'] += len(tokens) - prefix
        else:
            # Repeated states / a shorter prefix after backtracking require no
            # decoder call. Truncate all future entries before the next edit.
            session['kv'] = {i: {name: value[:, :prefix] for name, value in layer.items()}
                             for i, layer in session['kv'].items()}
            session['outputs'] = session['outputs'][:, :prefix]
        session['tokens'], session['positions'] = tokens.copy(), positions.copy()
        return session['outputs'][:, -1].float()

    @torch.no_grad()
    def policy(self, source, state, slots=None):
        slots = state.slots() if slots is None else slots
        sample = features(source, state, slots)
        device = next(self.parameters()).device
        if self._legacy_policy or self.training:
            batch = {k: v.to(device) for k, v in collate_blocks([sample]).items()}
            joint, single, _ = self(batch)
            return (joint if len(slots) == 3 else single)[0].softmax(-1).cpu().numpy()
        session = self._policy_session
        if session is None:
            session = dict(source=source, encoder_calls=0, decoder_tokens=0,
                           full_decoder_tokens=0, reused_prefix_tokens=0)
        hidden = self._cached_hidden(sample, source, session)
        query = torch.as_tensor(sample['query_pos'][None], device=device).flatten(1).float()
        kind = torch.tensor([sample['kind']], device=device, dtype=torch.long)
        hidden = self.fusion(hidden + self.query_projection(query) + self.kind_embedding(kind))
        # Inference needs one head, no class auxiliary loss and no unused
        # vocabulary projections over the whole partial-tree sequence.
        logits = (self.joint_head if len(slots) == 3 else self.single_head)(hidden).float()
        return logits[0].softmax(-1).cpu().numpy()


def unpack_action(index, count, n=18):
    return (index + 2,) if count == 1 else (index // (n * n) + 2, index // n % n + 2, index % n + 2)


@dataclass
class SearchNode:
    state: PartialTree
    prior: float = 1.0
    visits: int = 0
    value_sum: float = 0.0
    children: dict = field(default_factory=dict)
    candidates: list | None = None
    cursor: int = 0
    slots: tuple = ()


def block_search(model, roots, num_inputs=8, playouts=128, cpuct=1.5,
                 widening_k=2.0, widening_alpha=0.5, max_nodes=199, max_depth=32,
                 optimized_inference=True, candidate_order='stratified', merge_completed=True):
    """PUCT over Block/single actions with visit-driven progressive widening.

    Candidate ordering may use the joint probabilities directly, or the legacy
    class-round-robin proposal order. Edge priors are the original joint
    probabilities, never renormalized over only the exposed candidates.
    Failed/budget-limited completions receive -1. Only truth-table-verified
    complete circuits can be returned. The input circuit is the safe incumbent.
    """
    if not playouts > 0 or not 0 < widening_alpha < 1 or widening_k <= 0:
        raise ValueError('Invalid search budget or widening parameters')
    if candidate_order not in ('joint', 'stratified'):
        raise ValueError('candidate_order must be joint or stratified')
    roots = roots if isinstance(roots, list) else [roots]
    target = compute_tts(roots, num_inputs)
    source = source_features(roots, num_inputs, max_depth)
    root = SearchNode(PartialTree(num_inputs, len(roots), max_depth, max_nodes))
    from .utils import count_num_ands
    incumbent, best = roots, count_num_ands(roots)
    was_training = model.training
    model.eval()
    stats = dict(model_calls=0, block_edges=0, single_edges=0, rejected=0,
                 completed=0, fallback_states=0, playouts=playouts)

    def prepare(node, slots):
        probs = model.policy(source, node.state, slots)
        stats['model_calls'] += 1
        ordering = np.argsort(-probs, kind='stable')
        if len(slots) == 3 and candidate_order == 'stratified':
            queues = [[] for _ in range(6)]
            for i in ordering:
                queues[block_class(unpack_action(int(i), 3, model.n), num_inputs)].append(int(i))
            ordering = [i for row in __import__('itertools').zip_longest(*queues) for i in row if i is not None]
        node.slots = slots
        node.candidates = [(int(i), float(probs[i])) for i in ordering]
        node.cursor = 0

    resources = ExitStack()
    session_stats = None
    try:
        if hasattr(model, 'inference_session'):
            session_stats = resources.enter_context(model.inference_session(source, enabled=optimized_inference))
        for _ in range(playouts):
            node, path, score = root, [root], -1.0
            while True:
                slots = node.state.slots()
                if not slots:
                    aig = node.state.to_aig()
                    if merge_completed:
                        aig = merge_equivalent_subtrees(aig, num_inputs)
                    if compute_tts(aig, num_inputs) != target:
                        raise AssertionError('Complete Block state violates equivalence')
                    cost = count_num_ands(aig)
                    if cost < best:
                        incumbent, best = aig, cost
                    stats['completed'] += 1
                    score = 1 - cost / max_nodes
                    break
                if node.candidates is None:
                    prepare(node, slots)
                limit = max(1, int(widening_k * (node.visits + 1) ** widening_alpha))
                while len(node.children) < limit and node.cursor < len(node.candidates):
                    i, prior = node.candidates[node.cursor]
                    node.cursor += 1
                    tokens = unpack_action(i, len(node.slots), model.n)
                    try:
                        state = node.state.transition(node.slots, tokens, target)
                    except ValueError:
                        stats['rejected'] += 1
                        continue
                    node.children[i] = SearchNode(state, prior)
                    stats['block_edges' if len(node.slots) == 3 else 'single_edges'] += 1
                if not node.children:
                    if len(node.slots) == 3:
                        stats['fallback_states'] += 1
                        prepare(node, (node.slots[0],))
                        continue
                    break
                def puct(child):
                    q = child.value_sum / child.visits if child.visits else 0.0
                    return q + cpuct * child.prior * math.sqrt(node.visits + 1) / (1 + child.visits)
                node = max(node.children.values(), key=puct)
                path.append(node)
            for visited in path:
                visited.visits += 1
                visited.value_sum += score
    finally:
        if session_stats is not None and optimized_inference:
            stats.update({k: session_stats[k] for k in ('encoder_calls', 'decoder_tokens',
                         'full_decoder_tokens', 'reused_prefix_tokens')})
        resources.close()
        model.train(was_training)
    return incumbent, stats
