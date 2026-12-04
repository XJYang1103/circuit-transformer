"""Rooted 1/3-node DFS fragments, with conditional probabilities and KV reuse.

X stops the fragment. G consumes the following two DFS nodes; the third node
is the right child if node two is X, or the left grandchild if node two is G.
All existing nodes retain the original 18-token vocabulary.
"""
from __future__ import annotations

import copy
from functools import lru_cache
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .block import BlockTransformer, source_features
from .model import LogicNetworkEnv, stack_to_encoding
from .pytorch_transformer import Seq2SeqTransformer
from .utils import compute_tts, count_num_ands


def fragment_starts(tokens, num_inputs=8):
    """Partition an untruncated, complete DFS node sequence into rooted pieces."""
    starts, index = [], 0
    gate_start = 2 + 2 * num_inputs
    while index < len(tokens):
        token = int(tokens[index])
        if not 2 <= token < gate_start + 2:
            raise ValueError('Fragments contain only input and gate nodes')
        size = 3 if token >= gate_start else 1
        if index + size > len(tokens):
            raise ValueError('Truncated gate fragment')
        starts.append(index)
        index += size
    return starts


def third_position(root_position, second_token, gate_start=18):
    """LSB-first tree bits: append right=2, or left=1 twice."""
    right = F.pad(root_position[..., :-2], (2, 0))
    right[..., 1] = 1
    left_left = F.pad(root_position[..., :-4], (4, 0))
    left_left[..., 0] = left_left[..., 2] = 1
    return torch.where((second_token >= gate_start)[..., None], left_left, right)


def decode_fragment(index, num_inputs=8):
    inputs, vocab = 2 * num_inputs, 2 * num_inputs + 2
    if not 0 <= index < inputs + 2 * vocab * vocab:
        raise ValueError('Fragment index outside grammar')
    if index < inputs:
        return (index + 2,)
    value = index - inputs
    return (inputs + 2 + value // (vocab * vocab), value // vocab % vocab + 2, value % vocab + 2)


def copy_environment(env):
    shared = (env.context_hash, env.tts_bitarray, env.input_tt_bitarray,
              env.input_tt_bitarray_compressed, env.ffw)
    return copy.deepcopy(env, {id(v): v for v in shared if v is not None})


def can_append(env, token):
    return (not env.success and not env.is_finished
            and 2 <= token < env.vocab_size and env.action_masks[-1][token]
            and (env.max_length is None or env.t < env.max_length - 1))


def apply_fragment(env, tokens):
    """Transactional original-environment transition, checking every step."""
    gate_start = 2 + 2 * env.num_inputs
    if len(tokens) not in (1, 3) or (tokens[0] < gate_start) != (len(tokens) == 1):
        raise ValueError('An input fragment has length 1; a gate fragment has length 3')
    if not can_append(env, tokens[0]):
        raise ValueError('Illegal intermediate DFS assignment')
    result = copy_environment(env)
    for token in tokens:
        if not can_append(result, token):
            raise ValueError('Illegal intermediate DFS assignment')
        result.step(token)
    return result


@lru_cache(maxsize=8)
def fragment_tokens(num_inputs):
    literals = 2 * num_inputs
    return tuple(decode_fragment(i, num_inputs) for i in range(literals + 2 * (literals + 2) ** 2))


class FragmentTransitions:
    """Resolve shared prefixes once while keeping every returned child independent."""

    def __init__(self, environment):
        self.environment = environment
        self.prefixes = {(): environment}
        self.steps = 0

    def materialize(self, tokens):
        parent, prefix = self.environment, ()
        for token in tokens[:-1]:
            prefix += (token,)
            if prefix not in self.prefixes:
                if can_append(parent, token):
                    child = copy_environment(parent)
                    child.step(token)
                    self.steps += 1
                else:
                    child = None
                self.prefixes[prefix] = child
            parent = self.prefixes[prefix]
            if parent is None:
                return None
        if not can_append(parent, tokens[-1]):
            return None
        child = copy_environment(parent)
        child.step(tokens[-1])
        self.steps += 1
        return child


class DFSBlockTransformer(BlockTransformer):
    """Reuse tested cache mechanics; use a new grammar and conditional heads.

    The backbone is exactly the original 20-token DFS Transformer. There is no
    partial-tree HOLE vocabulary and no (b,e,f) head. Source/decoder caches are
    inherited, scoped to inference, and absent from the saved state_dict.
    """
    def __init__(self, num_inputs=8, embedding_width=512, num_layers=12,
                 num_attention_heads=8, intermediate_size=2048, max_tree_depth=32,
                 mixed_precision=False):
        nn.Module.__init__(self)
        self.config = dict(num_inputs=num_inputs, embedding_width=embedding_width, num_layers=num_layers,
                           num_attention_heads=num_attention_heads, intermediate_size=intermediate_size,
                           max_tree_depth=max_tree_depth, mixed_precision=mixed_precision)
        self.n, self.gate_start = 2 * num_inputs + 2, 2 * num_inputs + 2
        self.backbone = Seq2SeqTransformer(enc_vocab_size=self.n + 2, dec_vocab_size=self.n + 2,
            embedding_width=embedding_width, num_layers=num_layers, num_attention_heads=num_attention_heads,
            intermediate_size=intermediate_size, max_tree_depth=max_tree_depth, mixed_precision=mixed_precision)
        self.backbone.return_cache = True
        self.position_projection = nn.Linear(2 * max_tree_depth, embedding_width, bias=False)
        def conditioner():
            return nn.Sequential(nn.Linear(embedding_width, embedding_width), nn.GELU(), nn.LayerNorm(embedding_width))
        self.gate_conditioner, self.second_conditioner = conditioner(), conditioner()
        self.second_head, self.third_head = nn.Linear(embedding_width, self.n), nn.Linear(embedding_width, self.n)
        self._policy_session, self._legacy_policy = None, False

    def initialize_backbone(self, checkpoint):
        from .checkpoints import load_checkpoint
        load_checkpoint(self.backbone, checkpoint)

    def _first(self, hidden):
        # Preserve the pretrained original next-node projection, excluding EOS/PAD.
        return F.linear(hidden.float(), self.backbone.dec_embedding_lookup.weight[2:].float())

    def _gate_context(self, hidden, root_token, root_position):
        embedding = self.backbone.dec_embedding_lookup(root_token).float() * math.sqrt(self.backbone.width)
        return self.gate_conditioner(hidden.float() + embedding + self.position_projection(root_position.float()))

    def _third(self, context, second_token, root_position):
        embedding = self.backbone.dec_embedding_lookup(second_token).float() * math.sqrt(self.backbone.width)
        position = third_position(root_position, second_token, self.gate_start)
        hidden = self.second_conditioner(context + embedding + self.position_projection(position.float()))
        return self.third_head(hidden)

    def forward(self, batch):
        b, length = batch['target'].shape
        logits, cache = self.backbone(dict(inputs=batch['source'], enc_pos_encoding=batch['source_pos'],
            targets=batch['target'], dec_pos_encoding=batch['target_pos'],
            dec_action_mask=torch.ones(b, length, self.n + 2, dtype=torch.bool, device=batch['target'].device)))
        rows, indices = batch['starts'].nonzero(as_tuple=True)
        tokens = batch['target'][rows, indices]
        first = logits[rows, indices, 2:]
        root_losses = F.cross_entropy(first, tokens - 2, reduction='none')
        gate = tokens >= self.gate_start
        gr, gi = rows[gate], indices[gate]
        hidden = cache['outputs'][gr, gi]
        root_positions = batch['target_pos'][gr, gi]
        context = self._gate_context(hidden, tokens[gate], root_positions)
        second_token, third_token = batch['target'][gr, gi + 1], batch['target'][gr, gi + 2]
        second = self.second_head(context)
        third = self._third(context, second_token, root_positions)
        tail_loss = F.cross_entropy(second, second_token - 2, reduction='sum') + F.cross_entropy(third, third_token - 2, reduction='sum')
        node_mask = batch['target'] >= 2
        nodes = node_mask.sum()
        joint_sum = root_losses.sum() + tail_loss
        # Maintain the original DFS next-node skill at non-fragment boundaries.
        auxiliary_sum = F.cross_entropy(logits[..., 2:][node_mask], batch['target'][node_mask] - 2, reduction='sum')
        loss = (joint_sum + .1 * auxiliary_sum) / nodes.clamp_min(1)
        root_correct = first.argmax(-1) == tokens - 2
        exact = root_correct.clone()
        exact[gate] &= (second.argmax(-1) == second_token - 2) & (third.argmax(-1) == third_token - 2)
        metrics = torch.stack((joint_sum.detach(), auxiliary_sum.detach(), nodes,
                               torch.tensor(len(tokens), device=nodes.device), exact.sum(), gate.sum(),
                               exact[gate].sum(), root_correct.sum())).float()
        return loss, metrics

    def joint_log_probs(self, hidden, root_position):
        """664 mutually exclusive actions; no duplicated 1/2/3-step prefixes."""
        first = self._first(hidden).log_softmax(-1)
        b, width = hidden.shape
        gates = torch.arange(self.gate_start, self.gate_start + 2, device=hidden.device)[None].expand(b, 2)
        roots = root_position[:, None].expand(b, 2, -1)
        context = self._gate_context(hidden[:, None].expand(b, 2, width), gates, roots)
        second = self.second_head(context).log_softmax(-1)
        seconds = torch.arange(2, self.n + 2, device=hidden.device)[None, None].expand(b, 2, self.n)
        third = self._third(context[:, :, None].expand(b, 2, self.n, width), seconds,
                            roots[:, :, None].expand(b, 2, self.n, -1)).log_softmax(-1)
        triples = first[:, -2:, None, None] + second[..., None] + third
        return torch.cat((first[:, :-2], triples.flatten(1)), -1)

    def _search_hidden(self, source, env):
        if self.training:
            raise RuntimeError('DFS inference requires model.eval()')
        session = self._policy_session
        if session is None:
            session = dict(source=source, encoder_calls=0, decoder_tokens=0,
                           full_decoder_tokens=0, reused_prefix_tokens=0)
        depth = self.config['max_tree_depth']
        sample = dict(source=np.asarray(source[0], np.int64), source_pos=np.asarray(source[1], np.float32),
            context=np.array(env.tokens + [0], np.int64),
            context_pos=np.array(env.positional_encodings + [np.zeros(2 * depth)], np.float32))
        return self._cached_hidden(sample, source, session)

    @torch.no_grad()
    def policy(self, source, env, *, first_only=False):
        hidden = self._search_hidden(source, env)
        if first_only:
            return self._first(hidden)[0].softmax(-1).cpu().numpy()
        depth = self.config['max_tree_depth']
        position = torch.as_tensor(stack_to_encoding(env.tree_stack, env.cur_root_id, depth)[None], device=hidden.device)
        return self.joint_log_probs(hidden, position)[0].exp().cpu().numpy()


def dfs_block_search(model, roots, playouts=1, max_nodes=199, cpuct=1.5):
    """Progressively widened macro PUCT using original DFS masks and rewards."""
    if playouts < 1:
        raise ValueError('playouts must be positive')
    if max_nodes < 1:
        raise ValueError('max_nodes must be positive')
    roots = roots if isinstance(roots, list) else [roots]
    n, depth = model.config['num_inputs'], model.config['max_tree_depth']
    actions = fragment_tokens(n)
    first_tokens = np.fromiter((tokens[0] for tokens in actions), dtype=np.intp)
    truth = compute_tts(roots, n)
    source_tokens, source_pos = source_features(roots, n, depth)
    source = (source_tokens + [1], source_pos + [[0] * (2 * depth)])
    env = LogicNetworkEnv(truth, n, max_tree_depth=depth,
                          max_inference_tree_depth=min(16, depth), max_length=max_nodes + 1)
    def node(environment, prior=1.):
        return dict(env=environment, prior=prior, visits=0, total=0., children={}, candidates=None, cursor=0)
    root = node(env)
    incumbent, cost = roots, count_num_ands(roots)
    stats = dict(backbone_queries=0, fragments=0, rejected=0, masked_candidates=0,
                 forced_fragments=0, environment_steps=0, completed=0, playouts=playouts)
    was_training = model.training
    model.eval()
    try:
        with model.inference_session(source) as cache:
            for _ in range(playouts):
                current, path, value = root, [root], -1.
                while True:
                    environment = current['env']
                    if environment.success:
                        if compute_tts(environment.roots, n) != truth:
                            raise AssertionError('DFS fragment violated logical equivalence')
                        found = count_num_ands(environment.roots)
                        if found < cost:
                            incumbent, cost = environment.roots, found
                        stats['completed'] += 1
                        value = 1 - found / max_nodes
                        break
                    if len(environment.tokens) >= max_nodes:
                        break
                    if current['candidates'] is None:
                        legal = environment.action_masks[-1][first_tokens].copy()
                        if environment.t + 3 > max_nodes:
                            legal[2 * n:] = False
                        stats['masked_candidates'] += len(legal) - int(legal.sum())
                        if not legal.any():
                            break
                        valid = np.flatnonzero(legal)
                        if len(valid) == 1 and valid[0] < 2 * n:
                            # An input is the sole legal action. No score is needed.
                            current['candidates'] = [(valid[0], 1.)]
                            stats['forced_fragments'] += 1
                        else:
                            only_literals = valid[-1] < 2 * n
                            probs = model.policy(source, environment, first_only=only_literals)
                            stats['backbone_queries'] += 1
                            order = np.argsort(-probs[valid], kind='stable')
                            current['candidates'] = [(i, float(probs[i])) for i in valid[order]]
                        current['transitions'] = FragmentTransitions(environment)
                    limit = 1 if playouts == 1 else max(1, int(2 * (current['visits'] + 1) ** .5))
                    while len(current['children']) < limit and current['cursor'] < len(current['candidates']):
                        index, prior = current['candidates'][current['cursor']]
                        current['cursor'] += 1
                        transitions = current['transitions']
                        previous_steps = transitions.steps
                        child = transitions.materialize(actions[index])
                        stats['environment_steps'] += transitions.steps - previous_steps
                        if child is None:
                            stats['rejected'] += 1
                            continue
                        current['children'][index] = node(child, prior)
                        stats['fragments'] += 1
                    if not current['children']:
                        break
                    def score(child):
                        q = child['total'] / child['visits'] if child['visits'] else 0.
                        return q + cpuct * child['prior'] * math.sqrt(current['visits'] + 1) / (1 + child['visits'])
                    current = (next(iter(current['children'].values())) if playouts == 1
                               else max(current['children'].values(), key=score))
                    path.append(current)
                for visited in path:
                    visited['visits'] += 1
                    visited['total'] += value
            stats.update({k: cache[k] for k in ('encoder_calls', 'decoder_tokens', 'reused_prefix_tokens')})
    finally:
        model.train(was_training)
    return incumbent, stats


@torch.no_grad()
def dfs_block_verified_greedy(model, roots, max_nodes=199, *, block_size=3, long_head=None,
                              min_draft_confidence=None, include_generated_tokens=False,
                              on_verified_draft=None):
    """Draft a rooted fragment, then batch the original masked greedy decisions.

    Every committed token is selected by the backbone's next-token head. Draft
    tails only change the grouping of decoder work. A disagreement discards
    the unaccepted tail, and the next query truncates the decoder cache there.
    """
    if max_nodes < 1 or not 1 <= block_size <= 8:
        raise ValueError('max_nodes must be positive and block_size must be between 1 and 8')
    if block_size > 3 and long_head is None:
        raise ValueError('Fragments longer than three nodes require a trained long draft head')
    if min_draft_confidence is not None and not 0 <= min_draft_confidence <= 1:
        raise ValueError('Draft confidence must be between zero and one')
    roots = roots if isinstance(roots, list) else [roots]
    n, depth = model.config['num_inputs'], model.config['max_tree_depth']
    truth = compute_tts(roots, n)
    source_tokens, source_pos = source_features(roots, n, depth)
    source = (source_tokens + [1], source_pos + [[0] * (2 * depth)])
    environment = LogicNetworkEnv(truth, n, max_tree_depth=depth,
                                  max_inference_tree_depth=min(16, depth), max_length=max_nodes + 1)
    stats = dict(backbone_queries=0, drafted_tokens=0, accepted_draft_tokens=0, completed=0,
                 draft_proposed_by_position=[0] * (block_size - 1),
                 draft_accepted_by_position=[0] * (block_size - 1))
    def best_token(scores, mask):
        return int(np.argmax(np.where(mask, scores, -np.inf))) + 2

    was_training = model.training
    model.eval()
    try:
        with model.inference_session(source) as cache:
            hidden, scores = None, None
            while not environment.success and environment.t < max_nodes:
                legal = np.flatnonzero(environment.action_masks[-1][2:])
                if not len(legal):
                    break
                if len(legal) == 1 and legal[0] + 2 < model.gate_start:
                    environment.step(int(legal[0]) + 2)
                    hidden, scores = None, None
                    continue
                if hidden is None:
                    hidden = model._search_hidden(source, environment)
                    stats['backbone_queries'] += 1
                    scores = model._first(hidden)[0].cpu().numpy()
                start = environment.t
                first = best_token(scores, environment.action_masks[-1][2:])
                position = stack_to_encoding(environment.tree_stack, environment.cur_root_id, depth)
                environment.step(first)
                if first < model.gate_start or block_size == 1 or start + 3 > max_nodes:
                    hidden, scores = None, None
                    continue

                # Use one light-head evaluation for the proposed second and
                # third tokens, then choose from the corresponding masks.
                position = torch.as_tensor(position[None], device=hidden.device)
                context = model._gate_context(hidden, torch.tensor([first], device=hidden.device), position)
                second_scores = model.second_head(context)
                tokens = torch.arange(2, model.n + 2, device=hidden.device)
                third_scores = model._third(context.expand(model.n, -1), tokens, position.expand(model.n, -1))
                proposal = torch.cat((second_scores, third_scores), dim=0).cpu().numpy()
                draft = copy_environment(environment)
                masks, drafted = [], []
                remaining_slots = 2
                long_state = None
                for tail_index in range(min(block_size, max_nodes - start) - 1):
                    if not remaining_slots or draft.success:
                        break
                    mask = draft.action_masks[-1][2:]
                    if not mask.any():
                        break
                    if tail_index < 2:
                        candidate_scores = proposal[0 if tail_index == 0 else drafted[0] - 1]
                    else:
                        if long_state is None:
                            long_state = long_head.initial_state(context)
                            # Seed the recurrent state with the second node and
                            # the actual position at which we placed the third.
                            third_pos = torch.as_tensor(draft.positional_encodings[start + 2][None],
                                                        device=hidden.device, dtype=torch.float32)
                            second = torch.tensor([drafted[0]], device=hidden.device)
                            long_state, _ = long_head.advance(long_state, second, third_pos)
                        next_pos = stack_to_encoding(draft.tree_stack, draft.cur_root_id, depth)
                        next_pos = torch.as_tensor(next_pos[None], device=hidden.device, dtype=torch.float32)
                        previous = torch.tensor([drafted[-1]], device=hidden.device)
                        long_state, next_scores = long_head.advance(long_state, previous, next_pos)
                        candidate_scores = next_scores[0].cpu().numpy()
                    token = best_token(candidate_scores, mask)
                    if tail_index >= 2 and min_draft_confidence is not None:
                        legal_scores = candidate_scores[mask]
                        confidence = 1. / np.exp(legal_scores - legal_scores.max()).sum()
                        if confidence < min_draft_confidence:
                            break
                    masks.append(mask)
                    drafted.append(token)
                    draft.step(token)
                    remaining_slots += 1 if token >= model.gate_start else -1
                    stats['draft_proposed_by_position'][tail_index] += 1
                stats['drafted_tokens'] += len(drafted)

                if not drafted or all(mask.sum() == 1 for mask in masks):
                    # No model verification is needed for uniquely legal tails.
                    stats['accepted_draft_tokens'] += len(drafted)
                    for offset in range(len(drafted)):
                        stats['draft_accepted_by_position'][offset] += 1
                    environment, hidden, scores = draft, None, None
                    continue
                hidden = model._search_hidden(source, draft)
                stats['backbone_queries'] += 1
                verification = model._first(cache['outputs'][0, start + 1:draft.t + 1]).cpu().numpy()
                if on_verified_draft is not None and len(drafted) > 2:
                    on_verified_draft(context, drafted, draft.positional_encodings[start + 1:draft.t],
                                      masks, verification[:len(drafted)])
                for offset, (token, mask) in enumerate(zip(drafted, masks)):
                    verified = best_token(verification[offset], mask)
                    if verified != token:
                        for accepted in drafted[:offset]:
                            environment.step(accepted)
                        environment.step(verified)
                        stats['accepted_draft_tokens'] += offset
                        hidden, scores = None, None
                        break
                    stats['draft_accepted_by_position'][offset] += 1
                else:
                    stats['accepted_draft_tokens'] += len(drafted)
                    environment, scores = draft, verification[-1]
            stats.update({k: cache[k] for k in ('encoder_calls', 'decoder_tokens', 'reused_prefix_tokens')})
    finally:
        model.train(was_training)
    if include_generated_tokens:
        stats['generated_tokens'] = list(environment.tokens)
    if environment.success:
        if compute_tts(environment.roots, n) != truth:
            raise AssertionError('Verified greedy violated logical equivalence')
        stats['completed'] = 1
        if count_num_ands(environment.roots) < count_num_ands(roots):
            return environment.roots, stats
    return roots, stats
