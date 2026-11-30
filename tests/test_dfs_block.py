import json

import numpy as np
import pytest
import torch

from circuit_transformer.dfs_block import (DFSBlockTransformer, FragmentTransitions, apply_fragment,
    decode_fragment, dfs_block_search, dfs_block_verified_greedy, fragment_starts, third_position)
from circuit_transformer.dfs_block_data import collate, encode_pair, to_device
from circuit_transformer.model import LogicNetworkEnv, encode_aig
from circuit_transformer.block import position, source_features
from circuit_transformer.utils import Node, NodeWithInv, compute_tts


def x(i=0):
    return NodeWithInv(Node(i, None, None), False)


def g(left, right, inverted=False):
    return NodeWithInv(Node(None, left, right), inverted)


def test_grammar_has_664_distinct_actions_and_no_unused_child_tokens():
    actions = [decode_fragment(i) for i in range(664)]
    assert len(set(actions)) == 664
    assert sum(len(a) == 1 for a in actions) == 16
    assert all(len(a) == (1 if a[0] < 18 else 3) for a in actions)
    assert (18, 18, 18) in actions and (19, 19, 19) in actions
    with pytest.raises(ValueError):
        decode_fragment(664)


def test_third_position_depends_on_the_second_node():
    root = torch.tensor(np.stack([position((0,)), position((0,))]))
    actual = third_position(root, torch.tensor([2, 18]))
    np.testing.assert_array_equal(actual[0].numpy(), position((0, 1)))
    np.testing.assert_array_equal(actual[1].numpy(), position((0, 0, 0)))


@pytest.mark.parametrize('roots', [[g(x(), g(x(1), x(), True))], [g(g(x(), x(1), True), x(1))]])
def test_fragments_replay_real_dfs_masks_and_positions(roots):
    tokens, positions = encode_aig(roots, 2)
    starts = fragment_starts(tokens, 2)
    env = LogicNetworkEnv(compute_tts(roots, 2), 2, and_always_available=True)
    for start in starts:
        size = 3 if tokens[start] >= 6 else 1
        env = apply_fragment(env, tokens[start:start + size])
    assert env.success
    assert compute_tts(env.roots, 2) == compute_tts(roots, 2)
    expected = np.array([[(p >> i) & 1 for i in range(64)] for p in positions])
    np.testing.assert_array_equal(env.positional_encodings, expected)


def test_illegal_intermediate_assignment_does_not_modify_parent():
    env = LogicNetworkEnv(compute_tts([g(x(), x(1))], 2), 2)
    with pytest.raises(ValueError):
        apply_fragment(env, (6, 2, 3))  # x & !x cannot realize x & y
    assert not env.tokens and not env.roots
    with pytest.raises(ValueError):
        apply_fragment(env, (2, 4, 2))


def test_shared_prefixes_preserve_each_transition_and_parent_state():
    roots = [g(g(x(), x(1), True), x(1)), x()]
    env = LogicNetworkEnv(compute_tts(roots, 2), 2, and_always_available=True, max_length=6)
    env.step(6)
    transitions = FragmentTransitions(env)
    for index in range(4 + 2 * 6**2):
        tokens = decode_fragment(index, 2)
        child = transitions.materialize(tokens)
        try:
            expected = apply_fragment(env, tokens)
        except ValueError:
            assert child is None
        else:
            assert child.tokens == expected.tokens
            assert child.rewards == expected.rewards
            assert child.success == expected.success
            np.testing.assert_equal(child.action_masks, expected.action_masks)
    assert env.tokens == [6]
    assert transitions.steps < 4 + 2 * 6**2


@pytest.mark.parametrize('mismatch_at', [2, 3])
def test_verified_draft_rejects_wrong_tail_and_matches_greedy(monkeypatch, mismatch_at):
    target = [g(g(x(), x(1), True), x(2)), x()]
    roots = [g(target[0], x(2)), target[1]]
    model = DFSBlockTransformer(num_inputs=3, embedding_width=64, num_layers=1, intermediate_size=128)
    expected, _ = encode_aig(target, 3)

    def hidden(source, env):
        outputs = torch.arange(env.t + 1).float().reshape(1, -1, 1)
        model._policy_session['outputs'] = outputs
        return outputs[:, -1]

    def logits(states, choice):
        scores = torch.zeros(len(states), model.n)
        for row, state in enumerate(states):
            token = choice(int(state.item()))
            scores[row, token - 2] = 1.
        return scores

    monkeypatch.setattr(model, '_search_hidden', hidden)
    monkeypatch.setattr(model, '_first', lambda states: logits(states, lambda i: expected[min(i, len(expected) - 1)]))
    monkeypatch.setattr(model, '_gate_context', lambda states, *_: states)
    monkeypatch.setattr(model.second_head, 'forward', lambda states: logits(states, lambda i: 6 if i == 0 and mismatch_at == 2 else expected[i + 1]))
    monkeypatch.setattr(model, '_third', lambda states, *_: logits(states, lambda i: 4 if i == 0 and mismatch_at == 3 else expected[i + 2]))

    result, stats = dfs_block_verified_greedy(model, roots)
    assert stats['completed'] == 1
    assert stats['accepted_draft_tokens'] < stats['drafted_tokens']
    assert encode_aig(result, 3)[0] == expected
    assert compute_tts(result, 3) == compute_tts(roots, 3)


@pytest.mark.parametrize(('block_size', 'wrong_fourth', 'confidence'), [
    (4, False, None), (5, False, None), (8, False, None), (5, True, None), (8, False, .65),
])
def test_long_draft_respects_cap_and_stops_at_rooted_subtree_boundary(monkeypatch, block_size, wrong_fourth,
                                                                    confidence):
    target = [g(g(x(), x(1), True), x(2)), x()]
    roots = [g(target[0], x(2)), target[1]]
    expected, positions = encode_aig(target, 3)
    model = DFSBlockTransformer(num_inputs=3, embedding_width=64, num_layers=1, intermediate_size=128)

    def hidden(source, env):
        outputs = torch.arange(env.t + 1).float().reshape(1, -1, 1)
        model._policy_session['outputs'] = outputs
        return outputs[:, -1]

    def scores(indices):
        logits = torch.zeros(len(indices), model.n)
        for row, index in enumerate(indices):
            logits[row, expected[min(int(index.item()), len(expected) - 1)] - 2] = 1
        return logits

    class KnownTail:
        def initial_state(self, context):
            return context

        def advance(self, state, token, next_position):
            index = int(state.item()) + 2
            preceding = 3 if wrong_fourth and index == 4 else expected[index - 1]
            assert token.item() == preceding
            assert next_position[0].tolist() == [(positions[index] >> i) & 1 for i in range(64)]
            logits = scores(state + 2)
            if wrong_fourth and index == 3:
                # The fourth node remains legal but disagrees with the base
                # model. The fifth proposal depends on this wrong prefix.
                logits[0, 3 - 2] = 2.
            return state + 1, logits

    monkeypatch.setattr(model, '_search_hidden', hidden)
    monkeypatch.setattr(model, '_first', scores)
    monkeypatch.setattr(model, '_gate_context', lambda states, *_: states)
    monkeypatch.setattr(model.second_head, 'forward', lambda states: scores(states + 1))
    monkeypatch.setattr(model, '_third', lambda states, *_: scores(states + 2))

    result, stats = dfs_block_verified_greedy(model, roots, block_size=block_size, long_head=KnownTail(),
                                              min_draft_confidence=confidence,
                                              include_generated_tokens=True)
    assert stats['completed'] == 1
    assert stats['generated_tokens'] == expected
    assert encode_aig(result, 3)[0] == expected
    tail_length = 2 if confidence else min(4, block_size - 1)
    expected_counts = [1] * tail_length + [0] * (block_size - 1 - tail_length)
    assert stats['draft_proposed_by_position'] == expected_counts
    assert stats['draft_accepted_by_position'] == ([1, 1, 0, 0] if wrong_fourth else expected_counts)


def test_joint_probabilities_are_normalized_and_keep_conditional_dependence():
    torch.set_num_threads(1)
    torch.manual_seed(50)
    model = DFSBlockTransformer(embedding_width=64, num_layers=1, intermediate_size=128).eval()
    hidden = torch.randn(1, 64)
    root = torch.tensor(position((0,)))[None]
    p = model.joint_log_probs(hidden, root).exp()
    assert p.shape == (1, 664)
    torch.testing.assert_close(p.sum(-1), torch.ones(1))
    first = model._first(hidden).softmax(-1)
    torch.testing.assert_close(p[:, :16], first[:, :16])
    torch.testing.assert_close(p[:, 16:].reshape(1, 2, 18, 18).sum((-1, -2)), first[:, 16:])


def test_full_training_labels_and_causal_joint_loss(tmp_path):
    from scripts.optimize_block import serialize_with_inputs
    roots = [g(g(g(x(), x(1)), g(x(2), x(3))), g(g(x(4), x(5)), g(x(6), x(7))))]
    text = serialize_with_inputs(roots, 8)
    path = tmp_path / 'one.json'
    path.write_text(json.dumps([text, 7, text, 7]))
    encoded, error = encode_pair((str(path), 200, 1234))
    assert error is None
    batch = to_device(collate(list(encoded)), torch.device('cpu'))
    model = DFSBlockTransformer(embedding_width=64, num_layers=1, intermediate_size=128)
    loss, metrics = model(batch)
    assert metrics[2] == 15
    assert metrics[3] > 0
    loss.backward()
    assert model.second_head.weight.grad.abs().sum() > 0
    assert model.third_head.weight.grad.abs().sum() > 0
    assert model.backbone.decoder_layer.layers[0].self_attention.query.weight.grad.abs().sum() > 0
    # Each macro loss must equal its joint probability, with no independent-head assumption.
    with torch.no_grad():
        _, cached = model.backbone(dict(inputs=batch['source'], enc_pos_encoding=batch['source_pos'],
            targets=batch['target'], dec_pos_encoding=batch['target_pos'],
            dec_action_mask=torch.ones(1, batch['target'].shape[1], 20, dtype=torch.bool)))
        total = 0.
        for index in batch['starts'][0].nonzero().flatten().tolist():
            p = model.joint_log_probs(cached['outputs'][:, index], batch['target_pos'][:, index])
            token = int(batch['target'][0, index])
            label = token - 2 if token < 18 else 16 + (token - 18) * 324 + (int(batch['target'][0, index + 1]) - 2) * 18 + int(batch['target'][0, index + 2]) - 2
            total -= p[0, label]
        torch.testing.assert_close(total, metrics[0], rtol=1e-5, atol=1e-5)


def test_input_only_batch_and_full_search_are_safe():
    torch.set_num_threads(1)
    model = DFSBlockTransformer(num_inputs=2, embedding_width=64, num_layers=1, intermediate_size=128)
    root = torch.tensor(position((0,)))[None, None]
    batch = dict(source=torch.tensor([[2, 1]]), source_pos=torch.cat((root, torch.zeros_like(root)), 1),
                 target=torch.tensor([[2, 1]]), target_pos=torch.cat((root, torch.zeros_like(root)), 1),
                 starts=torch.tensor([[True, False]]))
    loss, metrics = model(batch)
    assert torch.isfinite(loss) and metrics[5] == 0
    loss.backward()
    roots = [g(x(), x(1))]
    result, stats = dfs_block_search(model, roots, playouts=2, max_nodes=15)
    assert compute_tts(result, 2) == compute_tts(roots, 2)
    assert stats['encoder_calls'] == 1
    assert model._policy_session is None
