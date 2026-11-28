import itertools
from collections import Counter

import bitarray
import numpy as np
import pytest
import torch

from circuit_transformer.block import (BlockTransformer, PartialTree, block_class,
    block_search, collate_blocks, features, position, source_features, target_nodes)
from circuit_transformer.block_training import address_code, collate_packed, encode_file, unpack_positions
from circuit_transformer.utils import Node, NodeWithInv, compute_tts


def literal(i=0, inverted=False):
    return NodeWithInv(Node(i, None, None), inverted)


def gate(left, right, inverted=False):
    return NodeWithInv(Node(None, left, right), inverted)


def test_ordered_and_canonical_class_counts():
    ordered = Counter(block_class(t) for t in itertools.product(range(2, 20), repeat=3))
    canonical = Counter(block_class((b, e, f)) for b in range(2, 20)
                        for e in range(2, 20) for f in range(e, 20))
    assert [ordered[i] for i in range(6)] == [4096, 1024, 64, 512, 128, 8]
    assert [canonical[i] for i in range(6)] == [2176, 512, 48, 272, 64, 6]


def test_scheduler_reconstructs_nonconsecutive_target_without_future_information():
    roots = [gate(gate(literal(), literal(1)), gate(literal(1), literal(0, True)))]
    labels = target_nodes(roots, 2)
    state = PartialTree(2, 1)
    assert state.slots() == ((0,),)
    state = state.assign(state.slots(), (6,))
    assert state.slots() == ((0, 1),)  # establish c separately
    state = state.assign(state.slots(), (6,))
    slots = state.slots()
    assert slots == ((0, 0), (0, 1, 0), (0, 1, 1))
    assert tuple(labels[a] for a in slots) == (6, 4, 3)  # b is a gate
    state = state.transition(slots, tuple(labels[a] for a in slots), compute_tts(roots, 2))
    while slots := state.slots():
        state = state.transition(slots, tuple(labels[a] for a in slots), compute_tts(roots, 2))
    assert compute_tts(state.to_aig(), 2) == compute_tts(roots, 2)


@pytest.mark.parametrize('parent_gate', [6, 7])
@pytest.mark.parametrize('child_gate', [6, 7])
def test_feasibility_matches_exhaustive_boolean_completions(parent_gate, child_gate):
    state = PartialTree(2, 1, nodes={(0,): parent_gate, (0, 0): 2, (0, 1): child_gate,
                                    (0, 1, 0): 4})
    # Enumerate all 16 possible functions at the one remaining hole.
    attainable = set()
    x = np.array([0, 1, 0, 1], bool)
    y = np.array([0, 0, 1, 1], bool)
    for values in itertools.product((False, True), repeat=4):
        c = y & np.array(values)
        if child_gate == 7:
            c = ~c
        out = x & c
        if parent_gate == 7:
            out = ~out
        attainable.add(tuple(out))
    for values in itertools.product((False, True), repeat=4):
        assert state.possible([bitarray.bitarray(values)]) == (values in attainable)


def test_failed_block_is_transactional_and_checks_intermediate_feasibility():
    state = PartialTree(2, 1, nodes={(0,): 6, (0, 1): 6})
    before = dict(state.nodes)
    target = compute_tts([gate(literal(), literal(1))], 2)
    with pytest.raises(ValueError, match='equivalent completion'):
        state.transition(state.slots(), (3, 4, 4), target)
    assert state.nodes == before
    with pytest.raises(ValueError):
        state.transition(state.slots(), (2,), target)


def test_depth_budget_and_complete_equivalence():
    state = PartialTree(2, 1, max_depth=2, max_nodes=3).assign(((0,),), (6,))
    with pytest.raises(ValueError, match='depth'):
        state.assign(((0, 0),), (6,))
    complete = state.assign(((0, 0), (0, 1)), (2, 4))
    assert complete.possible(compute_tts([gate(literal(), literal(1))], 2))
    assert not complete.possible(compute_tts([literal()], 2))


def test_one_forward_joint_distribution_marginals_and_gradient():
    torch.set_num_threads(1)
    model = BlockTransformer(num_inputs=2, embedding_width=64, num_layers=1,
                              intermediate_size=128)
    roots = [gate(literal(), literal(1))]
    state = PartialTree(2, 1, nodes={(0,): 6, (0, 1): 6})
    sample = features(source_features(roots, 2), state, state.slots())
    batch = collate_blocks([sample])
    joint, single, classes = model(batch)
    assert joint.shape == (1, 216) and single.shape == (1, 6)
    probs = joint.softmax(-1)
    masses = torch.stack([probs[:, model.classes == i].sum(-1) for i in range(6)], -1)
    torch.testing.assert_close(classes.softmax(-1), masses)
    batch['label'] = torch.tensor([1])
    loss, _ = model(batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.backbone.enc_embedding_lookup.weight.grad.abs().sum() > 0
    assert model.joint_head.weight.grad.abs().sum() > 0


def test_position_codes_include_highest_bit():
    addr = (1,) + (1,) * 31
    packed = address_code(addr)
    assert packed.bit_length() == 64
    assert np.array_equal(position(addr), [(packed >> i) & 1 for i in range(64)])


def test_prepared_real_record_labels_and_contexts(tmp_path):
    import json
    from circuit_transformer.utils import write_aiger
    roots = [gate(gate(gate(literal(), literal(1)), gate(literal(2), literal(3))),
                  gate(gate(literal(4), literal(5)), gate(literal(6), literal(7))))]
    text = write_aiger(roots, num_inputs=8)
    path = tmp_path / 'sample.json'
    path.write_text(json.dumps([text, 3, text, 3]))
    rows, error = encode_file((str(path), 200, 4, 123))
    assert error is None
    batch = unpack_positions(collate_packed(list(rows)), torch.device('cpu'))
    assert int(batch['kind'].sum()) == 3
    for row in rows:
        # At a Block query a,c have been established, b/e/f are still holes.
        if row['kind']:
            visible = dict(zip(row['context_pos'][:row['lengths'] - 1], row['context'][:row['lengths'] - 1]))
            assert all(visible[p] == 20 for p in row['query_pos'])
            assert visible[int(row['query_pos'][1]) // 4] in (18, 19)  # c is known
            assert row['context'][0] in (18, 19)
    model = BlockTransformer(embedding_width=64, num_layers=1, intermediate_size=128)
    loss, _ = model(batch)
    assert torch.isfinite(loss)


def test_mcts_returns_only_equivalent_incumbents():
    class UniformPolicy:
        training = True
        n = 6
        def eval(self):
            self.training = False
        def train(self, value):
            self.training = value
        def policy(self, source, state, slots):
            size = self.n ** len(slots)
            probs = np.ones(size)
            # Establish gates first to exercise the non-DFS Block action.
            if len(slots) == 1:
                probs[-2:] = 5
            return probs / probs.sum()
    policy = UniformPolicy()
    roots = [gate(literal(), literal(1))]
    result, stats = block_search(policy, roots, num_inputs=2, playouts=8, max_nodes=9)
    assert compute_tts(result, 2) == compute_tts(roots, 2)
    assert stats['block_edges'] > 0
    assert policy.training is True


def test_export_preserves_unused_input_pins():
    from scripts.optimize_block import serialize_with_inputs
    from circuit_transformer.utils import read_aiger
    roots = [gate(literal(0), literal(7, True))]
    serialized = serialize_with_inputs(roots, 8)
    restored, info = read_aiger(aiger_str=serialized)
    assert info[1] == 8
    assert compute_tts(restored, 8) == compute_tts(roots, 8)


def test_preparation_time_budget_keeps_usable_disjoint_splits(tmp_path):
    import json
    from circuit_transformer.block_training import prepare_data, PackedBlocks
    from scripts.optimize_block import serialize_with_inputs
    roots = [gate(gate(gate(literal(), literal(1)), gate(literal(2), literal(3))),
                  gate(gate(literal(4), literal(5)), gate(literal(6), literal(7))))]
    text = serialize_with_inputs(roots, 8)
    original = tmp_path / 'original'
    original.mkdir()
    for i in range(600):
        (original / f'{i}.json').write_text(json.dumps([text, 7, text, 7]))
    output = tmp_path / 'packed'
    manifest = prepare_data(original, output, max_files=600, workers=1, max_seconds=0)
    assert manifest['truncated_by_time']
    assert manifest['processed']['train']['accepted_circuits'] == 256
    assert len(PackedBlocks(output, 'train')) == 1024
    assert len(PackedBlocks(output, 'validation')) == 48
    selected = [json.loads(line) for line in (output / 'selected_files.jsonl').read_text().splitlines()]
    train_files = {s['path'] for s in selected if s['split'] == 'train'}
    validation_files = {s['path'] for s in selected if s['split'] == 'validation'}
    assert train_files.isdisjoint(validation_files)


def test_dataset_extension_preserves_training_prefix_and_validation():
    import copy
    from circuit_transformer.block_training import validate_data_extension
    old = dict(format='v1', seed=1, max_length=200, contexts_per_circuit=4,
               selected_circuits=100, train=[dict(file='train-0.npy', records=20)],
               validation=[dict(file='validation-0.npy', records=8)])
    new = copy.deepcopy(old)
    new['train'].append(dict(file='train-1.npy', records=20))
    validate_data_extension(old, new)
    new['validation'][0]['records'] = 12
    with pytest.raises(ValueError, match='validation'):
        validate_data_extension(old, new)
    new = copy.deepcopy(old)
    new['train'][0]['records'] = 10
    with pytest.raises(ValueError, match='prefix'):
        validate_data_extension(old, new)


def test_resume_offset_preserves_global_samples_across_replica_counts():
    from circuit_transformer.block_training import resume_batch_offset
    checkpoint = dict(effective_batch=512, offset=246,
                      args=dict(micro_batch=128, accumulation=2))
    assert resume_batch_offset(checkpoint, 128, 2) == 246
    assert resume_batch_offset(checkpoint, 128, 1) == 492
    assert resume_batch_offset(checkpoint, 256, 1) == 246
    checkpoint['offset'] = 1
    with pytest.raises(ValueError, match='align'):
        resume_batch_offset(checkpoint, 512, 1)


def test_cached_policy_matches_full_recomputation_across_tree_edits_and_backtracking():
    torch.set_num_threads(1)
    torch.manual_seed(101)
    model = BlockTransformer(num_inputs=2, embedding_width=64, num_layers=2,
                             intermediate_size=128).eval()
    roots = [gate(gate(literal(), literal(1)), gate(literal(1, True), literal()))]
    source = source_features(roots, 2)
    target = target_nodes(roots, 2)
    state, states = PartialTree(2, 1), []
    while slots := state.slots():
        states.append(state)
        state = state.assign(slots, tuple(target[a] for a in slots))
    # Include a repeated state, rollback to an earlier branch, then re-expand.
    sequence = states + states[::-1] + states + states[-1:]
    original_keys = set(model.state_dict())
    with model.inference_session(source) as statistics:
        for partial in sequence:
            for slots in (partial.slots(), (partial.slots()[0],)):
                optimized = model.policy(source, partial, slots)
                with model.inference_session(source, enabled=False):
                    reference = model.policy(source, partial, slots)
                np.testing.assert_allclose(optimized, reference, atol=2e-7, rtol=1e-5)
        assert statistics['encoder_calls'] == 1
        assert 0 < statistics['decoder_tokens'] < statistics['full_decoder_tokens']
        assert statistics['reused_prefix_tokens'] > 0
    assert model._policy_session is None
    assert set(model.state_dict()) == original_keys


def test_inference_session_is_scoped_to_source_and_clears_on_error():
    model = BlockTransformer(num_inputs=2, embedding_width=64, num_layers=1,
                             intermediate_size=128)
    source = source_features([gate(literal(), literal(1))], 2)
    with pytest.raises(RuntimeError, match='eval'):
        with model.inference_session(source):
            pass
    model.eval()
    other = source_features([literal(1)], 2)
    with pytest.raises(ValueError, match='another source'):
        with model.inference_session(source):
            model.policy(source, PartialTree(2, 1))
            model.policy(other, PartialTree(2, 1))
    assert model._policy_session is None


@pytest.mark.parametrize('candidate_order', ['stratified', 'joint'])
def test_cached_and_uncached_search_preserve_equivalence_and_counts(candidate_order):
    torch.set_num_threads(1)
    torch.manual_seed(102)
    model = BlockTransformer(num_inputs=2, embedding_width=64, num_layers=1,
                             intermediate_size=128).eval()
    roots = [gate(literal(), literal(1))]
    slow, old_stats = block_search(model, roots, num_inputs=2, playouts=3,
                                   max_nodes=9, optimized_inference=False, candidate_order=candidate_order)
    fast, new_stats = block_search(model, roots, num_inputs=2, playouts=3,
                                   max_nodes=9, optimized_inference=True, candidate_order=candidate_order)
    assert compute_tts(fast, 2) == compute_tts(slow, 2) == compute_tts(roots, 2)
    for key in ('model_calls', 'completed', 'block_edges', 'single_edges', 'rejected'):
        assert old_stats[key] == new_stats[key]
    assert new_stats['encoder_calls'] == 1
    assert new_stats['decoder_tokens'] < new_stats['full_decoder_tokens']


def test_completed_subtree_hashing_merges_functions_complements_and_outputs():
    from circuit_transformer.block import merge_equivalent_subtrees
    from circuit_transformer.utils import count_num_ands
    xy = gate(literal(), literal(1))
    # Distinct shapes with equal functions: (x&y)&x == y&x.
    a = gate(xy, literal())
    b = gate(literal(1), literal(), inverted=True)
    roots = [a, b]
    merged = merge_equivalent_subtrees(roots, 2)
    assert compute_tts(merged, 2) == compute_tts(roots, 2)
    assert count_num_ands(merged) == 1 < count_num_ands(roots)
    assert merged[0].parent is merged[1].parent
    assert merged[0].inverted != merged[1].inverted
    # Idempotence can remove a gate entirely in favor of an existing input.
    simple = merge_equivalent_subtrees([gate(literal(), literal())], 2)
    assert count_num_ands(simple) == 0


def test_completed_subtree_hashing_rejects_partial_trees():
    from circuit_transformer.block import merge_equivalent_subtrees
    with pytest.raises(ValueError, match='complete'):
        merge_equivalent_subtrees([NodeWithInv(Node(None, literal(), None), False)], 2)
    with pytest.raises(ValueError, match='complete'):
        merge_equivalent_subtrees([NodeWithInv(Node(-2, None, None), False)], 2)
