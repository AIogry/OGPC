"""CPU regression checks for MQE against immutable, pinned upstream sources."""

import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

# These tests never initialize a GPU, including during module import.
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'impls'))

import jax
import numpy as np

from agents import mqe
from utils.datasets import Dataset
from utils.mqe_datasets import MQEGCDataset


def reference(name):
    module_name = '_reference_' + name
    spec = importlib.util.spec_from_file_location(module_name, ROOT / 'tests/reference' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


REFERENCE_NETWORKS = reference('mqe_networks')
REFERENCE_FLAX = reference('mqe_flax_utils')
with patch.dict(sys.modules, {'utils.networks': REFERENCE_NETWORKS}):
    REFERENCE_ENCODERS = reference('mqe_encoders')
with patch.dict(sys.modules, {
    'utils.networks': REFERENCE_NETWORKS,
    'utils.flax_utils': REFERENCE_FLAX,
    'utils.encoders': REFERENCE_ENCODERS,
}):
    REFERENCE_AGENT = reference('mqe_agent')
REFERENCE_DATASETS = reference('mqe_datasets')


class LegacyRNG:
    """Use the exact original MT19937 draws through the production RNG API."""

    def __init__(self, seed):
        self.state = np.random.RandomState(seed)

    def integers(self, low, high=None, size=None):
        return self.state.randint(low, high, size)

    def random(self, size=None):
        return self.state.random_sample(size)

    def geometric(self, p, size=None):
        return self.state.geometric(p, size)

    def binomial(self, n, p, size=None):
        return self.state.binomial(n, p, size)


@contextlib.contextmanager
def seeded_original(seed):
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def fields(observation_dim=3, action_dim=2, compact=True):
    generator = np.random.default_rng(51)
    size = 41
    observations = generator.normal(size=(size, observation_dim)).astype(np.float32)
    # Encoding indices permits boundary assertions without sampler internals.
    observations[:, 0] = np.arange(size, dtype=np.float32)
    terminals = np.zeros(size, dtype=np.float32)
    terminals[[0, 7, 19, 40]] = 1
    result = dict(observations=observations,
                  actions=generator.uniform(-1, 1, (size, action_dim)).astype(np.float32),
                  terminals=terminals, valids=1 - terminals)
    if not compact:
        result['next_observations'] = observations[np.minimum(np.arange(size) + 1, size - 1)]
    return result


def config(**overrides):
    result = mqe.get_config().to_dict()
    result.update(overrides)
    return result


def assert_tree(case, actual, expected, close=False):
    actual_leaves, actual_tree = jax.tree_util.tree_flatten(actual)
    expected_leaves, expected_tree = jax.tree_util.tree_flatten(expected)
    case.assertEqual(actual_tree, expected_tree)
    for actual_leaf, expected_leaf in zip(actual_leaves, expected_leaves):
        if close:
            np.testing.assert_allclose(actual_leaf, expected_leaf, atol=1e-6, rtol=1e-6)
        else:
            np.testing.assert_array_equal(actual_leaf, expected_leaf)


class MQESamplerTests(unittest.TestCase):
    def test_pinned_reference_integrity_and_official_defaults(self):
        manifest = json.loads((ROOT / 'tests/reference/mqe_manifest.json').read_text())
        for name, provenance in manifest.items():
            self.assertEqual(provenance['commit'], '04c2697405233e4313fab43e05bd4d95f1b3e111')
            actual_hash = hashlib.sha256((ROOT / 'tests/reference' / name).read_bytes()).hexdigest()
            self.assertEqual(actual_hash, provenance['sha256'], name)
        expected = REFERENCE_AGENT.get_config().to_dict()
        expected['dataset_class'] = 'MQEGCDataset'
        self.assertEqual(config(), expected)

    def test_repeated_batches_match_original_sampling_stream(self):
        for value_geom in (False, True):
            for intermediate_geom in (False, True):
                for actor_geom in (False, True):
                    for compact in (False, True):
                        for explicit in (False, True):
                            with self.subTest(value_geom=value_geom, intermediate_geom=intermediate_geom,
                                              actor_geom=actor_geom, compact=compact, explicit=explicit):
                                cfg = config(value_geom_sample=value_geom,
                                             intermediate_value_geom_sample=intermediate_geom,
                                             actor_geom_sample=actor_geom)
                                data = fields(compact=compact)
                                candidate = MQEGCDataset(Dataset.create(**data), cfg, rng=11)
                                original = REFERENCE_DATASETS.GCDataset(REFERENCE_DATASETS.Dataset.create(**data), cfg)
                                idxs = np.array([0, 6, 7, 8, 18, 19, 39, 40]) if explicit else None
                                with seeded_original(59):
                                    expected = [original.sample(8, idxs=idxs) for _ in range(3)]
                                rng = LegacyRNG(59)
                                actual = [candidate.sample(8, idxs=idxs, rng=rng) for _ in range(3)]
                                assert_tree(self, actual, expected)

    def test_goal_mixtures_and_optional_binomial_offsets_match_original(self):
        idxs = np.array([1, 6, 8, 18, 20, 39, 40])
        for cur, traj, random in ((0.2, 0.5, 0.3), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)):
            cfg = config(value_p_curgoal=cur, value_p_trajgoal=traj, value_p_randomgoal=random)
            candidate = MQEGCDataset(Dataset.create(**fields()), cfg, rng=2)
            original = REFERENCE_DATASETS.GCDataset(REFERENCE_DATASETS.Dataset.create(**fields()), cfg)
            with seeded_original(23):
                expected = original.sample(len(idxs), idxs=idxs)
            assert_tree(self, candidate.sample(len(idxs), idxs=idxs, rng=LegacyRNG(23)), expected)
        cfg = config()
        candidate = MQEGCDataset(Dataset.create(**fields()), cfg, rng=2)
        original = REFERENCE_DATASETS.GCDataset(REFERENCE_DATASETS.Dataset.create(**fields()), cfg)
        args = dict(p_curgoal=0.0, p_trajgoal=1.0, p_randomgoal=0.0, geom_sample=True,
                    return_offset=True, value_offsets=np.full(len(idxs), 5))
        with seeded_original(43):
            expected = original.sample_goals(idxs, **args)
        actual = candidate.sample_goals(idxs, **args, rng=LegacyRNG(43))
        assert_tree(self, actual, expected)

    def test_intermediate_offsets_and_goal_boundaries(self):
        idxs = np.tile(np.arange(41), 10)
        for geom in (False, True):
            sampler = MQEGCDataset(Dataset.create(**fields()),
                                   config(value_geom_sample=geom, intermediate_value_geom_sample=geom), rng=46)
            batch = sampler.sample(len(idxs), idxs=idxs)
            goals = batch['value_goals'][:, 0]
            middle = batch['intermediate_value_goals'][:, 0]
            terminal = sampler.terminal_locs[np.searchsorted(sampler.terminal_locs, idxs)]
            np.testing.assert_array_equal(batch['value_goals_offsets'], goals - idxs)
            np.testing.assert_array_equal(batch['intermediate_value_goals_offsets'], middle - idxs)
            self.assertEqual(batch['intermediate_value_goals_offsets'].shape, (len(idxs),))
            self.assertTrue(np.all(idxs <= middle))
            self.assertTrue(np.all(middle <= goals))
            self.assertTrue(np.all(goals <= terminal))
            ends = idxs == terminal
            np.testing.assert_array_equal(batch['intermediate_value_goals_offsets'][ends], 0)

    def test_preserves_upstream_epsilon_random_goal_offset_mismatch(self):
        # Force the tiny random-goal interval introduced by upstream's +1e-6.
        # This is a documented upstream limitation, not a silently repaired path.
        class ForcedRNG:
            calls = 0

            def integers(self, low, high=None, size=None):
                return np.zeros(size, dtype=np.int64)

            def geometric(self, p, size=None):
                return np.full(size, 3)

            def random(self, size=None):
                self.calls += 1
                return np.full(size, 0.9999995 if self.calls == 1 else 0.5)

        cfg = config()
        candidate = MQEGCDataset(Dataset.create(**fields()), cfg, rng=1)
        original = REFERENCE_DATASETS.GCDataset(REFERENCE_DATASETS.Dataset.create(**fields()), cfg)
        args = dict(p_curgoal=0.0, p_trajgoal=1.0, p_randomgoal=0.0, geom_sample=True, return_offset=True)
        draws = ForcedRNG()
        with patch.object(np.random, 'randint', draws.integers), \
                patch.object(np.random, 'geometric', draws.geometric), \
                patch.object(np.random, 'rand', draws.random):
            expected = original.sample_goals(np.array([10]), **args)
        actual = candidate.sample_goals(np.array([10]), **args, rng=ForcedRNG())
        assert_tree(self, actual, expected)
        np.testing.assert_array_equal(actual[0], [1])
        np.testing.assert_array_equal(actual[1], [3])

    def test_validation_sampling_does_not_change_training_or_global_rng(self):
        first = MQEGCDataset(Dataset.create(**fields()), config(), rng=67)
        second = MQEGCDataset(Dataset.create(**fields()), config(), rng=67)
        assert_tree(self, first.sample(8), second.sample(8))
        global_before = np.random.get_state()
        expected = first.sample(8, evaluation=True, rng=np.random.default_rng(68))
        actual = first.sample(8, evaluation=True, rng=np.random.default_rng(68))
        assert_tree(self, actual, expected)
        assert_tree(self, first.sample(8), second.sample(8))
        for before, after in zip(global_before, np.random.get_state()):
            np.testing.assert_array_equal(before, after)


class MQEAgentTests(unittest.TestCase):
    def test_full_checkpoint_restores_next_batch_and_update(self):
        from utils.experiment_utils import build_metadata, restore_checkpoint, save_checkpoint

        cfg = config(batch_size=8, actor_hidden_dims=(16, 16), value_hidden_dims=(16, 16), latent_dim=16)
        training = MQEGCDataset(Dataset.create(**fields(2, 2)), cfg, rng=73)
        validation = MQEGCDataset(Dataset.create(**fields(2, 2)), cfg, rng=74)
        batch = training.sample(8)
        agent = mqe.MQEAgent.create(19, batch['observations'][:1], batch['actions'][:1], dict(cfg))
        updated, _ = agent.update(batch)
        metadata = build_metadata(updated.config, 'pointmaze-medium-navigate-v0', 19,
                                  'mqe-test-commit', 'mqe-test-source')
        with tempfile.TemporaryDirectory(prefix='mqe-checkpoint-') as directory:
            save_checkpoint(updated, directory, 1, metadata, training, validation)
            expected_batch = training.sample(8)
            expected_validation = validation.sample(8, evaluation=True)
            new_training = MQEGCDataset(Dataset.create(**fields(2, 2)), cfg, rng=75)
            new_validation = MQEGCDataset(Dataset.create(**fields(2, 2)), cfg, rng=76)
            restored = restore_checkpoint(agent, directory, 1, metadata, new_training, new_validation)
            assert_tree(self, restored, updated)
            actual_batch = new_training.sample(8)
            assert_tree(self, actual_batch, expected_batch)
            assert_tree(self, new_validation.sample(8, evaluation=True), expected_validation)
            assert_tree(self, restored.update(actual_batch), updated.update(expected_batch))

    def test_loss_gradients_update_and_actions_match_official_three_families(self):
        for family, observation_dim, action_dim in [('pointmaze', 2, 2), ('antmaze', 29, 8), ('humanoidmaze', 69, 21)]:
            with self.subTest(family=family):
                cfg = config(batch_size=8, actor_hidden_dims=(16, 16), value_hidden_dims=(16, 16), latent_dim=16)
                sampler = MQEGCDataset(Dataset.create(**fields(observation_dim, action_dim)), cfg, rng=71)
                batch = sampler.sample(cfg['batch_size'])
                candidate = mqe.MQEAgent.create(19, batch['observations'][:1], batch['actions'][:1], dict(cfg))
                original = REFERENCE_AGENT.MQEAgent.create(19, batch['observations'][:1], batch['actions'][:1], dict(cfg))
                assert_tree(self, candidate.network.params, original.network.params, close=True)
                key = jax.random.PRNGKey(21)
                actual = candidate.total_loss(batch, candidate.network.params, rng=key)
                expected = original.total_loss(batch, original.network.params, rng=key)
                assert_tree(self, actual, expected, close=True)
                actual_grad = jax.grad(lambda params: candidate.total_loss(batch, params, rng=key)[0])(candidate.network.params)
                expected_grad = jax.grad(lambda params: original.total_loss(batch, params, rng=key)[0])(original.network.params)
                assert_tree(self, actual_grad, expected_grad, close=True)
                updated, info = candidate.update(batch)
                original_updated, original_info = original.update(batch)
                assert_tree(self, info, original_info, close=True)
                assert_tree(self, updated.network.params, original_updated.network.params, close=True)
                assert_tree(self, updated.network.opt_state, original_updated.network.opt_state, close=True)
                assert_tree(self, updated.rng, original_updated.rng)
                self.assertEqual(int(updated.network.step), int(candidate.network.step) + 1)
                for value in jax.tree_util.tree_leaves((actual, actual_grad, updated.network.params, updated.network.opt_state)):
                    self.assertTrue(np.isfinite(np.asarray(value)).all())
                for temperature in (0.0, 0.7):
                    kwargs = dict(observations=batch['observations'][0], goals=batch['value_goals'][0],
                                  seed=jax.random.PRNGKey(29), temperature=temperature)
                    actions = updated.sample_actions(**kwargs)
                    np.testing.assert_allclose(actions, original_updated.sample_actions(**kwargs), rtol=1e-6, atol=1e-6)
                    self.assertEqual(actions.shape, (action_dim,))
                    self.assertTrue(np.isfinite(np.asarray(actions)).all())
                    self.assertTrue(np.all(np.abs(np.asarray(actions)) <= 1))

    def test_stochastic_actor_and_next_state_mixing_extremes(self):
        for next_state_sample in (0.0, 1.0):
            cfg = config(batch_size=8, actor_hidden_dims=(16,), value_hidden_dims=(16,), latent_dim=16,
                         const_std=False, next_state_sample=next_state_sample)
            sampler = MQEGCDataset(Dataset.create(**fields()), cfg, rng=71)
            batch = sampler.sample(8)
            candidate = mqe.MQEAgent.create(15, batch['observations'][:1], batch['actions'][:1], dict(cfg))
            original = REFERENCE_AGENT.MQEAgent.create(15, batch['observations'][:1], batch['actions'][:1], dict(cfg))
            key = jax.random.PRNGKey(31)
            actual = candidate.total_loss(batch, candidate.network.params, rng=key)
            expected = original.total_loss(batch, original.network.params, rng=key)
            assert_tree(self, actual, expected, close=True)


if __name__ == '__main__':
    unittest.main()
