"""Numerical regression tests against pinned, unmodified official algorithm sources.

Run with JAX_PLATFORMS=cpu python -m unittest discover -s tests -p test_baseline_ports.py.
Golden dataset comparisons replay NumPy RandomState draws through a Generator-like
adapter; production uses an independent Generator for each data stream.
"""

import importlib.util
import pathlib
import sys
import unittest

import jax
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'impls'))

from agents import coghp, crl, gcbc, gciql, gcivl, hiql, ota, qrl
from utils.coghp_datasets import MultiHGCDataset
from utils.datasets import Dataset, GCDataset, HGCDataset
from utils.ota_datasets import OTAHGCDataset


def load_reference(name):
    module_name = '_baseline_reference_' + name
    spec = importlib.util.spec_from_file_location(module_name, ROOT / 'tests' / 'reference' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


OTA_DATA = load_reference('ota_datasets')
COGHP_DATA = load_reference('coghp_datasets')
OTA_AGENT = load_reference('ota_agent')
COGHP_AGENT = load_reference('coghp_agent')
COGHP_NETWORK = load_reference('coghp_network')
COGHP_ENCODERS = load_reference('coghp_encoders')
# Compare using the separately loaded, unmodified official encoder/network too.
COGHP_AGENT.GCEncoder = COGHP_ENCODERS.GCEncoder
COGHP_AGENT.HierarchicalPolicyNetwork = COGHP_NETWORK.HierarchicalPolicyNetwork


class LegacyRNG:
    """Expose RandomState draws with the Generator API, solely for golden tests."""

    def __init__(self, seed):
        self.rs = np.random.RandomState(seed)

    def integers(self, low, high=None, size=None):
        return self.rs.randint(low, high=high, size=size)

    def random(self, size=None):
        return self.rs.random_sample(size)

    def geometric(self, p, size=None):
        return self.rs.geometric(p, size=size)


def fields(compact=True):
    size = 24
    ids = np.arange(size, dtype=np.float32)
    observations = np.stack([ids, np.sin(ids), np.cos(ids)], axis=-1)
    terminals = np.zeros(size, dtype=np.float32)
    terminals[[0, 4, 12, 23]] = 1
    result = dict(
        observations=observations,
        actions=np.stack([np.sin(ids), np.cos(ids)], axis=-1),
        terminals=terminals,
        valids=1 - terminals,
    )
    if not compact:
        result['next_observations'] = observations[np.minimum(np.arange(size) + 1, size - 1)]
    return result


def config_for(module, **overrides):
    config = module.get_config().to_dict()
    config.update(subgoal_steps=3)
    if module is coghp:
        config['num_subgoals'] = 3
    config.update(overrides)
    return config


def assert_tree_equal(case, left, right, close=False):
    l_leaves, l_tree = jax.tree_util.tree_flatten(left)
    r_leaves, r_tree = jax.tree_util.tree_flatten(right)
    case.assertEqual(l_tree, r_tree)
    for l, r in zip(l_leaves, r_leaves):
        if close:
            np.testing.assert_allclose(l, r, rtol=1e-6, atol=1e-6)
        else:
            np.testing.assert_array_equal(l, r)


class SamplerPortTests(unittest.TestCase):
    def test_six_original_method_sampler_configs_match_upstream(self):
        # The pinned OTA reference's Dataset/GCDataset ASTs match OGBench
        # 1d4140997f60c52c6fb0702ec100dc988b18c548 byte-for-byte structurally.
        # Its hierarchical sampler with agent_name=hiql runs the unchanged
        # OGBench branch (the additional OTA high-value branch stays inactive).
        for module in (gcbc, gcivl, gciql, crl, qrl, hiql):
            for geom in (False, True):
                for current_only in (False, True):
                    with self.subTest(method=module.__name__, geom=geom, current_only=current_only):
                        config = module.get_config().to_dict()
                        config.update(value_geom_sample=geom, actor_geom_sample=geom)
                        if current_only:
                            config.update(value_p_curgoal=1.0, value_p_trajgoal=0.0, value_p_randomgoal=0.0)
                        cls_name = config['dataset_class']
                        port_cls = HGCDataset if cls_name == 'HGCDataset' else GCDataset
                        port = port_cls(Dataset.create(**fields()), config, rng=18)
                        upstream = getattr(OTA_DATA, cls_name)(OTA_DATA.Dataset.create(**fields()), config)
                        state = np.random.get_state()
                        try:
                            np.random.seed(18)
                            expected = [upstream.sample(32) for _ in range(3)]
                        finally:
                            np.random.set_state(state)
                        rng = LegacyRNG(18)
                        actual = [port.sample(32, rng=rng) for _ in range(3)]
                        assert_tree_equal(self, expected, actual)

    def test_full_batches_match_official_random_stream(self):
        # Includes active navigation settings and dormant branches to ensure that
        # a port never silently changes published sampler semantics.
        for module, sampler, original, cls_name in [
            (ota, OTAHGCDataset, OTA_DATA, 'HGCDataset'),
            (coghp, MultiHGCDataset, COGHP_DATA, 'MultiHGCDataset'),
        ]:
            for geom in (False, True):
                for actor_random in (0.0, 0.3, 1.0):
                    for compact in (False, True):
                        for explicit_indices in (False, True):
                            with self.subTest(method=module.__name__, geom=geom, random=actor_random,
                                              compact=compact, explicit=explicit_indices):
                                config = config_for(module, value_geom_sample=geom, actor_geom_sample=geom,
                                                    actor_p_randomgoal=actor_random,
                                                    actor_p_trajgoal=1 - actor_random)
                                port = sampler(Dataset.create(**fields(compact)), config, rng=11)
                                upstream = getattr(original, cls_name)(original.Dataset.create(**fields(compact)), config)
                                idxs = np.array([0, 3, 4, 5, 11, 12, 21, 23]) if explicit_indices else None
                                state = np.random.get_state()
                                try:
                                    np.random.seed(95)
                                    expected = upstream.sample(8, idxs=idxs)
                                finally:
                                    np.random.set_state(state)
                                actual = port.sample(8, idxs=idxs, rng=LegacyRNG(95))
                                assert_tree_equal(self, expected, actual)

    def test_current_only_goals_preserve_special_case_draw_order(self):
        for module, sampler, original, cls_name in [
            (ota, OTAHGCDataset, OTA_DATA, 'HGCDataset'),
            (coghp, MultiHGCDataset, COGHP_DATA, 'MultiHGCDataset'),
        ]:
            config = config_for(module, value_p_curgoal=1.0, value_p_trajgoal=0.0, value_p_randomgoal=0.0)
            port = sampler(Dataset.create(**fields()), config, rng=7)
            upstream = getattr(original, cls_name)(original.Dataset.create(**fields()), config)
            state = np.random.get_state()
            try:
                np.random.seed(17)
                expected = upstream.sample(16)
            finally:
                np.random.set_state(state)
            actual = port.sample(16, rng=LegacyRNG(17))
            assert_tree_equal(self, expected, actual)
            np.testing.assert_array_equal(actual['rewards'], 0)
            if module is ota:
                # OTA's current-goal branch uses option termination, not s_t.
                np.testing.assert_array_equal(actual['high_value_goals'], actual['high_value_option_observations'])
                np.testing.assert_array_equal(actual['high_value_masks'], 0)

    def test_ota_options_respect_timeout_goal_and_terminal(self):
        config = config_for(ota, abstraction_factor=2, value_p_curgoal=0.0,
                            value_p_trajgoal=1.0, value_p_randomgoal=0.0,
                            value_geom_sample=False)
        sampler = OTAHGCDataset(Dataset.create(**fields()), config, rng=42)
        idxs = np.tile(np.arange(24), 8)
        batch = sampler.sample(len(idxs), idxs=idxs)
        options = batch['high_value_option_observations'][:, 0]
        goals = batch['high_value_goals'][:, 0]
        terminal = sampler.terminal_locs[np.searchsorted(sampler.terminal_locs, idxs)]
        np.testing.assert_array_equal(options, np.minimum(np.minimum(idxs + 2, terminal), goals))
        np.testing.assert_array_equal(batch['high_value_rewards'], (options == goals).astype(float) - 1)
        np.testing.assert_array_equal(batch['high_value_masks'], (options != goals).astype(float))
        # Actor horizon is independently configured at 3, versus option horizon 2.
        np.testing.assert_array_equal(batch['low_actor_goals'][:, 0], np.minimum(idxs + 3, terminal))

    def test_coghp_future_targets_are_far_to_near_within_episode(self):
        sampler = MultiHGCDataset(Dataset.create(**fields()), config_for(coghp), rng=42)
        idxs = np.tile(np.arange(24), 8)
        batch = sampler.sample(len(idxs), idxs=idxs)
        goals = batch['high_actor_goals'][:, 0]
        targets = batch['high_actor_targets'][:, :, 0]
        terminal = sampler.terminal_locs[np.searchsorted(sampler.terminal_locs, idxs)]
        np.testing.assert_array_equal(targets, np.minimum(idxs[:, None] + np.array([9, 6, 3]), goals[:, None]))
        self.assertTrue(np.all(targets[:, :-1] >= targets[:, 1:]))
        self.assertTrue(np.all(targets <= terminal[:, None]))
        self.assertTrue(np.all(targets >= idxs[:, None]))

    def test_independent_training_validation_and_global_streams(self):
        for module, cls in [(ota, OTAHGCDataset), (coghp, MultiHGCDataset)]:
            first = cls(Dataset.create(**fields()), config_for(module), rng=123)
            second = cls(Dataset.create(**fields()), config_for(module), rng=123)
            assert_tree_equal(self, first.sample(16), second.sample(16))
            global_before = np.random.get_state()
            first.sample(16, evaluation=True, rng=np.random.default_rng(234))
            global_after = np.random.get_state()
            for left, right in zip(global_before, global_after):
                np.testing.assert_array_equal(left, right)
            assert_tree_equal(self, first.sample(16), second.sample(16))


class AgentPortTests(unittest.TestCase):
    def compare_agent(self, module, original, cls_name, sampler_cls):
        config = config_for(module, actor_hidden_dims=(16, 16), value_hidden_dims=(16, 16), batch_size=8)
        if module is ota:
            config['rep_dim'] = 8
        else:
            config.update(feature_dim=8, mixer_hidden=8, enc_hidden_dims=(16, 16))
        sampler = sampler_cls(Dataset.create(**fields()), config, rng=31)
        batch = sampler.sample(8)
        local = getattr(module, cls_name).create(12, batch['observations'], batch['actions'], dict(config))
        remote = getattr(original, cls_name).create(12, batch['observations'], batch['actions'], dict(config))
        assert_tree_equal(self, local.network.params, remote.network.params, close=True)
        # Losses, every logged component, parameter gradients/update and optimizer
        # state are compared with an independent original class and network.
        assert_tree_equal(self, local.total_loss(batch, local.network.params),
                          remote.total_loss(batch, remote.network.params), close=True)
        local, local_info = local.update(batch)
        remote, remote_info = remote.update(batch)
        assert_tree_equal(self, local_info, remote_info, close=True)
        assert_tree_equal(self, local.network.params, remote.network.params, close=True)
        assert_tree_equal(self, local.network.opt_state, remote.network.opt_state, close=True)
        for temperature in (0.0, 0.7):
            kwargs = dict(observations=batch['observations'][0], goals=batch['value_goals'][0],
                          seed=jax.random.PRNGKey(67), temperature=temperature)
            actual = local.sample_actions(**kwargs)
            expected = remote.sample_actions(**kwargs)
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
            self.assertEqual(actual.shape, (2,))
            self.assertTrue(np.isfinite(actual).all())

    def test_ota_loss_update_action_match_official(self):
        self.compare_agent(ota, OTA_AGENT, 'OTAAgent', OTAHGCDataset)

    def test_coghp_loss_update_action_match_official(self):
        self.compare_agent(coghp, COGHP_AGENT, 'CoGHPAgent', MultiHGCDataset)


if __name__ == '__main__':
    unittest.main()
