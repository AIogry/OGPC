"""Fair initialization and reusable training/checkpoint interfaces for MLP."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'impls'))

import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np

from impls.legacy.agents.goal_planning import create_models, proposal_mean, update_proposal
from impls.legacy.networks.goal_planning import create_mlp


class MLPControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = dict(hidden_dims=[512, 512, 512], feature_dim=128,
                          mixer_width=128, h_cycles=8, l_cycles=4,
                          mqe_latent=512, mqe_components=8, learning_rate=3e-4)
        cls.mlp = create_mlp(cls.config, 7)
        cls.original = create_models(cls.config, 7)['proposal']

    def assert_tree_exact(self, expected, actual):
        a, a_structure = jax.tree_util.tree_flatten(expected)
        b, b_structure = jax.tree_util.tree_flatten(actual)
        self.assertEqual(a_structure, b_structure)
        for before, after in zip(a, b):
            np.testing.assert_array_equal(np.asarray(before), np.asarray(after))

    def test_parameter_count_and_common_initialization(self):
        count = lambda state: sum(x.size for x in jax.tree_util.tree_leaves(state.params))
        self.assertEqual(count(self.mlp), 1_938_589)
        self.assertEqual(count(self.original), 1_941_533)
        for name in ('state_encoder', 'goal_encoder', 'head_mlp', 'head'):
            with self.subTest(name=name):
                self.assert_tree_exact(self.original.params[name], self.mlp.params[name])

    def test_update_and_exact_checkpoint_continuation(self):
        rng = np.random.default_rng(71)
        batch = {name: rng.normal(size=(4, 29)).astype(np.float32)
                 for name in ('s', 'g', 'u')}
        initial_prediction = proposal_mean(self.mlp, batch['s'], batch['g'])
        self.assertEqual(initial_prediction.shape, (4, 29))
        self.assertTrue(np.isfinite(np.asarray(initial_prediction)).all())
        updated, metrics = update_proposal(self.mlp, batch)
        self.assertEqual(int(updated.step), int(self.mlp.step) + 1)
        self.assertTrue(all(np.isfinite(np.asarray(x)).all()
                            for x in jax.tree_util.tree_leaves(metrics)))
        self.assertTrue(any(not np.array_equal(np.asarray(a), np.asarray(b))
                            for a, b in zip(jax.tree_util.tree_leaves(self.mlp.params),
                                            jax.tree_util.tree_leaves(updated.params))))
        payload = flax.serialization.to_bytes(updated)
        restored = flax.serialization.from_bytes(create_mlp(self.config, 999), payload)
        self.assert_tree_exact(flax.serialization.to_state_dict(updated),
                               flax.serialization.to_state_dict(restored))
        continuous, continuous_metrics = update_proposal(updated, batch)
        resumed, resumed_metrics = update_proposal(restored, batch)
        self.assert_tree_exact(flax.serialization.to_state_dict(continuous),
                               flax.serialization.to_state_dict(resumed))
        self.assert_tree_exact(continuous_metrics, resumed_metrics)

    def test_same_key_reproducibility_and_seed_separation(self):
        self.assert_tree_exact(self.mlp.params, create_mlp(self.config, 7).params)
        different = create_mlp(self.config, 8)
        self.assertFalse(np.array_equal(np.asarray(self.mlp.params['head']['kernel']),
                                        np.asarray(different.params['head']['kernel'])))
        zero = jnp.zeros((1, 29))
        self.assertEqual(proposal_mean(self.mlp, zero, zero).shape, (1, 29))


if __name__ == '__main__':
    unittest.main()
