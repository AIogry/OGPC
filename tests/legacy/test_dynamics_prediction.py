import unittest

import numpy as np

from impls.legacy.utils.dynamics_model import (align_next_quaternion, early_stop_step,
                                       episode_layout, fixed_windows, fit_normalization, model_functions)
from impls.legacy.evaluation.dynamics_prediction import evaluate_windows


class DynamicsPredictionTest(unittest.TestCase):
    def test_windows_and_transition_indices_do_not_cross_terminals(self):
        terminals = np.zeros(60, dtype=bool)
        terminals[[19, 39, 59]] = True
        starts, ends, episode = episode_layout(terminals)
        windows = fixed_windows(starts, ends, [0, 2], 3, 12, horizon=10)
        self.assertEqual(len(windows), 6)
        np.testing.assert_array_equal(episode[windows], episode[windows + 10])
        np.testing.assert_array_equal(episode[windows], episode[windows - 1])
        ix = np.flatnonzero(np.isin(episode, [0, 2]) & ~terminals)
        np.testing.assert_array_equal(episode[ix], episode[ix + 1])

    def test_quaternion_sign_alignment_and_fit_only_normalization(self):
        current = np.zeros((4, 29), np.float32)
        current[:, 3] = 1
        target = current.copy()
        target[:, 3:7] *= -1
        np.testing.assert_array_equal(align_next_quaternion(current, target), current)
        obs = np.vstack([current, 100 * np.ones((1, 29), np.float32)])
        actions = np.zeros((5, 8), np.float32)
        norm = fit_normalization(obs, actions, np.array([0, 1]))
        self.assertEqual(float(norm['input_mean'][0]), 0.)
        self.assertEqual(float(norm['delta_mean'][3]), 0.)

    def test_early_stopping_checks_meaningful_gains(self):
        values = [(5000, 1.0), (10000, .98), (15000, .977), (20000, .976),
                  (25000, .975), (30000, .974)]
        history = [{'step': s, 'validation': {'1': {'normalized_mse': v}}} for s, v in values]
        self.assertEqual(early_stop_step(history), 30000)
        history[-1]['validation']['1']['normalized_mse'] = .96
        self.assertIsNone(early_stop_step(history))

    def test_recorded_action_rollout_comparison(self):
        import jax.numpy as jnp
        obs = np.zeros((15, 29), np.float32)
        obs[:, 3] = 1
        obs[:, 0] = np.arange(15)
        actions = np.ones((15, 8), np.float32)
        norm = {'delta_scale': np.ones(29, np.float32)}
        def rollout(_params, state, seq):
            state = jnp.asarray(state)
            return jnp.stack([state.at[:, 0].add(i) for i in range(1, 11)], axis=1)
        metrics, detail = evaluate_windows(None, rollout, obs, actions, [1, 2], norm)
        self.assertEqual(metrics['10']['xy_error_m']['mean'], 0.)
        self.assertEqual(metrics['10']['normalized_mse'], 0.)
        self.assertEqual(len(detail['xy_error_10']), 2)
        self.assertEqual(metrics['10']['baseline_xy_constant_displacement_m']['mean'], 0.)

    def test_small_model_update_and_quaternion_normalization(self):
        import jax.numpy as jnp
        norm = {'input_mean': np.zeros(37, np.float32), 'input_scale': np.ones(37, np.float32),
                'delta_mean': np.zeros(29, np.float32), 'delta_scale': np.ones(29, np.float32)}
        state, update, predict, rollout = model_functions(norm, 123, hidden=(16, 16))
        initial = jnp.zeros((4, 29)).at[:, 3].set(1.)
        action = jnp.zeros((4, 8))
        state, loss = update(state, jnp.concatenate([initial, action], axis=1), jnp.zeros((4, 29)))
        self.assertTrue(np.isfinite(float(loss)))
        pred = np.asarray(predict(state.params, initial, action))
        self.assertTrue(np.isfinite(pred).all())
        np.testing.assert_allclose(np.linalg.norm(pred[:, 3:7], axis=1), 1., atol=1e-6)
        paths = np.asarray(rollout(state.params, initial, jnp.zeros((4, 10, 8))))
        self.assertEqual(paths.shape, (4, 10, 29))
        self.assertTrue(np.isfinite(paths).all())


if __name__ == '__main__':
    unittest.main()
