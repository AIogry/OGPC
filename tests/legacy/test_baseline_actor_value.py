"""Scientific contracts for freeze/staging, observed returns and promotion."""
import dataclasses
import tempfile
import unittest
from pathlib import Path
import numpy as np
from impls.legacy.agents.baseline_actor_value import (
    segment_return, restore_frozen, phase_for, config_for, sample_with_goal_indices,
    recording_endpoints, add_segment_batch,
)


class ActorValueContracts(unittest.TestCase):
    def test_preflight_uses_native_configured_batch_size(self):
        from impls.legacy.utils.baseline_actor_value_training import preflight_batch
        class Sampler:
            def __init__(self): self.dataset = self
            def __contains__(self, key): return False
            def get_random_idxs(self, size, rng):
                if size != 256: raise AssertionError('Config-sized native masks would not broadcast')
                return rng.integers(1000, size=size)
            def sample(self, size, idxs, rng):
                if size != 256 or len(idxs) != size: raise AssertionError('Wrong preflight batch')
                return {'observations': np.zeros((size, 2))}
        idx, batch = preflight_batch(Sampler(), {'batch_size': 256})
        self.assertEqual(len(idx), 256)
        self.assertEqual(batch['observations'].shape, (256, 2))

    def test_compact_double_terminal_markers_keep_last_valid_transition(self):
        class Sampler:
            dataset = {'observations': np.array([[0.], [1.], [2.], [100.], [101.], [102.], [103.]]),
                       'terminals': np.array([0, 1, 1, 0, 0, 1, 1]),
                       'valids': np.array([1, 1, 0, 1, 1, 1, 0])}
            terminal_locs = np.array([1, 2, 5, 6])
            def get_observations(self, idx): return self.dataset['observations'][idx]
        ds = Sampler(); idx = np.array([0, 1, 3, 4, 5]); goals = np.array([3, 3, 0, 0, 0])
        np.testing.assert_array_equal(recording_endpoints(ds), [2, 6])
        np.testing.assert_array_equal(ds.terminal_locs, [1, 2, 5, 6])
        one = add_segment_batch(ds, {}, idx, goals, 1, .9)
        np.testing.assert_array_equal(one['segment_next'], ds.get_observations(idx+1))
        np.testing.assert_allclose(one['segment_rewards'], -np.ones(5))
        long = add_segment_batch(ds, {}, idx, goals, 25, .9)
        np.testing.assert_array_equal(long['segment_next'].ravel(), [2, 2, 103, 103, 103])
        np.testing.assert_array_equal(long['segment_lengths'], [2, 1, 3, 2, 1])
        np.testing.assert_allclose(long['segment_rewards'], [-1.9, -1, -2.71, -1.9, -1])
        # Goal index3 belongs to the next recording: no reward or bootstrap can
        # leak its observation100 into the first recording ending at2.
        np.testing.assert_allclose(long['segment_discount'][:2], [.81, .9])

    def test_return_stops_at_goal_and_recording_boundary(self):
        idx = np.array([0, 0, 4, 5, 8])
        goals = np.array([0, 2, 5, 7, 6])
        endpoints, rewards, discount, lengths = segment_return(idx, goals, np.array([6, 10]), 5, .9)
        np.testing.assert_array_equal(endpoints, [5, 5, 6, 6, 10])
        np.testing.assert_array_equal(lengths, [5, 5, 2, 1, 2])
        np.testing.assert_allclose(rewards, [0, -1.9, -1, -1, -1.9])
        np.testing.assert_allclose(discount, [0, 0, 0, .9, .81])
        # A goal beyond the current recording never becomes an in-segment hit.
        self.assertEqual(float(discount[3]), float(np.float32(.9)))

    def test_one_step_matches_native_current_state_reward(self):
        idx = np.arange(9)
        goal = np.array([0, 2, 5, 3, 9, 0, 7, 8, 8])
        end, reward, discount, length = segment_return(idx, goal, np.array([9]), 1, .995)
        np.testing.assert_array_equal(end, idx+1)
        np.testing.assert_allclose(reward, (idx == goal).astype(float)-1)
        np.testing.assert_allclose(discount, .995*(idx != goal))
        with self.assertRaises(ValueError):
            segment_return(np.array([9]), np.array([9]), np.array([9]), 5, .995)

    def test_frozen_adam_momentum_cannot_move_parameters(self):
        import jax
        import jax.numpy as jnp
        import optax
        @dataclasses.dataclass
        class Network:
            params: object
            opt_state: object
            def replace(self, **kw): return dataclasses.replace(self, **kw)
        tx = optax.adam(.01)
        params = {'modules_actor': {'w': jnp.array([1., 2.])}, 'modules_value': {'w': jnp.array([3., 4.])}}
        momentum = jax.tree_util.tree_map(jnp.ones_like, params)
        delta, slots = tx.update(momentum, tx.init(params), params)
        old = Network(optax.apply_updates(params, delta), slots)
        zero = jax.tree_util.tree_map(jnp.zeros_like, params)
        delta, slots = tx.update(zero, old.opt_state, old.params)
        new = Network(optax.apply_updates(old.params, delta), slots)
        self.assertFalse(np.array_equal(new.params['modules_value']['w'], old.params['modules_value']['w']))
        frozen = restore_frozen(old, new, {'modules_actor'})
        np.testing.assert_array_equal(frozen.params['modules_value']['w'], old.params['modules_value']['w'])
        np.testing.assert_array_equal(frozen.opt_state[0].mu['modules_value']['w'], old.opt_state[0].mu['modules_value']['w'])
        np.testing.assert_array_equal(frozen.opt_state[0].nu['modules_value']['w'], old.opt_state[0].nu['modules_value']['w'])
        np.testing.assert_array_equal(frozen.params['modules_actor']['w'], new.params['modules_actor']['w'])
        self.assertEqual(int(frozen.opt_state[0].count), int(new.opt_state[0].count))

    def test_staging_budget_and_coefficients(self):
        self.assertEqual(phase_for('value_then_actor', 25000, 50000), 'value_only')
        self.assertEqual(phase_for('value_then_actor', 25001, 50000), 'actor_only')
        c = {'alpha': .003, 'discount': .995, 'batch_size': 256}
        changed = config_for(c, 'actor_bc_tenth')
        self.assertAlmostEqual(changed['alpha'], .0003)
        self.assertEqual({k: v for k, v in changed.items() if k != 'alpha'}, {k: v for k, v in c.items() if k != 'alpha'})
        self.assertEqual(c['alpha'], .003)

    def test_goal_capture_does_not_change_rng_or_native_batch(self):
        class Sampler:
            def sample_goals(self, idxs, rng): return rng.integers(100, size=len(idxs))
            def get_observations(self, idxs): return np.asarray(idxs)[:, None]
            def sample(self, size, idxs, rng):
                g = self.sample_goals(idxs, rng)
                a = self.sample_goals(idxs, rng)
                return {'value_goals': self.get_observations(g), 'actor_goals': self.get_observations(a)}
        ds = Sampler(); a = np.random.default_rng(2); b = np.random.default_rng(2); idx = np.arange(8)
        native = ds.sample(8, idx, a)
        captured, goals = sample_with_goal_indices(ds, 8, idx, b)
        for key in native: np.testing.assert_array_equal(native[key], captured[key])
        self.assertEqual(a.bit_generator.state, b.bit_generator.state)

    def test_recovering_continuation_damage_is_not_promoted_as_net_gain(self):
        from impls.runtime.artifacts import write, read
        from impls.legacy.experiments.baseline_actor_value_study import spec, promotions
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = {'fine_tune_steps': 50000, 'training_milestones': [25000, 50000],
                'training_seeds': [0, 1, 2], 'training_promotion_gain_pp': 10,
                'mandatory_confirmation_methods': [], 'mandatory_confirmation_arms': [], 'confirmation_rule': 'test'}
            records = [{'id': f'gciql__test__s{s}', 'method': 'gciql', 'env': 'test', 'seed': s} for s in range(3)]
            write(root/'config.json', cfg); write(root/'inventory.json', {'selected': records}); write(root/'jobs.json', [])
            for arm, score in [('native', .7), ('joint', .4), ('actor_only', .65), ('joint_td5', .85)]:
                split = 'pilot' if arm == 'native' else 'pilot_50000'
                out = root/'jobs'/spec('eval', records[0]['id'], arm, split)['id']
                write(out/'status.json', {'status': 'completed'}); write(out/'summary.json', {'success_rate': score})
            promotions(root)
            selected = read(root/'promotion_decisions.json')['decisions'][0]['selected']
            self.assertEqual(len(selected), 1)
            self.assertEqual(selected[0][1], 'joint_td5')


if __name__ == '__main__': unittest.main()
