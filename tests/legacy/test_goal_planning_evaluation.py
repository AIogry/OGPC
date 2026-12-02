"""Full-state controller semantics and frozen batched numerical inference."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'impls'))
import jax
import numpy as np

from impls.legacy.evaluation.goal_planning import (FrozenPolicy, candidate_admissibility, proposal_keys,
                               rollout_batch, restore_env)
from impls.legacy.utils.goal_spec import GoalSpec, StateTransform
from impls.legacy.agents.goal_planning import create_models


def state(x=0.):
    s = np.zeros(29, np.float32)
    s[0] = x
    s[2] = .55
    s[3] = 1.
    return s


def task(number=0, goal_x=10.):
    return {'task_id': number, 'reset_seed': 41+number, 'source_episode': number,
            'initial': state(), 'goal': state(goal_x), 'band': 'near'}


class MockEnv:
    def __init__(self, early_termination=False):
        self.unwrapped = self
        self.s = state()
        self.closed = False
        self.early_termination = early_termination

    def reset(self, seed=None):
        self.seed = seed
        self.s = state()
        return self.s.copy(), {}

    def set_state(self, qpos, qvel):
        self.s = np.r_[qpos, qvel].astype(np.float32)

    def set_goal(self, goal_xy):
        self.goal_xy = np.asarray(goal_xy)

    def get_ob(self):
        return self.s.copy()

    def step(self, action):
        self.s[0] += action[0]
        return self.s.copy(), 0., self.early_termination, False, {}

    def close(self):
        self.closed = True


class MockPolicy:
    seed = 17
    spec = GoalSpec()

    def __init__(self, legal=True, distance=2., action=.25):
        self.legal = legal
        self.distance = distance
        self.action = action
        self.generated = []
        self.commands = []

    def proposals(self, s, g, keys, temperature=.1, k=8):
        self.generated.append((s.copy(), keys.copy(), k))
        candidates = np.repeat(s[:, None], k, axis=1)
        candidates[:, :, 0] += self.distance + np.arange(k)[None]*.1
        return candidates, np.full((len(s), k), self.legal, bool), {
            'quaternion_norm_before_projection': np.ones((len(s), k))}

    def values(self, s, u, g):
        remaining = np.abs(u[:, :, 0]-g[:, None, 0])
        return np.full(u.shape[:2], -10.), remaining, np.abs(s[:, 0]-g[:, 0])

    def actions(self, s, u):
        self.commands.append(u.copy())
        actions = np.zeros((len(s), 8), np.float32)
        actions[:, 0] = self.action
        return actions


class ControllerTests(unittest.TestCase):
    def run_tasks(self, policy, tasks=None, condition=None, **kwargs):
        return rollout_batch(policy, tasks or [task()], condition or {'mode': 'planning', 'k': 1, 'scorer': 0},
                             np.full(7, 100.), .1, env_factory=MockEnv, **kwargs)

    def test_no_valid_candidate_stops_without_retry_or_fallback(self):
        policy = MockPolicy(legal=False)
        rows, traces = self.run_tasks(policy, condition={'mode': 'planning', 'k': 4, 'scorer': 2})
        self.assertEqual(rows[0]['steps'], 0)
        self.assertEqual(rows[0]['reason'], 'no_valid_candidate')
        self.assertEqual(rows[0]['candidates_generated'], 4)
        self.assertEqual(rows[0]['planning_failures'], 1)
        self.assertEqual(rows[0]['restricted_steps'], 2000)
        self.assertEqual(len(policy.generated), 1)
        self.assertEqual(len(policy.commands), 0)
        self.assertEqual(traces['actions'].shape, (0, 8))
        self.assertEqual(traces['decision_candidates'].shape, (1, 8, 29))

    def test_subgoal_is_held_and_timeout_replans_actual_state(self):
        policy = MockPolicy()
        rows, traces = self.run_tasks(policy, local_budget=2, global_budget=5)
        np.testing.assert_array_equal(policy.commands[0], policy.commands[1])
        self.assertEqual(policy.commands[2][0, 0], 2.5)
        self.assertEqual(len(policy.generated), 3)
        self.assertEqual(policy.generated[1][0][0, 0], .5)
        self.assertEqual(rows[0]['local_timeouts'], 2)
        self.assertEqual(rows[0]['steps'], 5)
        np.testing.assert_array_equal(traces['observation_offsets'], [0, 6])
        np.testing.assert_array_equal(traces['action_offsets'], [0, 5])

    def test_global_full_state_hit_wins_at_last_budgeted_step(self):
        rows, _ = self.run_tasks(MockPolicy(), [task(goal_x=1.)], global_budget=2, local_budget=2)
        self.assertTrue(rows[0]['success'])
        self.assertEqual(rows[0]['first_full_step'], 2)
        self.assertEqual(rows[0]['reason'], 'full_state_success')
        self.assertEqual(rows[0]['restricted_steps'], 2)
        self.assertFalse(rows[0]['decisions'][0]['subgoal_hit'])
        self.assertEqual(rows[0]['local_timeouts'], 0)

    def test_xy_hit_does_not_stop_full_state_task(self):
        query = task(goal_x=1.)
        query['goal'][21] = 3.
        rows, _ = self.run_tasks(MockPolicy(), [query], condition={'mode': 'g_only'}, global_budget=4)
        self.assertTrue(rows[0]['xy_success'])
        self.assertFalse(rows[0]['success'])
        self.assertEqual(rows[0]['steps'], 4)
        self.assertEqual(rows[0]['first_xy_step'], 2)

    def test_g_only_bypasses_local_gate_and_initial_success_needs_no_actions(self):
        policy = MockPolicy(legal=False)
        rows, _ = self.run_tasks(policy, [task(goal_x=1.)], condition={'mode': 'g_only'}, global_budget=2)
        self.assertTrue(rows[0]['success'])
        self.assertEqual(rows[0]['candidates_generated'], 0)
        self.assertFalse(rows[0]['g_only_local_gate_applied'])
        policy = MockPolicy()
        rows, _ = self.run_tasks(policy, [task(goal_x=0.)])
        self.assertTrue(rows[0]['success'])
        self.assertEqual(rows[0]['steps'], 0)
        self.assertEqual(policy.generated, [])

    def test_k1_scorers_have_identical_behavior_and_keys(self):
        results = [self.run_tasks(MockPolicy(), condition={'mode': 'planning', 'k': 1, 'scorer': scorer},
                                  local_budget=2, global_budget=5) for scorer in range(3)]
        for rows, traces in results:
            self.assertEqual(rows[0]['k1_identity_checked'], 3)
            np.testing.assert_array_equal(traces['observations'], results[0][1]['observations'])
            np.testing.assert_array_equal(traces['decision_candidates'], results[0][1]['decision_candidates'])
        np.testing.assert_array_equal(proposal_keys(17, [2, 3], [1, 4])[1], proposal_keys(17, [3], [4])[0])

    def test_batch_layout_does_not_change_trajectory_and_progress_is_per_chunk(self):
        queries = [task(1), task(2), task(3)]
        progress = []
        rows, one = self.run_tasks(MockPolicy(), queries, global_budget=3, batch_size=1,
                                  progress_callback=lambda done, total, chunk: progress.append((done, total, len(chunk))))
        _, all_at_once = self.run_tasks(MockPolicy(), queries, global_budget=3, batch_size=3)
        np.testing.assert_array_equal(one['observations'], all_at_once['observations'])
        self.assertEqual(progress, [(1, 3, 1), (2, 3, 1), (3, 3, 1)])
        self.assertEqual([row['trace_index'] for row in rows], [0, 1, 2])

    def test_legacy_termination_raises_and_closes_env(self):
        env = MockEnv(early_termination=True)
        with self.assertRaisesRegex(RuntimeError, 'legacy'):
            rollout_batch(MockPolicy(), [task()], {'mode': 'g_only'}, np.full(7, 100.), .1,
                          global_budget=5, env_factory=lambda: env)
        self.assertTrue(env.closed)

    def test_restore_checks_all_state_components(self):
        initial = state(7.)
        initial[21] = 4.1
        env = MockEnv()
        observed = restore_env(env, initial, 31, goal=state(8.))
        np.testing.assert_array_equal(observed, initial)
        self.assertEqual(env.seed, 31)


class CandidateTests(unittest.TestCase):
    def test_common_domain_has_all_rejections_and_no_scoring_override(self):
        s = state()[None]
        candidates = np.repeat(state(2.)[None, None], 6, axis=1)
        candidates[0, 2] = state(0.)
        candidates[0, 3, 0] = 200.
        legal = np.ones((1, 6), bool); legal[0, 0] = False
        low = np.full((1, 6), -10.); low[0, 4] = -99.
        remaining = np.full((1, 6), 3.); remaining[0, 1] = np.nan
        result = candidate_admissibility(s, candidates, legal, low, remaining, np.array([2.]), np.full(7, 100.), .1)
        np.testing.assert_array_equal(result['allowed'], [[False, False, False, False, False, True]])
        np.testing.assert_array_equal(result['reason_bits'], [[1, 2, 4, 8, 16, 0]])
        self.assertTrue(np.isneginf(result['scores'][0, :, :5]).all())
        self.assertLess(result['scores'][0, 2, 5], 0.)  # Negative progress remains admissible.

    def test_rejects_zero_rho_threshold_and_invalid_envelope(self):
        arguments = (state()[None], state(2.)[None, None], np.ones((1, 1), bool),
                     np.zeros((1, 1)), np.ones((1, 1)), np.ones(1))
        with self.assertRaises(ValueError):
            candidate_admissibility(*arguments, np.ones(7), 0.)
        with self.assertRaises(ValueError):
            candidate_admissibility(*arguments, np.zeros(7), .1)


class FrozenInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = dict(hidden_dims=(8, 8), feature_dim=8, mixer_width=8,
                      h_cycles=2, l_cycles=1, mqe_latent=16, mqe_components=2)
        policy = object.__new__(FrozenPolicy)
        policy.states = create_models(config, 9)
        sample = np.asarray([state(float(i)) for i in range(4)])
        policy.transform = StateTransform.fit(sample)
        policy.batch_size = 2
        policy._action_fn = jax.jit(lambda s, u: policy.states['low'](s, u, method='policy'))
        policy._proposal_fns = {}
        policy._value_fns = {}
        cls.policy = policy
        cls.s = sample[:3]
        cls.g = sample[1:]

    def test_padded_batched_actions_and_values_match_direct_network(self):
        policy = self.policy
        normalized_s, normalized_g = policy.transform.encode(self.s), policy.transform.encode(self.g)
        expected = np.clip(np.asarray(policy.states['low'](normalized_s, normalized_g, method='policy')), -1, 1)
        np.testing.assert_allclose(policy.actions(self.s, self.g), expected, rtol=2e-5, atol=1e-6)
        u = np.repeat(self.g[:, None], 4, axis=1)
        low, remaining, baseline = policy.values(self.s, u, self.g)
        expected_low = np.asarray(policy.states['low'](normalized_s, normalized_g, method='value')).mean(0)
        expected_d = np.asarray(policy.states['mqe'](normalized_s, normalized_g, method='distance')).mean(0)
        np.testing.assert_allclose(low, np.repeat(expected_low[:, None], 4, axis=1), rtol=2e-5, atol=1e-6)
        np.testing.assert_allclose(baseline, expected_d, rtol=2e-5, atol=1e-6)
        self.assertLess(remaining.max(), 1e-6)

    def test_proposal_prefix_and_per_row_key_are_stable(self):
        keys = proposal_keys(2, [5, 6, 7], [0, 1, 3])
        results = [self.policy.proposals(self.s, self.g, keys, temperature=.1, k=k) for k in (1, 4, 8)]
        for k, (raw, legal, metadata) in zip((1, 4, 8), results):
            self.assertEqual(raw.shape, (3, k, 29))
            self.assertEqual(metadata['generated_per_query'], k)
            np.testing.assert_array_equal(raw, results[-1][0][:, :k])
            np.testing.assert_array_equal(legal, results[-1][1][:, :k])
        standalone = self.policy.proposals(self.s[2:], self.g[2:], keys[2:], temperature=.1, k=8)
        np.testing.assert_array_equal(standalone[0], results[-1][0][2:])

    def test_checkpoint_digest_is_checked_before_pickle(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder)/'checkpoint_0100000.pkl'
            checkpoint.write_bytes(b'not a pickle')
            checkpoint.with_suffix('.json').write_text('{"step":100000,"sha256":"incorrect"}')
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                FrozenPolicy(checkpoint)


if __name__ == '__main__':
    unittest.main()
