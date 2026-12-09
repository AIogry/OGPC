"""RNG, native baseline, current-state, hold timing, and resume contracts."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('evaluate_plan_hold', ROOT / 'scripts/legacy/joint_planner/evaluate_plan_hold.py')
hold = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hold)


class HoldStateMachineTests(unittest.TestCase):
    def callbacks(self):
        self.calls = []

        def native(obs, goal, key, temperature):
            self.calls.append(('native', int(key), float(obs[0])))
            return obs + key

        def predict(obs, goal, key, temperature):
            self.calls.append(('predict', int(key), float(obs[0])))
            return np.stack([obs + 100, obs + 50])

        def execute(obs, goal, command, key, temperature):
            self.calls.append(('execute', int(key), float(obs[0])))
            return obs + command[-1] + key

        return native, predict, execute

    def test_refresh_and_current_observation_and_whole_chain(self):
        policy = hold.HeldCommandPolicy(3, *self.callbacks())
        traces = []
        for step in range(7):
            action, trace = policy(np.array([step]), np.array([9]), step + 10)
            traces.append(trace)
            np.testing.assert_array_equal(action, np.array([step + (step // 3) * 3 + 50 + step + 10]))
        self.assertEqual([t['step'] for t in traces if t['refresh']], [0, 3, 6])
        self.assertEqual(policy.plan_refreshes, 3)
        for step, trace in enumerate(traces):
            np.testing.assert_array_equal(trace['command'], [[100 + step // 3 * 3], [50 + step // 3 * 3]])
            self.assertEqual(trace['plan_age'], step % 3)
        self.assertEqual([c[1] for c in self.calls if c[0] == 'execute'], list(range(10, 17)))
        self.assertNotIn('native', [c[0] for c in self.calls])

    def test_hold1_only_uses_native_action_same_key_auxiliary_read(self):
        policy = hold.HeldCommandPolicy(1, *self.callbacks(), mode='native')
        for step in range(5):
            action, _ = policy(np.array([step]), np.array([9]), step + 10)
            np.testing.assert_array_equal(action, [2 * step + 10])
        self.assertNotIn('execute', [c[0] for c in self.calls])
        self.assertEqual([c[1] for c in self.calls if c[0] == 'native'],
                         [c[1] for c in self.calls if c[0] == 'predict'])

    def test_cached1_uses_executor_on_every_refresh_not_reference_native(self):
        policy = hold.HeldCommandPolicy(1, *self.callbacks(), mode='cached')
        for step in range(5):
            action, trace = policy(np.array([step]), np.array([9]), step + 10)
            np.testing.assert_array_equal(action, [3 * step + 60])
            np.testing.assert_array_equal(trace['native_reference_action'], [2 * step + 10])
        self.assertEqual([c[1] for c in self.calls if c[0] == 'execute'], list(range(10, 15)))
        self.assertEqual([c[1] for c in self.calls if c[0] == 'predict'], list(range(10, 15)))

    def test_reset_drops_command_and_goal_and_changed_goal_rejected(self):
        policy = hold.HeldCommandPolicy(5, *self.callbacks())
        policy(np.array([1]), np.array([9]), 1)
        with self.assertRaises(ValueError):
            policy(np.array([2]), np.array([8]), 2)
        policy.reset()
        _, trace = policy(np.array([2]), np.array([8]), 2)
        self.assertTrue(trace['refresh'])
        self.assertEqual(trace['plan_index'], 0)
        np.testing.assert_array_equal(trace['command'], [[102], [52]])

    def test_resume_checks_protocol_and_payload_hash_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protocol_hash = hold.immutable_protocol(root, {'holds': [1, 5]})
            self.assertEqual(protocol_hash, hold.immutable_protocol(root, {'holds': [1, 5]}))
            with self.assertRaises(ValueError):
                hold.immutable_protocol(root, {'holds': [1, 10]})
            destination = root / 'ep'
            record = dict(protocol_sha256=protocol_hash, steps=2)
            hold.save_episode(destination, {'action': np.zeros((2, 8))}, record)
            self.assertEqual(hold.read_completed_episode(destination, protocol_hash)['steps'], 2)
            with self.assertRaises(FileExistsError):
                hold.save_episode(destination, {}, record)
            with (destination / 'trajectory.npz').open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaises(ValueError):
                hold.read_completed_episode(destination, protocol_hash)


class NativePolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / 'impls'))
        import jax
        from impls.legacy.agents.navigation import NavigationAgent, get_config
        cls.jax = jax
        config = get_config('joint_planner').to_dict()
        config.update(actor_hidden_dims=(16,), value_hidden_dims=(16,), enc_hidden_dims=(16,),
                      feature_dim=8, num_subgoals=2, planner_h_cycles=2, planner_l_cycles=1)
        cls.agent = NavigationAgent.create(7, np.zeros((1, 5), np.float32),
                                           np.zeros((1, 2), np.float32), config)
        cls.callbacks = hold.make_policy_functions(cls.agent)

    def test_real_policy_hold1_matches_native_for_stochastic_and_zero_temperature(self):
        rng = np.random.default_rng(991)
        for temperature in (0.0, 0.7):
            policy = hold.HeldCommandPolicy(1, *self.callbacks, temperature=temperature, mode='native')
            goal = rng.normal(size=5).astype(np.float32)
            for step in range(4):
                obs = rng.normal(size=5).astype(np.float32)
                key = self.jax.random.PRNGKey(step + 31)
                expected = self.agent.sample_actions(obs, goal, key, temperature)
                actual, _ = policy(obs, goal, key)
                np.testing.assert_array_equal(actual, expected)

    def test_real_policy_teacher_path_uses_same_action_rng_when_command_equal(self):
        native, predict, execute = self.callbacks
        obs = np.linspace(-1, 1, 5, dtype=np.float32)
        goal = -obs
        key = self.jax.random.PRNGKey(981)
        for temperature in (0.0, 0.7):
            commands = predict(obs, goal, key, temperature)
            np.testing.assert_allclose(execute(obs, goal, commands, key, temperature),
                                       native(obs, goal, key, temperature), rtol=2e-5, atol=2e-5)

    def test_hold1_episode_trajectory_matches_native_evaluator(self):
        from impls.legacy.utils.evaluation import evaluate, derive_seed

        class ToyEnv:
            def reset(self, seed, options):
                self.rng = np.random.default_rng(seed)
                self.obs = self.rng.normal(size=5).astype(np.float32)
                self.goal = self.rng.normal(size=5).astype(np.float32)
                self.t = 0
                return self.obs.copy(), {'goal': self.goal.copy()}

            def step(self, action):
                self.obs = self.obs.copy()
                self.obs[:2] += np.asarray(action) * .01
                self.obs[2:] += self.rng.normal(size=3).astype(np.float32) * .001
                self.t += 1
                return self.obs.copy(), 0.0, self.t == 6, False, {'success': self.t == 6}

        # No MuJoCo or official task is run: this checks exactly the evaluator
        # reset/policy/noise streams against the native implementation.
        _, trajectories, _ = evaluate(self.agent, ToyEnv(), task_id=1, config={'discrete': False},
                                      num_eval_episodes=3, seed=912, eval_temperature=.4,
                                      eval_gaussian=.02, record_trajectory_metadata=True)
        def behavior(path, goal, geometry, **kwargs):
            return {'steps': len(path) - 1, **kwargs}
        policy = hold.HeldCommandPolicy(1, *self.callbacks, temperature=.4, mode='native')
        for i, native_trajectory in enumerate(trajectories):
            arrays, record = hold.collect_episode(ToyEnv(), policy, 1, 912, i, {}, behavior,
                                                  derive_seed, eval_gaussian=.02)
            for name in ('observation', 'next_observation', 'action', 'reward'):
                np.testing.assert_array_equal(arrays[name], native_trajectory[name])
            self.assertEqual(record['success'], native_trajectory['_metadata']['success'])
            self.assertEqual(record['reset_seed'], native_trajectory['_metadata']['episode_seed'])
            self.assertEqual(record['actor_seed'], native_trajectory['_metadata']['actor_seed'])


if __name__ == '__main__':
    unittest.main()
