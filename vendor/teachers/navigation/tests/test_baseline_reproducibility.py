"""Integration regressions for sampling/evaluation RNG separation on CPU.

Run: python -m unittest discover -s tests -p 'test_baseline_reproducibility.py' -v
Agent loss/update/checkpoint coverage lives in scripts/verify_baseline_runtime.py.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('baseline_verify', ROOT / 'scripts/verify_baseline_runtime.py')
verify = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verify)

import jax
import numpy as np

from utils.datasets import Dataset
from utils.evaluation import derive_seed, evaluate
from utils.experiment_utils import build_metadata, restore_checkpoint, save_checkpoint


class SeededShortEnv:
    """Small deterministic environment exercising reset, actions, and rendering."""

    def reset(self, *, seed, options):
        self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.state = self.rng.normal(size=2).astype(np.float32)
        self.goal = self.rng.normal(size=2).astype(np.float32)
        return self.state.copy(), {'goal': self.goal.copy()}

    def step(self, action):
        self.step_count += 1
        self.state += 0.1 * np.asarray(action)
        terminated = self.step_count == 3
        return self.state.copy(), float(self.state.sum()), terminated, False, {
            'success': float(np.linalg.norm(self.state - self.goal) < 2),
            'episode': {'length': self.step_count},
        }

    def render(self):
        return np.full((2, 2, 3), self.step_count, dtype=np.uint8)


class KeyedAgent:
    def sample_actions(self, observations, goals, seed, temperature):
        return jax.random.uniform(seed, shape=(2,), minval=-0.8, maxval=0.8)


class BaselineReproducibility(unittest.TestCase):
    def test_compact_dataset_never_samples_final_observations(self):
        data = Dataset.create(seed=4, **verify.synthetic_data(indexed=True))
        indices = data.get_random_idxs(10_000)
        self.assertTrue(np.all(data['valids'][indices] == 1))
        self.assertFalse(np.any(indices % 41 == 40))
        batch = data.sample(len(indices), idxs=indices)
        np.testing.assert_array_equal(batch['next_observations'][:, 0], indices + 1)

    def test_validation_and_global_randomness_do_not_change_training_batches(self):
        for method in verify.METHODS:
            with self.subTest(method=method):
                config = verify.small_config(method)
                control = verify.make_sampler(config, seed=45)
                training = verify.make_sampler(config, seed=45)
                validation = verify.make_sampler(config, seed=46)
                for _ in range(3):
                    expected = control.sample(16)
                    np.random.seed(983)
                    np.random.normal(size=107)
                    validation.sample(23, evaluation=True)
                    actual = training.sample(16)
                    verify.assert_same_tree(expected, actual)

    def test_explicit_validation_rng_is_repeatable(self):
        for method in verify.METHODS:
            with self.subTest(method=method):
                config = verify.small_config(method)
                sampler = verify.make_sampler(config, seed=99)
                first = sampler.sample(8, evaluation=True, rng=np.random.default_rng(98))
                sampler.sample(19)
                second = sampler.sample(8, evaluation=True, rng=np.random.default_rng(98))
                verify.assert_same_tree(first, second)

    def test_hierarchy_future_targets_obey_boundaries_and_chain_order(self):
        for method in ('hiql', 'ota', 'coghp'):
            with self.subTest(method=method):
                config = verify.small_config(method)
                config['actor_p_curgoal'] = 0.0
                config['actor_p_trajgoal'] = 1.0
                config['actor_p_randomgoal'] = 0.0
                sampler = verify.make_sampler(config, seed=78, indexed=True)
                indices = np.array([0, 37, 38, 39, 41, 78, 80, 82, 121, 123, 161, 162])
                batch = sampler.sample(len(indices), idxs=indices)
                terminal_indices = sampler.terminal_locs[np.searchsorted(sampler.terminal_locs, indices)]
                low_targets = batch['low_actor_goals'][:, 0]
                np.testing.assert_array_equal(low_targets, np.minimum(indices + config['subgoal_steps'], terminal_indices))
                targets = batch['high_actor_targets'][..., 0]
                if targets.ndim == 1:
                    targets = targets[:, None]
                self.assertTrue(np.all(targets >= indices[:, None]))
                self.assertTrue(np.all(targets <= terminal_indices[:, None]))
                if method == 'coghp':
                    self.assertTrue(np.all(np.diff(targets, axis=1) <= 0), 'CoGHP must use far-to-near targets')

    def test_evaluation_repeats_and_videos_do_not_change_measured_episodes(self):
        arguments = dict(agent=KeyedAgent(), env=SeededShortEnv(), task_id=1,
                         config={'discrete': False}, num_eval_episodes=4,
                         eval_gaussian=0.1, seed=123)
        stats, trajectories, _ = evaluate(**arguments)
        np.random.seed(14)
        np.random.uniform(size=1000)
        replay_stats, replay_trajectories, _ = evaluate(**arguments, num_video_episodes=2)
        verify.assert_same_tree(stats, replay_stats)
        verify.assert_same_tree(trajectories, replay_trajectories)

    def test_seed_derivation_is_stable_and_separates_streams(self):
        first = [derive_seed(4, task, stream) for task in range(5) for stream in range(3)]
        self.assertEqual(first, [derive_seed(4, task, stream) for task in range(5) for stream in range(3)])
        self.assertEqual(len(first), len(set(first)))
        self.assertTrue(all(0 <= seed < 2**32 for seed in first))

    def test_checkpoint_rejects_wrong_identity_overwrite_and_corruption(self):
        agent = {'weights': np.arange(4, dtype=np.float32), 'rng': jax.random.PRNGKey(42)}
        sampler = SimpleNamespace(rng=np.random.default_rng(4))
        metadata = build_metadata({'batch_size': 8}, 'pointmaze-medium-navigate-v0', 7, 'commit', 'source')
        with tempfile.TemporaryDirectory() as folder:
            save_checkpoint(agent, folder, 1, metadata, sampler, None)
            with self.assertRaises(FileExistsError):
                save_checkpoint(agent, folder, 1, metadata, sampler, None)
            for key, bad_value in (('seed', 8), ('code_signature', 'other'),
                                   ('git_commit', 'other'), ('configuration_signature', 'other')):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    restore_checkpoint(agent, folder, 1, {**metadata, key: bad_value}, sampler, None)
            verify.assert_same_tree(agent, restore_checkpoint(agent, folder, 1, metadata, sampler, None))
            path = Path(folder) / 'params_1.pkl'
            with path.open('ab') as stream:
                stream.write(b'corruption')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                restore_checkpoint(agent, folder, 1, metadata, sampler, None)


if __name__ == '__main__':
    unittest.main()
