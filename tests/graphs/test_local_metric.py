"""Invariants required by the Giant local comparison."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from impls.evaluation.local_metric.bank import episode_partitions
from impls.evaluation.local_metric.report import compare, first_hit, independent_precision
from impls.evaluation.local_metric.rollout import restore, run
from impls.experiments.local_metric.study import CONFIG, actor_record, resolve
from impls.runtime.artifacts import sha, write


class FakeEnv:
    def __init__(self, terminate=True):
        self.unwrapped = self
        self._terminate_at_goal = False
        self.data = SimpleNamespace(qpos=np.zeros(2), qvel=np.zeros(2))
        self.mujoco_renderer = SimpleNamespace(close=lambda: None)
        self.terminate = terminate

    def reset(self, **kw):
        self.steps = 0

    def set_state(self, pos, vel):
        self.data.qpos = pos.copy()
        self.data.qvel = vel.copy()

    def set_goal(self, goal_xy):
        self.cur_goal_xy = goal_xy.copy()

    def get_ob(self):
        return self.data.qpos.copy()

    def get_xy(self):
        return self.data.qpos.copy()

    def step(self, action):
        self.steps += 1
        self.data.qpos[:] = self.steps, 0
        return self.get_ob(), 0, self.terminate and self.steps == 3, False, {'success': self.steps == 1}

    def close(self):
        pass


def settings():
    return dict(radii_m=[.5], budgets=[32], primary_budget=32, cross_targets=6,
                top_k=2, sampling_seed=0, bootstrap_replicates=30)


class LocalMetricTests(unittest.TestCase):
    def test_inventory_input_preserves_actor_identity_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'actor'
            folder.mkdir()
            checkpoint = folder / 'params_1000000.pkl'
            checkpoint.write_bytes(b'identity fixture; not a loadable checkpoint')
            write(folder / 'flags.json', dict(env_name='pointmaze-giant-stitch-v0',
                                             agent=dict(agent_name='gcivl'), seed=0))
            inventory = Path(tmp) / 'inventory.json'
            write(inventory, dict(selected=[dict(env='pointmaze-giant-stitch-v0', method='gcivl',
                  seed=0, artifacts=str(folder), checkpoint_sha256=sha(checkpoint),
                  flags_sha256=sha(folder / 'flags.json'))]))
            result = actor_record(inventory, 'point', 'gcivl', 0)
            self.assertEqual(result['checkpoint'], str(checkpoint))
            checkpoint.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                actor_record(inventory, 'point', 'gcivl', 0)

    def test_no_start_episode_leaks_across_splits(self):
        phases = list(episode_partitions(100, 7).values())
        self.assertEqual(len(set(np.concatenate(phases))), 100)
        self.assertEqual(sum(len(v) for v in phases), 100)

    def test_disallows_changed_oracle_denominator(self):
        cfg = resolve(CONFIG)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'invalid.json'
            write(path, dict(cfg, cross_targets=5))
            with self.assertRaises(ValueError):
                resolve(path)

    def test_matches_precision_oracle_to_selected_count(self):
        rows = []
        for anchor in range(3):
            for target in range(6):
                rows.append(dict(anchor=anchor, target=target, cross=True, phase='evaluation',
                                 group=anchor, xy_distance=target + 2, wall=False,
                                 band=0, movement_pair=False, xy=target, ddl=target + 1,
                                 qrl_iqe=6 - target, **{'hit_32_0.5m': 2 if target == 0 else None}))
        result, _ = compare(rows, settings())
        xy = next(r for r in result if r['metric'] == 'xy' and r['keep'] == 2)
        direct = independent_precision(rows, 'xy', 32, .5, 2)
        self.assertEqual(xy['hits'], direct['hits'])
        self.assertEqual(xy['oracle_precision'], .5)
        self.assertEqual(xy['oracle_any'], 1.)
        self.assertAlmostEqual(xy['random_precision'], 1 / 6)
        self.assertIsNone(first_hit([3, 2, .1], .2, 1))
        self.assertEqual(first_hit([3, 2, .1], .2, 2), 2)

    def test_preserves_velocities_and_stops_only_on_real_terminal(self):
        frame = SimpleNamespace(observation=np.array([[0., 0.], [1., 0.]], np.float32),
                                qpos=np.array([[0., 0.], [1., 0.]], np.float32),
                                qvel=np.array([[.25, -.5], [0., 0.]], np.float32))
        row = dict(anchor=0, target=1, env_seed=0, action_seed=0, query=0)
        env = FakeEnv()
        restore(env, frame, row)
        np.testing.assert_array_equal(env.data.qvel, frame.qvel[0])
        for terminates, stop, count in [(True, 'environment_termination', 3), (False, 'budget', 4)]:
            policy = SimpleNamespace(record={'env': 'pointmaze-giant-stitch-v0'},
                                     ogbench=SimpleNamespace(make_env_and_datasets=lambda *a, **k: FakeEnv(terminates)),
                                     actions=lambda states, goals, keys: np.zeros_like(states))
            with tempfile.TemporaryDirectory() as tmp:
                traces, _ = run(policy, frame, [row], 4, 1, Path(tmp))
            self.assertEqual(traces[0]['native_hits'], [1])
            self.assertEqual(traces[0]['stop'], stop)
            self.assertEqual(len(traces[0]['errors']) - 1, count)
            self.assertEqual(first_hit(traces[0]['errors'], .1, count), 1)


if __name__ == '__main__':
    unittest.main()
