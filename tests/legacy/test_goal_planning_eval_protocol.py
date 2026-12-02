"""Evaluation sampling, calibration isolation and statistical denominator tests."""
from collections import Counter
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'impls'))
from impls.legacy.evaluation.goal_protocol import (ValidationData, audit_calibration, build_aggregate,
                                 build_probes, build_tasks, load_validation,
                                 select_calibration)
from impls.legacy.utils.goal_spec import reached


def toy_data(episodes=30, length=100):
    obs = np.zeros((episodes * length, 29), np.float32)
    obs[:, 2], obs[:, 3] = .55, 1.
    frame = np.tile(np.arange(length), episodes)
    obs[:, 0] = -4 + 2 * frame
    obs[:, 1] = -4
    obs[:, 21] = (frame % 2) * 3
    starts = np.arange(episodes, dtype=np.int32) * length
    ends = starts + length - 1
    data = ValidationData('synthetic', 'synthetic', obs, np.zeros((len(obs), 8), np.float32),
                          starts, ends, np.repeat(np.arange(episodes), length))
    columns = length // 2 + 2
    distances = {start: {goal: goal - start for goal in range(start, columns)}
                 for start in range(columns)}
    fit = SimpleNamespace(ncols=columns, distances=distances)
    return data, fit


class TaskTests(unittest.TestCase):
    def test_frozen_tasks_are_stratified_witnessed_and_episode_capped(self):
        data, fit = toy_data(12)
        tasks = build_tasks(data, fit, seed=12, total_per_band=12, max_per_episode=4,
                            candidate_queries=12000)
        self.assertEqual(tasks, build_tasks(data, fit, seed=12, total_per_band=12,
                                            max_per_episode=4, candidate_queries=12000))
        self.assertEqual(Counter(t['band'] for t in tasks), dict.fromkeys(('same', 'near', 'middle', 'far'), 12))
        self.assertEqual(max(Counter(t['source_episode'] for t in tasks).values()), 4)
        self.assertEqual(len({(t['start_index'], t['goal_index']) for t in tasks}), len(tasks))
        for task in tasks:
            s, g = task['start_index'], task['goal_index']
            self.assertLess(s, g)
            self.assertEqual(data.frame_episode[s], data.frame_episode[g])
            self.assertFalse(reached(task['initial'], task['goal']))
            self.assertEqual(task['raw_witness_steps'], g - s)
        self.assertFalse(any(tasks.summary['shortfall'].values()))

    def test_shortfall_is_explicit_and_never_filled_with_duplicates(self):
        data, fit = toy_data(1, 20)
        tasks = build_tasks(data, fit, total_per_band=50, max_per_episode=8, candidate_queries=1000)
        self.assertLessEqual(len(tasks), 8)
        self.assertEqual(tasks.summary['shortfall']['far'], 50)
        self.assertEqual(len({(t['start_index'], t['goal_index']) for t in tasks}), len(tasks))

    def test_loader_preserves_terminal_rows_and_checks_state_semantics(self):
        data, _ = toy_data(2, 20)
        terminals = np.zeros(len(data.obs), bool)
        terminals[data.ends] = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'raw.npz'
            np.savez(path, observations=data.obs, actions=data.actions, terminals=terminals,
                     qpos=data.obs[:, :15], qvel=data.obs[:, 15:])
            result = load_validation(path)
            np.testing.assert_array_equal(result.ends, data.ends)
            np.testing.assert_array_equal(result.obs, data.obs)
            altered = data.obs.copy()
            altered[0, 0] += 1
            np.savez(path, observations=altered, actions=data.actions, terminals=terminals,
                     qpos=data.obs[:, :15], qvel=data.obs[:, 15:])
            with self.assertRaisesRegex(ValueError, 'qpos/qvel'):
                load_validation(path)

    def test_probes_are_split_isolated_duration_stratified_and_reproducible(self):
        data, _ = toy_data(50)
        data.split = {'calibration_select': list(range(25)), 'calibration_audit': list(range(25, 50))}
        probes = build_probes(data)
        self.assertEqual(len(probes), 200)
        self.assertEqual(probes, build_probes(data))
        self.assertEqual(Counter(p['source_episode'] for p in probes), dict.fromkeys(range(25), 8))
        self.assertEqual(set(p['duration_stratum'] for p in probes), {'1-10', '11-25', '26-50'})
        for probe in probes:
            self.assertLess(probe['start_index'], probe['teacher_goal_index'])
            self.assertLessEqual(probe['teacher_goal_index'], probe['final_goal_index'])
            self.assertFalse(reached(probe['initial'], probe['teacher_goal']))
            self.assertIn(probe['candidate_id'], range(8))
        audit = build_probes(data, split='calibration_audit')
        self.assertFalse(set(p['source_episode'] for p in probes)
                         & set(p['source_episode'] for p in audit))


def calibration_records(temperature=.1, success=True, split='calibration_select'):
    return [dict(kind=kind, temperature=temperature, episode=episode, legal=True, active=True,
                 in_envelope=True, rho=.8, success=success, steps=25 if success else 100,
                 final_errors=[0.] * 7, split=split)
            for kind in ('teacher', 'generated') for episode in range(10) for _ in range(10)]


class CalibrationTests(unittest.TestCase):
    def test_coverage_selection_and_frozen_tie_break(self):
        records = calibration_records(.1) + calibration_records(.05)
        result = select_calibration(records)
        self.assertTrue(result['calibrated'])
        self.assertEqual(result['temperature'], .05)
        self.assertEqual(result['rho_min'], .1)
        self.assertEqual(result['selection_summary']['accepted'], 200)
        self.assertEqual(result['selection_summary']['coverage'], 1.)
        self.assertAlmostEqual(result['selection_summary']['discounted_arrival_mean_lower'], .99 ** 25)

    def test_invalid_generated_probes_remain_in_coverage_and_prevent_teacher_only_gate(self):
        records = calibration_records()
        for record in records:
            if record['kind'] == 'generated':
                record['legal'], record['steps'] = False, None
        result = select_calibration(records)
        self.assertFalse(result['calibrated'])
        self.assertIsNone(result['rho_min'])
        row = next(r for r in result['grid'] if r['temperature'] == .1 and r['rho_min'] == .1)
        self.assertEqual(row['accepted'], 100)
        self.assertEqual(row['coverage'], .5)

    def test_audit_cannot_retune_or_be_used_for_selection(self):
        selection = select_calibration(calibration_records())
        audit = calibration_records(success=False, split='calibration_audit')
        with self.assertRaisesRegex(ValueError, 'Audit'):
            select_calibration(audit)
        result = audit_calibration(audit, selection)
        self.assertFalse(result['calibrated'])
        self.assertFalse(result['threshold_retuned'])
        self.assertEqual(result['rho_min'], selection['rho_min'])
        self.assertAlmostEqual(result['summary']['discounted_arrival_mean_upper'], .99 ** 101)
        self.assertEqual(result['summary']['discounted_arrival_mean_lower'], 0.)
        self.assertIsNotNone(result['summary']['success_interval']['boundary_warning'])

    def test_empty_accepted_domain_is_undefined_not_zero_percent(self):
        selection = select_calibration([])
        result = audit_calibration([], selection)
        self.assertIsNone(result['summary']['coverage'])
        self.assertIsNone(result['summary']['success_rate'])
        self.assertIsNone(result['summary']['discounted_arrival_mean_upper'])


class AggregateTests(unittest.TestCase):
    def test_failure_costs_use_fixed_budget_and_pairs_are_aligned(self):
        records = []
        for seed in (0, 1):
            for task_id in (0, 1):
                for condition in ('G0', 'G2'):
                    records.append(dict(seed=seed, task_id=task_id, condition=condition,
                                        source_episode=task_id, band='far', success=task_id == 0,
                                        xy_success=True, steps=20 if task_id == 0 else 3,
                                        path_length=4., budget=2000))
        result = build_aggregate(records, comparisons=[('G2', 'G0')], bootstrap_samples=100)
        summary = result['conditions']['G0']
        self.assertEqual(summary['full_success_rate'], .5)
        self.assertEqual(summary['restricted_steps_mean'], 1010.)
        self.assertEqual(summary['actual_env_steps']['mean'], 11.5)
        self.assertEqual(summary['successful_steps']['mean'], 20.)
        difference = result['paired_comparisons']['G2 minus G0']
        self.assertEqual(difference['matched_tasks'], 4)
        self.assertEqual(difference['full_success_difference']['estimate'], 0.)
        self.assertIsNone(summary['by_band']['near']['full_success_rate'])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            build_aggregate(records + [records[0]], bootstrap_samples=10)


if __name__ == '__main__':
    unittest.main()
