"""Stable study ordering and post-training frozen hold evaluation contracts."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from scripts.legacy.joint_planner import run_study as runner
from tests.legacy.test_plan_hold_queue import FAKE_EVALUATOR


class StudyPlanHoldTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.campaign = self.root / 'campaign'
        # Explicitly outside the campaign: source.parent is not the campaign.
        self.source = self.root / 'external_frozen_source'
        (self.source / 'scripts').mkdir(parents=True)
        (self.source / 'impls/legacy/utils').mkdir(parents=True)
        (self.source / 'scripts/evaluate_plan_hold.py').write_text(FAKE_EVALUATOR)
        (self.source / 'impls/legacy/utils/junction_behavior.py').write_text('# passive frozen helper\n')
        self.study = dict(
            study_id='hold_fixture',
            methods={
                'a_high': dict(agent='navigation', seeds=[0, 1], overrides={}),
                'z_control': dict(agent='navigation', seeds=[0, 1], overrides={}),
            },
            method_order=['z_control', 'a_high'], seed_major_order=True,
            environments={'test-env': {}}, common_agent={'command_content': 'full_state'},
            protocol=dict(train_steps=1000000, log_interval=5000, eval_interval=100000,
                          save_interval=1000000, save_steps=[800000, 900000, 1000000], eval_episodes=50),
            metric=dict(column='evaluation/overall_success', steps=[800000, 900000, 1000000]),
            plan_hold_evaluation=dict(steps=[1000000], holds=[1, 5, 10, 12], episodes=1, tasks=[1]),
        )
        self.study_path = self.root / 'study.json'

    def load(self, study=None):
        self.study_path.write_text(json.dumps(self.study if study is None else study, sort_keys=True))
        return runner.load_study(self.study_path)

    def make_job(self):
        job = runner.plan(self.load(), self.campaign)[0]
        artifacts = Path(job['run_dir']) / 'artifacts'
        artifacts.mkdir(parents=True)
        payload = dict(
            **{'flags.json': dict(env_name='test-env', agent={'config': 1}, eval_temperature=0, eval_gaussian=None)},
            **{'checkpoint_metadata.json': {'fixture': True}, 'reproducibility.json': {'eval_seed': 91},
               'junction_geometry.json': {'fixture': True}},
        )
        for name, value in payload.items():
            (artifacts / name).write_text(json.dumps(value))
        (artifacts / 'params_1000000.pkl').write_bytes(b'frozen-checkpoint')
        (self.campaign / 'campaign.json').write_text(json.dumps(dict(
            source_dir=str(self.source), source=dict(code_signature='fixed-signature', files={})) ))
        return job

    def test_method_order_survives_json_sort_and_seed_major_freeze(self):
        loaded = self.load()
        self.assertEqual(list(loaded['methods']), ['a_high', 'z_control'])
        jobs = runner.plan(loaded, self.campaign)
        self.assertEqual([(job['method'], job['seed']) for job in jobs], [
            ('z_control', 0), ('a_high', 0), ('z_control', 1), ('a_high', 1)])
        filtered = runner.plan(loaded, self.campaign, methods='a_high,z_control')
        self.assertEqual([job['method'] for job in filtered[:2]], ['a_high', 'z_control'])

    def test_method_order_requires_exact_permutation(self):
        for order in ([], ['z_control'], ['z_control', 'z_control'], ['unknown', 'a_high'], 'a_high,z_control'):
            study = copy.deepcopy(self.study)
            study['method_order'] = order
            with self.subTest(order=order), self.assertRaisesRegex(ValueError, 'exact permutation'):
                self.load(study)

    def test_plan_hold_validation_rejects_unsaved_or_invalid_protocol(self):
        variants = [dict(steps=[750000]), dict(holds=[5, 10]), dict(holds=[1, 1]),
                    dict(episodes=0), dict(tasks=[True]), dict(tasks=[]), dict(timeout=0),
                    dict(extra='unsupported')]
        for change in variants:
            study = copy.deepcopy(self.study)
            study['plan_hold_evaluation'].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.load(study)
        self.study['common_agent']['command_content'] = 'position'
        with self.assertRaisesRegex(ValueError, 'full-state'):
            self.load()

    def test_hook_runs_frozen_cpu_evaluator_and_verifies_complete_outputs(self):
        job = self.make_job()
        result = runner.run_diagnostics(job, self.study, self.source, self.root)
        self.assertEqual(result['status'], 'completed')
        record = result['records'][0]
        self.assertEqual(record['probe'], 'plan_hold')
        self.assertEqual(record['validation']['verified_episodes'], 5)
        self.assertIn('--campaign=' + str(self.campaign), record['command'])
        self.assertIn(str(self.source / 'scripts/evaluate_plan_hold.py'), record['command'])
        self.assertEqual(Path(record['output']), Path(job['run_dir']) / 'diagnostics/plan_hold_1000000')
        self.assertTrue((Path(record['output']) / 'summary.json').is_file())
        with self.assertRaises(FileExistsError):
            runner.run_diagnostics(job, self.study, self.source, self.root)

    def test_hook_runs_evaluator_from_archived_snapshot_layout(self):
        previous = self.source / 'scripts/evaluate_plan_hold.py'
        archived = self.source / 'scripts/legacy/joint_planner/evaluate_plan_hold.py'
        archived.parent.mkdir(parents=True)
        previous.rename(archived)
        archived.write_text(FAKE_EVALUATOR.replace('parents[1]', 'parents[3]'))
        job = self.make_job()

        result = runner.run_diagnostics(job, self.study, self.source, self.root)

        self.assertEqual(result['status'], 'completed')
        record, = result['records']
        self.assertIn(str(archived), record['command'])
        self.assertEqual(record['validation']['verified_episodes'], 5)

    def test_legacy_probe_failure_prevents_hold_and_remains_cpu_only(self):
        job = self.make_job()
        study = copy.deepcopy(self.study)
        study['diagnostics'] = dict(steps=[1000000], value_samples=16)
        with patch.object(runner.subprocess, 'run', return_value=subprocess.CompletedProcess([], 3)) as probe:
            result = runner.run_diagnostics(job, study, self.source, self.root)
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(probe.call_count, 1)
        self.assertIn('diagnose_navigation_values.py', probe.call_args.args[0][2])
        self.assertEqual(probe.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
        self.assertEqual(probe.call_args.kwargs['env']['JAX_PLATFORMS'], 'cpu')
        self.assertEqual(probe.call_args.kwargs['env']['PYTHONDONTWRITEBYTECODE'], '1')

    def test_zero_exit_without_summary_is_failed_and_timeout_is_43200(self):
        job = self.make_job()
        with patch.object(runner.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0)) as probe:
            result = runner.run_diagnostics(job, self.study, self.source, self.root)
        self.assertEqual(result['status'], 'failed')
        self.assertIn('error', result['records'][0])
        self.assertEqual(probe.call_args.kwargs['timeout'], 43200)
        self.assertEqual(probe.call_args.kwargs['env']['JAX_PLATFORM_NAME'], 'cpu')
        self.assertNotIn('MUJOCO_EGL_DEVICE_ID', probe.call_args.kwargs['env'])

    def test_custom_timeout_is_recorded_as_probe_failure(self):
        job = self.make_job()
        self.study['plan_hold_evaluation']['timeout'] = 7
        with patch.object(runner.subprocess, 'run', side_effect=subprocess.TimeoutExpired('hold', 7)) as probe:
            result = runner.run_diagnostics(job, self.study, self.source, self.root)
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(probe.call_args.kwargs['timeout'], 7)
        self.assertIn('timed out', result['records'][0]['error'])

    def test_campaign_derivation_checks_actual_run_path(self):
        job = self.make_job()
        self.assertEqual(runner.campaign_for_job(job), self.campaign)
        self.assertNotEqual(self.source.parent, self.campaign)
        changed = {**job, 'method': 'wrong_method'}
        with self.assertRaisesRegex(ValueError, 'matching campaign'):
            runner.campaign_for_job(changed)

    def test_diagnostic_failure_preserves_completed_training_metadata(self):
        study = self.load()
        job = runner.plan(study, self.campaign)[0]
        process = Mock(pid=1234, returncode=0)
        process.poll.return_value = 0
        with patch.object(runner.subprocess, 'Popen', return_value=process), \
                patch.object(runner, 'validate_completed', return_value={'mean': .5}), \
                patch.object(runner, 'run_diagnostics', side_effect=KeyError('malformed probe output')):
            code = runner.run_one(job, '1', study, self.source,
                                  dict(code_signature='source', git_commit='commit'), self.root,
                                  'disabled', threading.Event())
        record = json.loads((Path(job['run_dir']) / 'run.json').read_text())
        self.assertEqual(code, 1)
        self.assertEqual(record['status'], 'completed')
        self.assertEqual(record['returncode'], 0)
        self.assertEqual(record['metric'], {'mean': .5})
        self.assertEqual(record['diagnostics_status'], 'diagnostics_failed')
        self.assertEqual(record['diagnostics']['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
