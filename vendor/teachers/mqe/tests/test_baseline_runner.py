"""CPU-only campaign guarantees; no experiment or GPU process is launched."""
import copy
import contextlib
import io
import importlib.util
import json
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('baseline_runner', ROOT / 'scripts/run_baselines.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class BaselineRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.study = runner.load_study(ROOT / 'configs/navigation_baselines_v1.json')
        self.jobs = runner.plan(self.study, self.root / 'campaign')

    def complete(self, job, score=0.3):
        artifacts = Path(job['run_dir']) / 'artifacts'
        artifacts.mkdir(parents=True)
        flags = dict(self.study['protocol'], env_name=job['environment'], seed=job['seed'],
                     agent=dict(job['agent'], agent_name=job['agent_name']),
                     experiment_code_signature='source-sha', experiment_git_commit='commit')
        runner.write_json(artifacts / 'flags.json', flags)
        runner.write_json(artifacts.parent / 'run.json', dict(
            status='completed', source_signature='source-sha', git_commit='commit',
            job_signature=runner.signature(job), study_signature=runner.signature(self.study)))
        identity = dict(config=flags['agent'], environment=job['environment'], seed=job['seed'])
        metadata = dict(schema_version=1, **identity, configuration_signature=runner.signature(identity),
                        git_commit='commit', code_signature='source-sha')
        runner.write_json(artifacts / 'completion.json', dict(
            status='completed', final_step=self.study['protocol']['train_steps'], metadata=metadata))
        for step in self.study['protocol']['save_steps']:
            checkpoint = artifacts / f'params_{step}.pkl'
            checkpoint.write_bytes(b'mocked complete state')
            runner.write_json(artifacts / f'checkpoint_{step}.json', dict(
                step=step, file=checkpoint.name, bytes=checkpoint.stat().st_size,
                sha256=runner.digest(checkpoint), metadata=metadata))
        (artifacts / 'eval.csv').write_text('step,evaluation/overall_success\n' + ''.join(
            f'{step},{score}\n' for step in self.study['metric']['steps']))
        return artifacts

    def test_full_matrix_and_stable_priority_after_manifest_roundtrip(self):
        identities = {(j['method'], j['environment'], j['seed']) for j in self.jobs}
        self.assertEqual(len(identities), 216)
        self.assertEqual({j['seed'] for j in self.jobs}, {0, 1, 2})
        self.assertEqual([j['method'] for j in self.jobs[:3]], ['hiql', 'ota', 'coghp'])
        self.assertTrue(all(j['environment'] == 'pointmaze-medium-navigate-v0' for j in self.jobs[:8]))
        self.assertEqual([j['seed'] for j in self.jobs], sorted(j['seed'] for j in self.jobs))
        serialized = json.loads(json.dumps(self.study, sort_keys=True))
        self.assertEqual(self.jobs, runner.plan(serialized, self.root / 'campaign'))
        for method in self.study['methods']:
            self.assertEqual(sum(j['method'] == method for j in self.jobs), 27)

    def test_recipes_preserve_method_specific_settings_and_transfer_label(self):
        def config(method, env):
            return next(j for j in self.jobs if j['method'] == method and j['environment'] == env)['agent']
        giant = 'antmaze-giant-navigate-v0'
        self.assertEqual(config('hiql', giant)['discount'], 0.995)
        self.assertNotIn('discount', config('ota', giant))
        self.assertEqual(config('ota', giant)['abstraction_factor'], 5)
        self.assertNotIn('subgoal_steps', config('ota', giant))  # Not the carefully tuned recipe.
        self.assertEqual(config('ota', 'humanoidmaze-large-navigate-v0')['abstraction_factor'], 20)
        self.assertEqual(config('ota', 'humanoidmaze-large-navigate-v0')['subgoal_steps'], 100)
        self.assertEqual(config('coghp', 'pointmaze-giant-navigate-v0')['lr'], 1e-5)
        self.assertEqual(config('coghp', 'pointmaze-giant-navigate-v0')['num_subgoals'], 3)
        for size in ('medium', 'large', 'giant'):
            humanoid, ant = f'humanoidmaze-{size}-navigate-v0', f'antmaze-{size}-navigate-v0'
            self.assertEqual(config('coghp', humanoid), config('coghp', ant))
            provenance = self.study['methods']['coghp']['recipe_provenance'][humanoid]
            self.assertEqual(provenance['kind'], 'untuned_transfer')
            self.assertEqual(provenance['transferred_from'], ant)
        self.assertTrue(all('batch_size' not in j['agent'] for j in self.jobs))

    def test_hardware_contract_and_child_environment(self):
        runner.validate_hardware(self.study, ['0'], 2)
        for gpus, workers in [(['1'], 2), (['0'], 3), (['0', '1'], 2), (['0'], 1)]:
            with self.assertRaises(ValueError):
                runner.validate_hardware(self.study, gpus, workers)
        env = runner.child_environment(self.root, self.root / 'data', '0', 2)
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '0')
        self.assertEqual(env['MUJOCO_EGL_DEVICE_ID'], '0')
        self.assertEqual(env['PYTHONHASHSEED'], '2')
        self.assertEqual(env['XLA_PYTHON_CLIENT_PREALLOCATE'], 'false')
        self.assertEqual(env['MUJOCO_GL'], 'egl')
        self.assertEqual(env['PYTHONDONTWRITEBYTECODE'], '1')
        self.assertEqual(env['OPENBLAS_NUM_THREADS'], '1')

    def test_command_retains_required_checkpoints_and_explicit_data_path(self):
        command = runner.command(self.jobs[0], self.study, self.root / 'source',
                                 {'git_commit': 'abc', 'code_signature': 'sha'}, 'offline', self.root / 'data')
        self.assertIn('--save_steps=800000,900000,1000000', command)
        self.assertIn('--dataset_dir=' + str(self.root / 'data'), command)
        self.assertIn('--require_gpu=True', command)
        self.assertIn('--checkpoint_signature_required=True', command)
        self.assertFalse(any(argument.startswith('--agent.batch_size=') for argument in command))

    def test_dispatch_runs_exactly_two_concurrent_process_slots_on_gpu_zero(self):
        lock, rendezvous = threading.Lock(), threading.Barrier(2)
        active, maximum, calls = 0, 0, []
        def execute(job, gpu):
            nonlocal active, maximum
            with lock:
                active += 1
                maximum = max(active, maximum)
                calls.append((job, gpu))
            if job < 2:
                rendezvous.wait(timeout=2)
            time.sleep(0.01)
            with lock:
                active -= 1
            return 0
        self.assertEqual(runner.dispatch(list(range(12)), ['0'], execute, threading.Event(), 2), 0)
        self.assertEqual(maximum, 2)
        self.assertEqual(len(calls), 12)
        self.assertEqual({gpu for _, gpu in calls}, {'0'})

    def test_failure_stops_new_dispatch_but_does_not_cancel_inflight_job(self):
        rendezvous, failed = threading.Barrier(2), threading.Event()
        calls, completed = [], []
        def execute(job, gpu):
            calls.append(job)
            rendezvous.wait(timeout=2)
            if job == 0:
                failed.set()
                return 1
            self.assertTrue(failed.wait(timeout=2))
            time.sleep(0.03)
            completed.append(job)
            return 0
        self.assertEqual(runner.dispatch(list(range(12)), ['0'], execute, threading.Event(), 2), 1)
        self.assertEqual(set(calls), {0, 1})
        self.assertEqual(completed, [1])

    def test_metric_requires_exact_unique_finite_scoring_steps(self):
        path = self.root / 'eval.csv'
        header = 'step,evaluation/overall_success\n'
        path.write_text(header + '700000,1\n800000,0.2\n900000,0.4\n1000000,0.6\n')
        self.assertAlmostEqual(runner.read_metric(path, self.study['metric'])['mean'], 0.4)
        for content in ['800000,0.2\n900000,0.4\n',
                        '800000,0.2\n900000,0.4\n1000000,0.6\n900000,0.3\n',
                        '800000,nan\n900000,0.4\n1000000,0.6\n',
                        '800000,1.01\n900000,0.4\n1000000,0.6\n']:
            path.write_text(header + content)
            with self.assertRaises(ValueError):
                runner.read_metric(path, self.study['metric'])

    def test_complete_run_validates_config_and_checksum_including_cached_hash(self):
        job = self.jobs[0]
        artifacts = self.complete(job)
        self.assertAlmostEqual(runner.validate_completed(job, self.study)['mean'], 0.3)
        changed = copy.deepcopy(self.study)
        changed['protocol']['eval_episodes'] = 100
        with self.assertRaisesRegex(ValueError, 'configuration identity'):
            runner.validate_completed(job, changed)
        checkpoint = artifacts / 'params_900000.pkl'
        checkpoint.write_bytes(b'X' * checkpoint.stat().st_size)
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            runner.validate_completed(job, self.study)

    def test_missing_checkpoint_or_wrong_completion_cannot_be_scored(self):
        job = self.jobs[0]
        artifacts = self.complete(job)
        (artifacts / 'params_800000.pkl').unlink()
        with self.assertRaisesRegex(ValueError, 'Missing checkpoint'):
            runner.validate_completed(job, self.study)
        completion = json.loads((artifacts / 'completion.json').read_text())
        completion['final_step'] = 900000
        runner.write_json(artifacts / 'completion.json', completion)
        with self.assertRaisesRegex(ValueError, 'completion record mismatch'):
            runner.validate_completed(job, self.study)

    def test_existing_failed_attempt_is_never_overwritten_and_completed_is_revalidated(self):
        job = self.jobs[0]
        directory = Path(job['run_dir'])
        directory.mkdir(parents=True)
        runner.write_json(directory / 'run.json', {'status': 'failed'})
        with self.assertRaisesRegex(ValueError, 'Existing failed attempt'):
            runner.pending_jobs([job], self.study)
        with mock.patch.object(runner.subprocess, 'Popen') as popen:
            with self.assertRaises(FileExistsError):
                runner.run_one(job, '0', self.study, self.root, {}, self.root, 'offline', threading.Event())
            popen.assert_not_called()
        fresh = runner.plan(self.study, self.root / 'campaign', attempt=1)[0]
        self.assertEqual(runner.pending_jobs([fresh], self.study), [fresh])
        self.assertNotEqual(fresh['run_dir'], job['run_dir'])

    def test_summary_only_scores_all_three_training_seeds_with_sample_sd(self):
        jobs = [j for j in self.jobs if j['method'] == 'hiql' and j['environment'] == 'pointmaze-medium-navigate-v0']
        self.complete(jobs[0], 0.2)
        self.complete(jobs[1], 0.3)
        _, summaries = runner.collect_results(jobs, self.study)
        self.assertEqual(summaries[0]['status'], 'incomplete')
        self.assertEqual(summaries[0]['mean_success'], '')
        self.complete(jobs[2], 0.4)
        rows, summaries = runner.collect_results(jobs, self.study)
        self.assertEqual(len(rows), 3)
        self.assertAlmostEqual(summaries[0]['mean_success'], 0.3)
        self.assertAlmostEqual(summaries[0]['sample_sd'], 0.1)
        runner.publish_results(jobs, self.study, self.root / 'campaign')
        self.assertTrue((self.root / 'campaign/results.csv').is_file())
        self.assertTrue((self.root / 'campaign/summary.csv').is_file())

    def test_explicit_retry_selection_preserves_full_report_and_never_picks_best(self):
        campaign = self.root / 'campaign'
        campaign.mkdir()
        runner.record_attempt_selection(self.study, campaign, self.jobs)
        retries = runner.selected_plan(self.study, campaign, methods='ota',
                                       environments='pointmaze-medium-navigate-v0', attempt=1)
        self.assertEqual(len(retries), 3)
        runner.record_attempt_selection(self.study, campaign, retries)
        resumed = runner.selected_plan(self.study, campaign)
        self.assertEqual(len(resumed), 216)
        self.assertEqual(sum(job['attempt'] == 1 for job in resumed), 3)
        self.assertTrue(all(job['method'] == 'ota' for job in resumed if job['attempt'] == 1))
        for job in retries:
            self.assertIn(job, resumed)
        # Selection is declared, not based on a higher metric or completed status.
        self.assertEqual(runner.pending_jobs(retries, self.study), retries)

    def test_load_rejects_unsaved_metric_steps_and_global_model_parameters(self):
        changed = copy.deepcopy(self.study)
        changed['metric']['steps'] = [700000, 800000, 1000000]
        with self.assertRaisesRegex(ValueError, 'retained checkpoint'):
            runner.validate_study(changed)
        changed = copy.deepcopy(self.study)
        changed['common_agent'] = {'batch_size': 256}
        with self.assertRaisesRegex(ValueError, 'global agent overrides'):
            runner.validate_study(changed)

    def test_campaign_lock_precedes_source_freeze_and_training(self):
        campaign, datasets = self.root / 'locked', self.root / 'data'
        datasets.mkdir()
        for environment in self.study['environments']:
            for suffix in ('.npz', '-val.npz'):
                (datasets / (environment + suffix)).write_bytes(b'dataset fixture')
        lock_path = self.root / '.locked.launcher.lock'
        with lock_path.open('a') as held:
            runner.fcntl.flock(held, runner.fcntl.LOCK_EX | runner.fcntl.LOCK_NB)
            with mock.patch.object(runner, 'freeze') as freeze:
                with self.assertRaisesRegex(ValueError, 'Another launcher'):
                    runner.main(['--study', str(ROOT / 'configs/navigation_baselines_v1.json'),
                                 '--run-root', str(campaign), '--dataset-root', str(datasets), '--prepare'])
                freeze.assert_not_called()
        self.assertFalse(campaign.exists())

    def test_retry_failed_only_replaces_one_failed_identity_and_dry_run_never_writes(self):
        campaign = self.root / 'campaign'
        for job in self.jobs[:31]:
            self.complete(job)
        failed = self.jobs[31]
        self.assertEqual((failed['method'], failed['environment'], failed['seed']),
                         ('crl', 'antmaze-medium-navigate-v0', 0))
        directory = Path(failed['run_dir'])
        directory.mkdir(parents=True)
        runner.write_json(directory / 'run.json', dict(status='failed', error='ToDesk occupancy'))
        runner.record_attempt_selection(self.study, campaign, self.jobs)
        jobs, retries = runner.retry_failed_jobs(self.jobs)
        self.assertEqual(len(retries), 1)
        self.assertEqual(len(runner.pending_jobs(jobs, self.study)), 185)
        self.assertEqual([job for job in jobs if job['attempt'] != 0], [jobs[31]])
        self.assertEqual(jobs[31]['attempt'], 1)
        self.assertEqual(jobs[:31], self.jobs[:31])
        self.assertEqual(jobs[32:], self.jobs[32:])
        self.assertEqual(set(jobs[31]), set(failed))  # No ephemeral signature fields.
        before = {str(path.relative_to(campaign)): (path.stat().st_mtime_ns, path.read_bytes())
                  for path in campaign.rglob('*') if path.is_file()}
        output = io.StringIO()
        with mock.patch.object(runner, 'dataset_inventory', return_value={}), \
                mock.patch.object(runner, 'check_gpu_occupancy') as gpu, contextlib.redirect_stdout(output):
            result = runner.main(['--study', str(ROOT / 'configs/navigation_baselines_v1.json'),
                                  '--run-root', str(campaign), '--retry-failed', '--dry-run'])
        self.assertEqual(result, 0)
        gpu.assert_not_called()
        self.assertIn('total=216 completed=31 pending=185', output.getvalue())
        self.assertIn('failed runs selected for retry=1', output.getvalue())
        self.assertEqual(sum('impls/main.py' in line for line in output.getvalue().splitlines()), 185)
        after = {str(path.relative_to(campaign)): (path.stat().st_mtime_ns, path.read_bytes())
                 for path in campaign.rglob('*') if path.is_file()}
        self.assertEqual(before, after)
        self.assertFalse((campaign.parent / '.campaign.launcher.lock').exists())
        # Persisting the selected attempts reconstructs identical job signatures.
        runner.record_attempt_selection(self.study, campaign, jobs)
        self.assertEqual(runner.selected_plan(self.study, campaign), jobs)

    def test_retry_failed_keeps_running_and_completed_attempts_and_avoids_collision(self):
        failed = self.jobs[0]
        path = Path(failed['run_dir'])
        path.mkdir(parents=True)
        runner.write_json(path / 'run.json', dict(status='failed'))
        (path.parent / 'attempt_001').mkdir()
        running = self.jobs[1]
        active = Path(running['run_dir'])
        active.mkdir(parents=True)
        runner.write_json(active / 'run.json', dict(status='running'))
        jobs, records = runner.retry_failed_jobs([failed, running, self.jobs[2]])
        self.assertEqual(jobs[0]['attempt'], 2)
        self.assertEqual(jobs[1:], [running, self.jobs[2]])
        self.assertEqual(len(records), 1)
        with self.assertRaisesRegex(ValueError, 'Existing running attempt'):
            runner.pending_jobs(jobs, self.study)

    def test_allowed_executable_policy_propagates_through_main_probe_and_spawn(self):
        allowed = ('/opt/todesk/bin/ToDesk_Session',)
        campaign = self.root / 'campaign'
        campaign.mkdir()
        source = self.root / 'frozen'
        provenance = dict(git_commit='fixed', code_signature='fixed-sha')
        registry = mock.Mock()
        def dispatch(jobs, gpus, callback, stop, **kwargs):
            self.assertEqual(gpus, ['0'])
            self.assertEqual(kwargs['workers_per_gpu'], 2)
            return callback(jobs[0], '0')
        with mock.patch.object(runner, 'trusted_gpu_executables', return_value=allowed), \
                mock.patch.object(runner, 'dataset_inventory', return_value={}), \
                mock.patch.object(runner, 'freeze', return_value=(source, provenance)), \
                mock.patch.object(runner, 'check_gpu_occupancy') as occupancy, \
                mock.patch.object(runner, 'check_gpus') as probe, \
                mock.patch.object(runner, 'GPUProcessRegistry', return_value=registry) as registry_class, \
                mock.patch.object(runner, 'publish_results'), \
                mock.patch.object(runner, 'runtime_inventory', return_value={}), \
                mock.patch.object(runner, 'run_one', return_value=0) as run_one, \
                mock.patch.object(runner, 'dispatch', side_effect=dispatch), contextlib.redirect_stdout(io.StringIO()):
            result = runner.main(['--study', str(ROOT / 'configs/navigation_baselines_v1.json'),
                                  '--run-root', str(campaign), '--execute',
                                  '--allow-gpu-executable', allowed[0]])
        self.assertEqual(result, 0)
        occupancy.assert_called_once_with(['0'], allowed_executables=allowed)
        probe.assert_called_once_with(['0'], Path('/data/qijunrong/06-RL/offline-rl/data/raw_ogbench'),
                                      source, allowed_executables=allowed)
        registry_class.assert_called_once_with(allowed_executables=allowed)
        operating = run_one.call_args.kwargs['operational_launcher']
        self.assertEqual(operating['path'], str(ROOT / 'scripts/run_baselines.py'))
        self.assertEqual(operating['sha256'], runner.digest(ROOT / 'scripts/run_baselines.py'))
        self.assertEqual(operating['gpu_allow_policy']['allowed_executables'], list(allowed))
        metadata = json.loads((campaign / 'launcher_runtime.json').read_text())
        self.assertEqual(metadata['operational_launcher'], operating)
        self.assertEqual(metadata['study_signature'], runner.signature(self.study))
        with mock.patch.object(runner, 'check_gpu_occupancy', return_value={'0': ('uuid', 'gpu')}) as check, \
                mock.patch.object(runner.subprocess, 'run', return_value=mock.Mock(returncode=0, stdout='ok')):
            runner.check_gpus(['0'], self.root, source, allowed_executables=allowed)
        check.assert_called_once_with(['0'], None, allowed_executables=allowed)
        registry = runner.GPUProcessRegistry(allowed_executables=allowed)
        with mock.patch.object(runner, 'check_gpu_occupancy') as check, \
                mock.patch.object(runner.subprocess, 'Popen', return_value=mock.Mock(pid=123)):
            registry.spawn('0', [runner.sys.executable, '-c', 'pass'])
        check.assert_called_once_with(['0'], {}, owned_processes=registry, allowed_executables=allowed)

    def test_source_freeze_includes_dirty_untracked_files_and_rejects_collision_or_tampering(self):
        repo = self.root / 'repo'
        repo.mkdir()
        def git(*args):
            subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True)
        git('init')
        git('config', 'user.email', 'test@example.invalid')
        git('config', 'user.name', 'Test')
        (repo / 'tracked.py').write_text('ORIGINAL = True\n')
        git('add', 'tracked.py')
        git('commit', '-m', 'fixture')
        (repo / 'tracked.py').write_text('MODIFIED = True\n')
        (repo / 'untracked.py').write_text('NEW = True\n')
        campaign = self.root / 'frozen'
        with mock.patch.object(runner, 'ROOT', repo), mock.patch.object(runner, 'runtime_inventory', return_value={}):
            source, provenance = runner.freeze(campaign, self.study, {'data': 'sha'})
            self.assertEqual(set(provenance['files']), {'tracked.py', 'untracked.py'})
            self.assertEqual((source / 'tracked.py').read_text(), 'MODIFIED = True\n')
            runner.freeze(campaign, self.study, {'data': 'sha'})
            with self.assertRaisesRegex(ValueError, 'different study/data'):
                runner.freeze(campaign, self.study, {'data': 'changed'})
            changed = copy.deepcopy(self.study)
            changed['protocol']['eval_episodes'] = 100
            with self.assertRaisesRegex(ValueError, 'different study/data'):
                runner.freeze(campaign, changed, {'data': 'sha'})
            (source / 'untracked.py').chmod(0o644)
            (source / 'untracked.py').write_text('TAMPERED = True\n')
            with self.assertRaisesRegex(ValueError, 'differs from its recorded file hashes'):
                runner.verify_snapshot(source, provenance)


if __name__ == '__main__':
    unittest.main()
