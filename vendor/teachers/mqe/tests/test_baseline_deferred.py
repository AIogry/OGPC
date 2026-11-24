"""One-shot gate tests: synthetic files only, never spawn an experiment."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


runner = module('deferred_test_runner', ROOT / 'scripts/run_baselines.py')
gate = module('baseline_deferred', ROOT / 'scripts/launch_baselines_after.py')


class DeferredBaselineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.after, self.target = self.directory / 'old', self.directory / 'mqe'
        self.after.mkdir()
        self.target.mkdir()
        self.old_study = runner.load_study(ROOT / 'configs/navigation_baselines_v1.json')
        self.new_study = runner.load_study(ROOT / 'configs/navigation_mqe_v1.json')
        self.datasets = self.directory / 'datasets'
        self.datasets.mkdir()
        for environment in self.old_study['environments']:
            for suffix in ('.npz', '-val.npz'):
                (self.datasets / (environment + suffix)).write_bytes(b'fixture dataset')
        self.data = runner.dataset_inventory(self.old_study, self.datasets, hash_files=True)
        self.old_manifest = self.manifest(self.after, self.old_study)
        self.new_study['dependency'] = dict(
            campaign=str(self.after), manifest_sha256=runner.digest(self.after / 'campaign.json'),
            source_signature=self.old_manifest['source']['code_signature'], expected_runs=216, require_success=True)
        self.new_manifest = self.manifest(self.target, self.new_study)
        self.jobs = runner.selected_plan(self.old_study, self.after)
        for job in self.jobs:
            self.write_run(job)
        runner.write_json(self.after / 'launcher_runtime.json', dict(
            status='completed', returncode=0, finished_at='2026-11-11T00:00:00+00:00'))
        (self.directory / '.old.launcher.lock').touch()
        self.allowed = gate.DEFAULT_ALLOWED_EXECUTABLES
        self.trusted = self.enter(mock.patch.object(runner, 'trusted_gpu_executables', return_value=self.allowed))
        self.gpu = self.enter(mock.patch.object(runner, 'check_gpu_occupancy', return_value={'0': ('uuid', 'gpu')}))
        self.exited = self.enter(mock.patch.object(runner, 'process_has_exited', return_value=False))
        self.validation = self.enter(mock.patch.object(runner, 'validate_completed', return_value={'mean': 0.3}))
        self.popen = self.enter(mock.patch.object(gate.subprocess, 'Popen', return_value=mock.Mock(pid=12345)))

    def enter(self, patch):
        value = patch.start()
        self.addCleanup(patch.stop)
        return value

    def manifest(self, root, study):
        source = root / 'source'
        (source / 'scripts').mkdir(parents=True)
        (source / 'scripts/run_baselines.py').write_text('# frozen launcher fixture\n')
        files = {'scripts/run_baselines.py': runner.digest(source / 'scripts/run_baselines.py')}
        manifest = dict(study=study, study_signature=runner.signature(study), source_dir=str(source),
                        source=dict(files=files, code_signature=runner.signature(files), git_commit='fixed'),
                        datasets=self.data)
        runner.write_json(root / 'campaign.json', manifest)
        return manifest

    def write_run(self, job, status='completed'):
        directory = Path(job['run_dir'])
        (directory / 'artifacts').mkdir(parents=True, exist_ok=True)
        runner.write_json(directory / 'run.json', dict(
            status=status, returncode=0, source_signature=self.old_manifest['source']['code_signature'],
            git_commit='fixed', study_signature=runner.signature(self.old_study),
            job_signature=runner.signature(job), source_dir=self.old_manifest['source_dir']))
        runner.write_json(directory / 'artifacts/flags.json', dict(dataset_dir=str(self.datasets)))

    def launch(self, execute=True):
        return gate.launch_once(runner, self.after, self.target, ['0'], 2, execute=execute)

    def unchanged_target(self):
        self.assertFalse((self.target / 'deferred_launch_intent.json').exists())
        self.assertFalse((self.target / 'launcher_process.json').exists())
        self.assertFalse((self.target / 'launcher.log').exists())
        self.assertFalse((self.target / 'runs').exists())
        self.popen.assert_not_called()

    def test_pending_is_cheap_and_does_not_hash_checkpoints_or_launch(self):
        (Path(self.jobs[-1]['run_dir']) / 'run.json').unlink()
        runner.write_json(self.after / 'launcher_runtime.json', dict(launcher_pid=77))
        with mock.patch.object(runner, 'verify_snapshot') as source, \
                mock.patch.object(runner, 'dataset_inventory') as data:
            result = self.launch()
        self.assertEqual(result['status'], 'waiting')
        self.assertEqual(result['counts'], {'completed': 215, 'pending': 1})
        self.validation.assert_not_called()
        source.assert_not_called()
        data.assert_not_called()
        self.gpu.assert_not_called()
        self.unchanged_target()

    def test_selected_successful_retry_replaces_old_failure(self):
        original = self.jobs[31]
        self.write_run(original, 'failed')
        retry = dict(original, attempt=1, run_dir=str(Path(original['run_dir']).parent / 'attempt_001'))
        self.write_run(retry)
        runner.record_attempt_selection(self.old_study, self.after, [retry])
        result = self.launch()
        self.assertEqual(result['status'], 'started')
        checked = [call.args[0] for call in self.validation.call_args_list]
        self.assertIn(retry, checked)
        self.assertNotIn(original, checked)
        self.assertEqual(len(checked), 216)

    def test_predecessor_failure_or_stopped_launcher_never_starts(self):
        self.write_run(self.jobs[-1], 'failed')
        with self.assertRaisesRegex(ValueError, 'Dependency needs attention'):
            self.launch()
        self.write_run(self.jobs[-1])
        runner.write_json(self.after / 'launcher_runtime.json', dict(status='stopped', returncode=1, finished_at='done'))
        with self.assertRaisesRegex(ValueError, 'launcher failed/stopped'):
            self.launch()
        self.unchanged_target()

    def test_all_completed_still_requires_successful_finished_launcher(self):
        runner.write_json(self.after / 'launcher_runtime.json', dict(launcher_pid=99999999))
        result = self.launch()
        self.assertEqual(result['status'], 'waiting')
        self.assertFalse(result['launcher_finished'])
        self.validation.assert_not_called()
        self.unchanged_target()

    def test_dead_predecessor_without_success_is_attention_not_ready(self):
        runner.write_json(self.after / 'launcher_runtime.json', dict(launcher_pid=99999999))
        self.exited.return_value = True
        with self.assertRaisesRegex(ValueError, 'exited without a successful completion'):
            self.launch()
        self.validation.assert_not_called()
        self.unchanged_target()

    def test_failed_target_health_returns_error_for_scheduler_notifications(self):
        runner.write_json(self.target / 'launcher_runtime.json', dict(status='stopped', returncode=1))
        with mock.patch.object(gate, 'load_runner', return_value=runner), contextlib.redirect_stdout(io.StringIO()):
            result = gate.main(['--after', str(self.after), '--run-root', str(self.target), '--execute'])
        self.assertEqual(result, 2)
        status = gate.read(self.target / 'deferred_gate_status.json')
        self.assertEqual(status['status'], 'already_launched')
        self.assertEqual(status['health'], 'needs_attention')
        self.unchanged_target()

    def test_dependency_manifest_source_and_path_are_pinned(self):
        original = copy.deepcopy(self.new_manifest)
        for key, value in [('campaign', str(self.directory / 'wrong')), ('manifest_sha256', 'wrong'),
                           ('source_signature', 'wrong'), ('expected_runs', 215), ('require_success', False)]:
            changed = copy.deepcopy(original)
            changed['study']['dependency'][key] = value
            changed['study_signature'] = runner.signature(changed['study'])
            runner.write_json(self.target / 'campaign.json', changed)
            with self.assertRaises(ValueError):
                self.launch()
        runner.write_json(self.target / 'campaign.json', original)
        (self.after / 'campaign.json').write_text((self.after / 'campaign.json').read_text() + ' ')
        with self.assertRaisesRegex(ValueError, 'pinned SHA256'):
            self.launch()
        self.unchanged_target()

    def test_wrong_completed_source_or_nonzero_returncode_rejected(self):
        path = Path(self.jobs[0]['run_dir']) / 'run.json'
        initial = gate.read(path)
        for key, value in [('source_signature', 'wrong'), ('returncode', 1), ('study_signature', 'wrong')]:
            runner.write_json(path, dict(initial, **{key: value}))
            with self.assertRaisesRegex(ValueError, 'provenance'):
                self.launch()
        self.unchanged_target()

    def test_missing_checkpoint_or_checksum_mismatch_prevents_intent(self):
        for message in ('Missing checkpoint at 800000', 'Checkpoint checksum mismatch at 900000'):
            self.validation.side_effect = ValueError(message)
            with self.assertRaisesRegex(ValueError, message):
                self.launch()
        self.unchanged_target()

    def test_modified_frozen_source_or_data_rejected(self):
        source = Path(self.old_manifest['source_dir']) / 'scripts/run_baselines.py'
        original = source.read_bytes()
        source.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'snapshot differs'):
            self.launch()
        source.write_bytes(original)
        next(self.datasets.glob('*.npz')).write_bytes(b'mutated dataset')
        with self.assertRaisesRegex(ValueError, 'Dataset identity differs'):
            self.launch()
        self.unchanged_target()

    def test_success_launches_once_with_frozen_runner_and_todesk_policy(self):
        result = self.launch()
        self.assertEqual(result['status'], 'started')
        self.assertEqual(self.popen.call_count, 1)
        command = self.popen.call_args.args[0]
        self.assertIn(str(Path(self.new_manifest['source_dir']) / 'scripts/run_baselines.py'), command)
        self.assertEqual(command[command.index('--gpus') + 1], '0')
        self.assertEqual(command[command.index('--workers-per-gpu') + 1], '2')
        for executable in self.allowed:
            self.assertIn(executable, command)
        self.assertEqual(command.count('--allow-gpu-executable'), 3)
        self.assertTrue((self.target / 'deferred_launch_intent.json').exists())
        self.assertEqual(gate.read(self.target / 'launcher_process.json')['pid'], 12345)
        self.assertEqual(self.launch()['status'], 'already_launched')
        self.assertEqual(self.popen.call_count, 1)
        self.gpu.assert_called_with(['0'], allowed_executables=self.allowed)

    def test_intent_is_durable_before_popen_and_failed_pid_record_is_uncertain(self):
        def spawn(*args, **kwargs):
            self.assertTrue((self.target / 'deferred_launch_intent.json').exists())
            raise OSError('simulated spawn failure')
        self.popen.side_effect = spawn
        with self.assertRaisesRegex(OSError, 'spawn failure'):
            self.launch()
        self.assertEqual(self.launch()['status'], 'uncertain')
        self.assertEqual(self.popen.call_count, 1)

    def test_existing_log_or_runs_prevent_duplicate(self):
        (self.target / 'launcher.log').touch()
        self.assertEqual(self.launch()['status'], 'uncertain')
        (self.target / 'launcher.log').unlink()
        path = self.target / 'runs/mqe/fixture/seed_000/attempt_000/run.json'
        path.parent.mkdir(parents=True)
        runner.write_json(path, dict(status='running'))
        self.assertEqual(self.launch()['status'], 'already_launched')
        self.popen.assert_not_called()

    def test_old_lock_race_is_waiting_and_never_changes_predecessor_lock(self):
        path = self.directory / '.old.launcher.lock'
        before = path.stat().st_mtime_ns
        with path.open('r') as held:
            gate.fcntl.flock(held, gate.fcntl.LOCK_EX | gate.fcntl.LOCK_NB)
            self.assertEqual(self.launch()['status'], 'waiting_predecessor_lock')
        self.assertEqual(path.stat().st_mtime_ns, before)
        self.validation.assert_not_called()
        self.unchanged_target()

    def test_gpu_busy_blocks_and_is_rechecked_after_full_validation(self):
        error = ValueError('Selected GPUs already have compute processes: unknown training')
        self.gpu.side_effect = error
        self.assertEqual(self.launch()['status'], 'waiting_gpu')
        self.validation.assert_not_called()
        self.gpu.side_effect = [{'0': ('uuid', 'gpu')}, error]
        self.assertEqual(self.launch()['status'], 'waiting_gpu')
        self.assertEqual(self.validation.call_count, 216)
        self.unchanged_target()

    def test_dry_ready_is_read_only_and_same_campaign_is_rejected(self):
        before = {str(path): path.read_bytes() for path in self.target.rglob('*') if path.is_file()}
        self.assertEqual(self.launch(execute=False)['status'], 'ready')
        after = {str(path): path.read_bytes() for path in self.target.rglob('*') if path.is_file()}
        self.assertEqual(before, after)
        with self.assertRaisesRegex(ValueError, 'different campaigns'):
            gate.launch_once(runner, self.after, self.after, ['0'], 2, execute=True)
        with self.assertRaisesRegex(ValueError, 'GPU 0'):
            gate.launch_once(runner, self.after, self.target, ['1'], 2, execute=True)
        self.unchanged_target()

    def test_execute_waiting_writes_only_gate_status_and_gate_lock(self):
        self.write_run(self.jobs[-1], 'running')
        runner.write_json(self.after / 'launcher_runtime.json', dict(launcher_pid=77))
        with mock.patch.object(gate, 'load_runner', return_value=runner), contextlib.redirect_stdout(io.StringIO()):
            result = gate.main(['--after', str(self.after), '--run-root', str(self.target), '--execute'])
        self.assertEqual(result, 0)
        self.assertEqual(gate.read(self.target / 'deferred_gate_status.json')['status'], 'waiting')
        self.assertTrue((self.target / '.deferred-launch.lock').exists())
        self.unchanged_target()

    def test_gate_lock_prevents_two_simultaneous_launches(self):
        with (self.target / '.deferred-launch.lock').open('a') as held:
            gate.fcntl.flock(held, gate.fcntl.LOCK_EX | gate.fcntl.LOCK_NB)
            output = io.StringIO()
            with mock.patch.object(gate, 'load_runner', return_value=runner), contextlib.redirect_stdout(output):
                result = gate.main(['--after', str(self.after), '--run-root', str(self.target), '--execute'])
        self.assertEqual(result, 0)
        self.assertEqual(json.loads(output.getvalue())['status'], 'gate_busy')
        self.unchanged_target()


if __name__ == '__main__':
    unittest.main()
