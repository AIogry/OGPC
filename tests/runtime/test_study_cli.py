"""Typed entry points and compatibility with already registered source snapshots."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from impls.experiments.study import cli
from impls.runtime.artifacts import sha, write
from impls.runtime.queue import Job, worker_invocation


class StudyCLI(unittest.TestCase):
    def test_prepare_without_config_has_no_fallback(self):
        errors = io.StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit) as failure:
            cli(['graph-eval', 'prepare'])
        self.assertEqual(failure.exception.code, 2)
        self.assertIn('prepare requires --config', errors.getvalue())

    def test_execute_reads_and_type_checks_registered_request(self):
        with tempfile.TemporaryDirectory() as temp:
            campaign = Path(temp)
            request = campaign / 'requests/request_0000'
            request.mkdir(parents=True)
            config = request / 'config.json'
            write(config, {'schema_version': 2, 'study_kind': 'stitch_baselines'})
            write(request / 'protocol.json', {'files': {'config.json': sha(config)}})
            write(campaign / 'active_request.json', {'request': str(request)})
            args = ['execute', '--root', str(campaign)]
            with patch('impls.experiments.policy_training.batch.execute_grouped') as execute:
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    cli(['graph-eval', *args])
                execute.assert_not_called()
                cli(['train', *args])
                execute.assert_called_once_with(request)
            write(request / 'status.json', {'status': 'registered'})
            result = io.StringIO()
            with redirect_stdout(result):
                cli(['train', 'status', '--root', str(campaign)])
            self.assertEqual(json.loads(result.getvalue())['status'], 'registered')

    def test_dispatch_uses_the_cli_version_in_the_frozen_source(self):
        job = Job(('train', 'point', 'gcbc', '2'))
        for workflow in ('study', 'baseline-study'):
            with self.subTest(workflow=workflow), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                source = root / 'source'
                config = {'worker_command': workflow, 'study_kind': 'stitch_baselines'}
                old = worker_invocation(root, source, job, config)
                self.assertEqual(old[4:6], ['baseline-study', 'worker'])
                self.assertEqual(tuple(json.loads(old[-1])), job.args)
                marker = source / 'impls/experiments/study.py'
                marker.parent.mkdir(parents=True)
                marker.touch()
                new = worker_invocation(root, source, job, config)
                self.assertEqual(new[4:7], ['study', 'train', 'worker'])
                self.assertEqual(old[3], new[3])
                self.assertEqual(tuple(json.loads(new[-1])), job.args)

    def test_training_signature_uses_the_layout_of_the_frozen_source(self):
        from impls.experiments.policy_training.batch import training_entry_path, training_execution_signature

        shared = ('scripts/ogpc.py', 'impls/evaluation/native_policy.py',
                  'impls/runtime/queue.py', 'impls/experiments/study.py')
        layouts = (
            ('baseline_trainer.py', 'baseline_training.py', 'baseline_campaign.py'),
            ('policy_training/train_one.py', 'policy_training/batch.py', 'policy_training/audit.py'),
        )
        for layout in layouts:
            with self.subTest(layout=layout[0]), tempfile.TemporaryDirectory() as temp:
                source = Path(temp)
                training = tuple('impls/experiments/'+name for name in layout)
                for name in (*shared, *training):
                    path = source/name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(name.encode())
                expected = {str(Path(name)): sha(source/name) for name in (*shared, *training)}
                digest = hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
                self.assertEqual(training_entry_path(source), source/training[0])
                self.assertEqual(training_execution_signature(source), digest)

    def test_graph_preflight_uses_the_newly_registered_request(self):
        path = Path(__file__).resolve().parents[2] / 'configs/graph_evaluation/graph_evaluation.json'
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            request = root / 'requests/request_0007'
            with patch('impls.experiments.graph_eval.register_graph', return_value=request) as register:
                with patch('impls.experiments.graph_eval.graph_main') as graph:
                    cli(['graph-eval', 'preflight', '--config', str(path), '--root', str(root)])
                    self.assertEqual(register.call_args.args[0], root)
                    graph.assert_called_once_with('preflight', request)
