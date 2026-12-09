"""Local source resolution for original records and portable baseline workers."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from impls.runtime import artifacts as support

PROJECT = Path(__file__).resolve().parents[2]


class LocalBaselineSources(unittest.TestCase):
    def test_all_registered_historical_files_have_local_witnesses(self):
        history = PROJECT / 'vendor/diagnostics/history'
        index = json.loads((history / 'index.json').read_text())
        for name, digest in index['snapshots'].items():
            manifest = history / 'manifests' / (name + '.json')
            self.assertEqual(hashlib.sha256(manifest.read_bytes()).hexdigest(), digest)
            for relative, expected in json.loads(manifest.read_text()).items():
                local = support.source_witness('/unavailable/historical/source', relative, expected)
                self.assertTrue(local.is_relative_to(PROJECT))
        with self.assertRaises(ValueError):
            support.source_witness('/unavailable', '../impls/main.py', '0' * 64)

    def test_predecessor_relocation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ', OGPC_BASELINE_ARTIFACTS=tmp):
            reference = 'impls/exp/baseline/unavailable-test-run'
            self.assertEqual(support.baseline_artifact(reference), Path(tmp) / 'unavailable-test-run')
            old = Path('/home/eai/Research/CoGHP') / reference
            self.assertEqual(support.baseline_artifact(old), Path(tmp) / 'unavailable-test-run')

    def test_foreign_cached_diagnostic_is_rejected(self):
        module = types.ModuleType('diagnostics.adapter')
        module.__file__ = '/old/source/diagnostics/adapter.py'
        with patch.dict(sys.modules, {'diagnostics.adapter': module}), self.assertRaises(RuntimeError):
            support.use_local_diagnostics()

    def test_plan_review_resolves_historical_input_and_never_reserves_output(self):
        from impls.experiments import review_plan

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            checkout, history = work / 'repo', work / 'history'
            study = checkout / 'docs/plans/study.md'
            study.parent.mkdir(parents=True)
            record = history / 'fixture/inventory.json'
            record.parent.mkdir(parents=True)
            record.write_text('{}')
            study.write_text('[reference](../../impls/exp/baseline/fixture/inventory.json)\n'
                             '`[inline-code](missing)`\n```sh\n[note](missing)\n```\n')
            output = checkout / 'impls/exp/new'
            expected = hashlib.sha256(record.read_bytes()).hexdigest()
            args = ['docs/plans/study.md', '--output', 'impls/exp/new',
                    '--reference', str(study), '--expect-sha256', str(record), expected, '--json']

            def run(opts):
                buffer = io.StringIO()
                with contextlib.redirect_stdout(buffer):
                    status = review_plan.main(opts)
                result = json.loads(buffer.getvalue())
                self.assertEqual(status, 0 if result['passed'] else 1)
                return result

            with patch.object(review_plan, 'ROOT', checkout), patch.object(support, 'worker_source', return_value=checkout), \
                    patch.dict('os.environ', OGPC_BASELINE_ARTIFACTS=str(history)):
                first = run(args)
                self.assertTrue(first['passed'], first)
                links = [item['path'] for item in first['checks'] if item['check'] == 'link']
                self.assertEqual(links, [str(record)])
                self.assertFalse(output.parent.exists())
                self.assertFalse(run(args + ['--input', 'missing'])['passed'])
                self.assertFalse(run(args + ['--expect-sha256', str(record), '0' * 64])['passed'])
                output.mkdir(parents=True)
                self.assertFalse(run(args)['passed'])
                output.rmdir()
                output.symlink_to(history, target_is_directory=True)
                self.assertFalse(run(args)['passed'])
                self.assertFalse(run(args + ['--output-base', str(history), '--output', str(history/'future')])['passed'])
                self.assertFalse((history/'future').exists())

    def test_launcher_uses_selected_round_outside_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            for number in (1, 2, 3):
                subprocess.run([sys.executable, PROJECT / 'scripts/legacy/navigation/early_diagnostics.py', str(number),
                                'cli', '--help'], check=True, cwd=tmp, stdout=subprocess.DEVNULL)


if __name__ == '__main__':
    unittest.main()
