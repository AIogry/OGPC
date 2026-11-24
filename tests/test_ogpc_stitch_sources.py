"""Check that a historical teacher command and record resolve to local code."""
from pathlib import Path
import os
import sys
import tempfile
import unittest

from impls.experiments.stitch_action import teacher_invocation
from impls.utils.baseline_support import write
from impls.utils.ogpc_sources import local_teacher_source, ogpc_root


class StitchSourceTests(unittest.TestCase):
    def test_training_uses_local_main_and_pythonpath(self):
        historical = Path('/absent/exp/baseline/navigation_v1_20261030_s012/source')
        local = local_teacher_source(historical)
        self.assertTrue(local.is_relative_to(ogpc_root()))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ref = {'source': str(historical), 'artifacts': str(root/'artifacts'),
                   'env': 'pointmaze-giant-navigate-v0'}
            write(root / 'run.json', {
                'command': ['/old/python', '-u', str(historical/'impls/main.py'),
                            '--env_name=' + ref['env'], '--run_dir=/old/run', '--seed=0'],
                'runtime_environment': {'PYTHONPATH': str(historical)}
            })
            command, cwd, env = teacher_invocation(ref, {'dataset':'pointmaze-giant-stitch-v0'}, root)
        self.assertEqual(command[:3], [sys.executable, '-u', str(local/'impls/main.py')])
        self.assertEqual(cwd, local/'impls')
        self.assertEqual(env['PYTHONPATH'].split(os.pathsep), [str(local), str(local/'impls')])
        self.assertEqual(command[3:], ['--env_name=pointmaze-giant-stitch-v0', '--run_dir='+str(root/'artifacts'), '--seed=0'])
