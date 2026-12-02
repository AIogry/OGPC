"""Admission checks must not turn dual runs into permission for unrelated GPUs/jobs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock,patch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'impls'),str(ROOT/'scripts')]
from impls.runtime.execution import gpu_inventory,gpu_lock,process_identity,valid_process
from impls.legacy.experiments.parallel import child_status


class RuntimeTests(unittest.TestCase):
    inventory='0, GPU-other, Other GPU, 4000, 24000\n1, GPU-target, Test GPU, 5500, 24000\n'

    def test_owned_sibling_allowed_but_unknown_or_reused_pid_rejected(self):
        apps='GPU-other, 999, other, 4000 MiB\nGPU-target, 123, worker, 5500 MiB\n'
        with patch('impls.runtime.execution.subprocess.check_output',side_effect=[self.inventory,apps]), \
             patch('impls.runtime.execution.valid_process',return_value=True):
            result=gpu_inventory(1,[{'pid':123}],min_free_mib=7000)
            self.assertEqual(result['uuid'],'GPU-target')
        for allowed,valid in [([],True),([{'pid':123}],False)]:
            with patch('impls.runtime.execution.subprocess.check_output',side_effect=[self.inventory,apps]), \
                 patch('impls.runtime.execution.valid_process',return_value=valid):
                with self.assertRaisesRegex(RuntimeError,'unowned'):gpu_inventory(1,allowed)

    def test_unexplained_memory_and_low_headroom_rejected(self):
        with patch('impls.runtime.execution.subprocess.check_output',side_effect=[self.inventory,'']):
            with self.assertRaisesRegex(RuntimeError,'unowned'):gpu_inventory(1)
        apps='GPU-target, 123, worker, 5500 MiB\n'
        with patch('impls.runtime.execution.subprocess.check_output',side_effect=[self.inventory,apps]), \
             patch('impls.runtime.execution.valid_process',return_value=True):
            with self.assertRaisesRegex(RuntimeError,'headroom'):gpu_inventory(1,[{'pid':123}],19000)

    def test_live_identity_requires_exact_start_and_run_command(self):
        with tempfile.TemporaryDirectory() as directory:
            script=Path(directory)/'worker.py';script.write_text('import time\ntime.sleep(30)\n')
            process=subprocess.Popen([sys.executable,str(script),'--frozen','--run-root',directory])
            try:
                identity=process_identity(process.pid,script,directory)
                self.assertTrue(valid_process(identity))
                self.assertFalse(valid_process(identity|{'start_ticks':identity['start_ticks']+1}))
                self.assertFalse(valid_process(identity|{'run_root':directory+'/wrong'}))
            finally:process.terminate();process.wait()

    def test_second_launcher_cannot_take_same_lock(self):
        uuid=f'unit-test-{os.getpid()}'
        try:
            with gpu_lock(uuid):
                with self.assertRaisesRegex(RuntimeError,'Another CoGHP'):
                    with gpu_lock(uuid):pass
            with gpu_lock(uuid):pass
        finally:(Path('/tmp')/f'coghp-{uuid}.lock').unlink()

    def test_worker_exit_overrides_stale_training_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'run.json').write_text(json.dumps({'status':'training','last_step':17}))
            process=Mock();process.poll.return_value=-9
            status=child_status(process,root)
            self.assertEqual(status['status'],'failed');self.assertEqual(status['worker_exit_code'],-9)
            self.assertEqual(status['last_step'],17)
            process.poll.return_value=0
            self.assertEqual(child_status(process,root)['status'],'failed')
            (root/'run.json').write_text(json.dumps({'status':'completed','last_step':20}))
            self.assertEqual(child_status(process,root)['status'],'completed')


if __name__=='__main__':unittest.main()
