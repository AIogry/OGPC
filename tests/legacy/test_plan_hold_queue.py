"""Finite evaluation queue contracts, using a tiny CPU-only fake evaluator."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from scripts.legacy.joint_planner.run_plan_hold_queue import child_environment, load_plan, run_queue, sha256


FAKE_EVALUATOR = r'''
import argparse,hashlib,json,os
from pathlib import Path
import sys,time
p=argparse.ArgumentParser()
for key in ('campaign','artifacts','output','checkpoint','holds','episodes','tasks','geometry','platform'):
 p.add_argument('--'+key,required=True)
a=p.parse_args();art=Path(a.artifacts);out=Path(a.output)
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
assert os.environ['PYTHONDONTWRITEBYTECODE']=='1' and a.platform=='cpu'
if (art/'delay').exists():time.sleep(float((art/'delay').read_text()))
if (art/'fail').exists():sys.exit(7)
def h(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,x):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(x,sort_keys=True,indent=2)+'\n')
flags=json.loads((art/'flags.json').read_text());repro=json.loads((art/'reproducibility.json').read_text())
campaign=json.loads((Path(a.campaign)/'campaign.json').read_text())
holds=list(map(int,a.holds.split(',')));tasks=list(map(int,a.tasks.split(',')));eps=int(a.episodes)
helper=Path(__file__).resolve().parents[1]/'impls/legacy/utils/junction_behavior.py'
protocol=dict(protocol='frozen-latent-command-hold-v2',campaign=str(Path(a.campaign).resolve()),artifacts=str(art.resolve()),checkpoint_step=int(a.checkpoint),checkpoint_sha256=h(art/f'params_{a.checkpoint}.pkl'),flags_sha256=h(art/'flags.json'),metadata_sha256=h(art/'checkpoint_metadata.json'),source_signature=campaign['source']['code_signature'],evaluator_sha256=h(__file__),behavior_helper_sha256=h(helper),geometry_sha256=h(a.geometry),holds=holds,tasks=tasks,episodes=eps,execution_modes=['native','cached'],backend='cpu',env_name=flags['env_name'],config=flags['agent'],eval_seed=repro['eval_seed'],eval_temperature=flags['eval_temperature'],eval_gaussian=flags.get('eval_gaussian'),max_steps=None)
write(out/'protocol.json',protocol);ph=h(out/'protocol.json');results=[]
for mode,hold in [('native',1)]+[('cached',v) for v in holds]:
 arm='native' if mode=='native' else f'cached_hold_{hold:03d}'
 for task in tasks:
  for ep in range(eps):
   dest=out/arm/f'task_{task:02d}'/f'episode_{ep:04d}';dest.mkdir(parents=True)
   (dest/'trajectory.npz').write_bytes(b'numeric-trajectory-fixture')
   write(dest/'episode.json',dict(complete=True,protocol_sha256=ph,execution_mode=mode,hold_steps=hold,task_id=task,episode_index=ep,evaluation_budget_censored=False,trajectory_sha256=h(dest/'trajectory.npz'),success=True))
  results.append(dict(execution_mode=mode,hold_steps=hold,task_id=task,episodes=eps,successes=eps,success_rate=1.0))
write(out/'summary.json',dict(complete=True,checkpoint_unchanged=True,protocol_sha256=ph,results=results,native_vs_cached1=[dict(task_id=t,episode_index=e) for t in tasks for e in range(eps)]))
'''


class PlanHoldQueueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / 'output'
        self.plan = self.base / 'plan.json'
        self.campaign = self.base / 'campaign'
        self.source = self.campaign / 'source'
        self.source.mkdir(parents=True)
        (self.source / 'fixture.py').write_text('# frozen policy fixture\n')
        self.write(self.campaign / 'campaign.json', dict(source_dir=str(self.source), source=dict(
            code_signature='fixed-signature', files={'fixture.py': sha256(self.source / 'fixture.py')})))
        self.evaluator = self.base / 'evaluate_plan_hold.py'
        self.evaluator.write_text(FAKE_EVALUATOR)
        self.helper = self.base / 'junction_behavior.py'
        self.helper.write_text('# passive fixture helper\n')
        self.jobs = []

    @staticmethod
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def job(self, name, *, fail=False, delay=None):
        artifacts = self.base / name
        artifacts.mkdir()
        for filename, contents in {
            'flags.json': dict(env_name='test-env', agent={'config': 1}, eval_temperature=0, eval_gaussian=None),
            'checkpoint_metadata.json': {'fixture': True},
            'reproducibility.json': {'eval_seed': 91},
            'junction_geometry.json': {'fixture': True},
        }.items():
            self.write(artifacts / filename, contents)
        (artifacts / 'params_1000000.pkl').write_bytes(b'frozen-checkpoint')
        if fail:
            (artifacts / 'fail').touch()
        if delay is not None:
            (artifacts / 'delay').write_text(str(delay))
        job = dict(job_id=name, campaign=str(self.campaign), artifacts=str(artifacts),
                   checkpoint=1000000, holds=[1, 5], episodes=1, tasks=[1])
        self.jobs.append(job)
        self.write(self.plan, {'jobs': self.jobs})
        return job

    def run_queue(self, **kwargs):
        return run_queue(self.plan, self.root, evaluator_source=self.evaluator,
                         behavior_source=self.helper, python=sys.executable,
                         handle_signals=False, **kwargs)

    def record(self, job_id):
        return json.loads((self.root / 'queue/job_records' / f'{job_id}.json').read_text())

    def test_dry_run_is_read_only_and_cpu_env_strips_gpu_options(self):
        self.job('first')
        result = self.run_queue()
        self.assertEqual(result['status'], 'ready')
        self.assertFalse(self.root.exists())
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '1', 'JAX_PLATFORMS': 'cuda',
                                     'MUJOCO_EGL_DEVICE_ID': '1', 'PYTHONPATH': '/mutating/code'}):
            env = child_environment()
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '')
        self.assertEqual(env['JAX_PLATFORMS'], 'cpu')
        self.assertEqual(env['PYTHONDONTWRITEBYTECODE'], '1')
        self.assertNotIn('MUJOCO_EGL_DEVICE_ID', env)
        self.assertNotIn('PYTHONPATH', env)

    def test_exact_completed_jobs_skip_without_new_processes(self):
        self.job('first')
        result = self.run_queue(execute=True)
        self.assertEqual(result['status'], 'completed')
        record = self.record('first')
        self.assertEqual(record['validation']['verified_episodes'], 3)
        self.assertEqual(record['returncode'], 0)
        self.assertTrue((self.root / 'jobs/first/evaluation/protocol.json').exists())
        self.assertFalse((self.root / 'jobs/first/protocol.json').exists())
        with patch('scripts.legacy.joint_planner.run_plan_hold_queue.subprocess.Popen', side_effect=AssertionError('duplicate launch')):
            self.assertEqual(self.run_queue(execute=True)['status'], 'already_completed')

    def test_working_evaluator_changes_do_not_change_frozen_queue(self):
        self.job('first')
        self.run_queue(execute=True)
        frozen = self.root / 'evaluator_source/scripts/evaluate_plan_hold.py'
        old_hash = sha256(frozen)
        self.evaluator.write_text('raise RuntimeError("mutating working tree")\n')
        self.helper.write_text('# changed working helper\n')
        self.assertEqual(self.run_queue(execute=True)['status'], 'already_completed')
        self.assertEqual(sha256(frozen), old_hash)
        frozen.chmod(0o644)
        frozen.write_text('# corrupted frozen script\n')
        with self.assertRaisesRegex(ValueError, 'Frozen evaluator'):
            self.run_queue(execute=True)

    def test_changed_input_and_corrupt_episode_cannot_be_skipped(self):
        job = self.job('first')
        self.run_queue(execute=True)
        checkpoint = Path(job['artifacts']) / 'params_1000000.pkl'
        checkpoint.write_bytes(b'changed-checkpoint')
        with self.assertRaisesRegex(ValueError, 'Pinned evaluation input changed'):
            self.run_queue(execute=True)
        checkpoint.write_bytes(b'frozen-checkpoint')
        trajectory = self.root / 'jobs/first/evaluation/native/task_01/episode_0000/trajectory.npz'
        trajectory.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'Corrupt episode'):
            self.run_queue(execute=True)

    def test_failure_stops_dispatch_but_retains_running_sibling(self):
        self.job('fails', fail=True, delay=0.15)
        self.job('finishes', delay=0.4)
        self.job('never_started')
        result = self.run_queue(execute=True, workers=2)
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(self.record('fails')['status'], 'failed')
        self.assertEqual(self.record('finishes')['status'], 'completed')
        self.assertFalse((self.root / 'jobs/never_started').exists())
        with self.assertRaisesRegex(ValueError, 'no automatic retry'):
            self.run_queue(execute=True)

    def test_interruption_terminates_only_owned_children(self):
        self.job('long', delay=5)
        self.job('never_started')
        stop = threading.Event()
        unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)'], start_new_session=True)
        try:
            timer = threading.Timer(0.2, stop.set)
            timer.start()
            result = self.run_queue(execute=True, workers=1, stop=stop)
            timer.join()
            self.assertEqual(result['status'], 'interrupted')
            self.assertEqual(self.record('long')['status'], 'interrupted')
            self.assertIsNone(unrelated.poll())
            self.assertFalse((self.root / 'jobs/never_started').exists())
        finally:
            unrelated.terminate()
            unrelated.wait()

    def test_queue_lock_rejects_duplicate_invocation(self):
        self.job('first')
        self.root.mkdir()
        with (self.root / '.queue.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(ValueError, 'already running'):
                self.run_queue(execute=True)
        self.assertFalse((self.root / 'queue/manifest.json').exists())

    def test_plan_changes_and_unowned_output_are_not_overwritten(self):
        self.job('first')
        self.run_queue(execute=True)
        before = (self.root / 'queue/manifest.json').read_bytes()
        self.jobs[0]['holds'] = [1, 10]
        self.write(self.plan, {'jobs': self.jobs})
        with self.assertRaisesRegex(ValueError, 'immutable plan'):
            self.run_queue(execute=True)
        self.assertEqual((self.root / 'queue/manifest.json').read_bytes(), before)

        other = self.base / 'unowned'
        other.mkdir()
        (other / 'existing-results.txt').write_text('keep me')
        with self.assertRaisesRegex(ValueError, 'without a queue manifest'):
            run_queue(self.plan, other, execute=True, evaluator_source=self.evaluator,
                      behavior_source=self.helper, handle_signals=False)
        self.assertEqual((other / 'existing-results.txt').read_text(), 'keep me')

    def test_plan_requires_control_unique_ids_and_finite_jobs(self):
        self.job('first')
        self.jobs[0]['holds'] = [5, 10]
        self.write(self.plan, self.jobs)
        with self.assertRaisesRegex(ValueError, 'hold=1'):
            load_plan(self.plan)
        self.jobs[0]['holds'] = [1]
        self.write(self.plan, self.jobs * 2)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            load_plan(self.plan)


if __name__ == '__main__':
    unittest.main()
