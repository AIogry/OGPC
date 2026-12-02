"""Configuration and cross-submission seed identity through maintained interfaces."""
import tempfile
from pathlib import Path
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from impls.runtime.configuration import resolve
from impls.runtime import groups
from impls.runtime.artifacts import read, write, sha
from impls.runtime.queue import Job, _completed, _fixed_gpu_slots


class ExperimentGroups(unittest.TestCase):
    def test_failed_registration_preserves_active_request_and_can_be_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with groups.submission(root) as first:
                write(first/'config.json',dict(schema_version=2))
                write(first/'protocol.json',dict(files={'config.json':sha(first/'config.json')}))
                write(first/'tasks.json',dict(tasks=[]))
                write(first/'status.json',dict(status='registered'))
            with self.assertRaisesRegex(RuntimeError,'fixture input failure'):
                with groups.submission(root) as failed:
                    raise RuntimeError('fixture input failure')
            self.assertEqual(read(root/'active_request.json')['request'],str(first))
            self.assertEqual(read(failed/'status.json')['status'],'registration_failed')
            with self.assertRaisesRegex(ValueError,'Incomplete request registration'):
                groups.registered_request(failed)
            with groups.submission(root) as retry:
                write(retry/'config.json',dict(schema_version=2))
                write(retry/'protocol.json',dict(files={'config.json':sha(retry/'config.json')}))
                write(retry/'tasks.json',dict(tasks=[]))
                write(retry/'status.json',dict(status='registered'))
            self.assertEqual(retry.name,'request_0002')
            self.assertEqual(read(root/'active_request.json')['request'],str(retry))
            groups.campaign_index(root)
            self.assertEqual(len(read(root/'groups.json')['incomplete_registrations']),1)

    def test_historical_run_cannot_become_a_new_campaign(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            groups.ensure_campaign_root(root)
            write(root/'protocol.json',dict(schema_version=1))
            with self.assertRaisesRegex(ValueError,'immutable run'):
                groups.ensure_campaign_root(root)
    def test_concurrent_registrations_keep_every_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            science=dict(kind='baseline_training',body='ant',method='hiql',training=dict(train_steps=10))
            with ThreadPoolExecutor(max_workers=3) as pool:
                results=list(pool.map(lambda seed:groups.register(tmp,science,[seed],request=str(seed)),range(3)))
            self.assertEqual(len({row['path'] for row in results}),1)
            tasks=read(Path(results[0]['path'])/'tasks.json')
            self.assertEqual(tasks['seeds'],[0,1,2])
            self.assertEqual(set(tasks['requests']),{'0','1','2'})
    def configuration(self):
        return dict(schema_version=2,study_kind='stitch_baselines',training_only=True,
                    run_root='runs',design='plan.md',raw_directory='data',training_parent='parent',
                    bodies=['ant'],methods=['hiql'],seeds=[1],physical_gpus=[1],processes_per_gpu=2)

    def test_unknown_and_invalid_values_fail_before_inputs_are_opened(self):
        config = self.configuration()
        for fields in [dict(seed=[1]),dict(seeds=[True]),dict(seeds=[1,1]),dict(processes_per_gpu=0),
                       dict(training_overrides={'seed':2}),dict(methods=['missing']),dict(rollout_batch_size=8),
                       dict(training_only='yes'),dict(training_overrides={'fixed_validation_batch':'false'})]:
            with self.subTest(fields=fields), self.assertRaises((ValueError,TypeError)):
                resolve({**config,**fields})
        result = resolve(config)
        self.assertEqual(result['physical_gpus'],[1])
        self.assertEqual(result['processes_per_gpu'],2)
        result=resolve({**config,'seeds':[1],'preflight_cases':[dict(body='ant',method='hiql',seed=2)]})
        self.assertEqual(result['seeds'],[1])

    def test_separate_submissions_add_seeds_to_one_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            scientific = dict(body='ant',method='hiql',training=dict(train_steps=1000))
            a = groups.register(tmp,scientific,[0],request='first')
            b = groups.register(tmp,scientific,[1,2],request='second')
            self.assertEqual(a,b)
            self.assertEqual(read(Path(a['path'])/'tasks.json')['seeds'],[0,1,2])
            c = groups.register(tmp,{**scientific,'training':dict(train_steps=2000)},[1],request='third')
            self.assertNotEqual(a['path'],c['path'])
            self.assertEqual(groups.verify(a),scientific)

    def test_changed_group_and_broken_result_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            group = groups.register(tmp,dict(body='point',method='crl'),[0],request='one')
            root = Path(group['path'])
            weight = root/'seed_000/weights';weight.write_bytes(b'weight')
            groups.publish_result(root/'seed_000',dict(checkpoint=str(weight),updates=10),[weight])
            self.assertEqual(groups.summarize(root)['completed'],1)
            weight.write_bytes(b'broken')
            self.assertEqual(groups.summarize(root)['seeds'][0]['status'],'invalid')
            write(root/'config.json',dict(scientific=dict(body='ant',method='crl')))
            with self.assertRaises(ValueError):groups.verify(group)

    def test_queue_requires_verified_artifacts_for_new_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);job=Job(('train','ant','hiql','1'))
            target=root/'model';target.write_bytes(b'ok')
            write(root/'workers'/job.name/'completed.json',dict(files={str(target):sha(target)}))
            self.assertTrue(_completed(root,job,dict(schema_version=2)))
            target.unlink()
            self.assertFalse(_completed(root,job,dict(schema_version=2)))

    def test_shared_device_slots_require_device_ownership(self):
        slots=[dict(physical_gpu=1,gpu_uuid='GPU-fixture',slot=i) for i in range(2)]
        cfg=dict(cpu_workers=1,gpu_slots=slots,_device_lock_fds={'GPU-fixture':42})
        with patch('impls.runtime.queue._gpu_devices',return_value=[dict(gpu_uuid='GPU-fixture',physical_gpu=1)]):
            result=_fixed_gpu_slots(cfg,2)
            self.assertEqual([x['physical_gpu'] for x in result.values()],[1,1])
            with self.assertRaises(ValueError):_fixed_gpu_slots({**cfg,'_device_lock_fds':{}},2)

    def test_command_handler_returns_a_success_exit_value(self):
        from impls.experiments.baseline_training import grouped_main
        with patch('impls.experiments.baseline_training.register_grouped',return_value=Path('/unused')):
            self.assertIsNone(grouped_main('prepare',Path('/unused'),config={}))
        with patch('impls.experiments.baseline_training.grouped_request',return_value=(Path('/unused'),{})), \
             patch('impls.experiments.baseline_training.run_grouped',return_value={'status':'completed'}):
            self.assertIsNone(grouped_main('worker',Path('/unused'),job='["train","ant","hiql",1]'))


if __name__ == '__main__':
    unittest.main()
