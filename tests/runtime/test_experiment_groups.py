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
    def test_all_baselines_have_recipes_and_loadable_training_bindings(self):
        from impls.agents import agents,baseline_methods,training_binding
        from impls.data import dataset_type
        from impls.runtime.configuration import BODIES
        from impls.runtime.sources import ogpc_root
        recipes=read(ogpc_root()/'configs/recipes/stitch_baselines.json')['templates']
        # Current nine-method acceptance matrix; future methods may initially support fewer bodies.
        current=('gcbc','gciql','gcivl','hiql','crl','qrl','ota','coghp','mqe')
        self.assertTrue({f'{b}/{m}' for b in BODIES for m in current}<=set(recipes))
        self.assertEqual({k.split('/')[1] for k in recipes},set(baseline_methods()))
        for key,t in recipes.items():
            method=key.split('/')[1];binding=training_binding(method,t['recipe_flags']['agent'])
            cls=agents[method];self.assertEqual(cls.__module__,binding['agent_module'])
            from importlib import import_module
            module=import_module(binding['agent_module'])
            self.assertTrue(callable(getattr(module,'get_config')))
            self.assertEqual(module.get_config()['dataset_class'],binding['dataset_class'])
            for fn in ('create','update','total_loss','sample_actions'):self.assertTrue(callable(getattr(cls,fn)))
            self.assertTrue({'rng','network','config'}<=set(cls.__annotations__))
            self.assertTrue(callable(dataset_type(binding['dataset_class']).sample))

    def test_new_baseline_registration_reaches_configuration_without_a_second_list(self):
        from impls.agents import BASELINES,baseline_methods,training_binding
        from impls.data import SAMPLERS
        with patch.dict(BASELINES,{'future_example':('impls.agents.gcbc','GCBCAgent','GCDataset')}):
            cfg=resolve(dict(self.configuration(),methods=['future_example']))
            self.assertEqual(cfg['methods'],['future_example'])
            self.assertIn('future_example',baseline_methods())
            binding=training_binding('future_example',dict(agent_name='future_example',dataset_class='GCDataset'))
            self.assertEqual(binding['agent_module'],'impls.agents.gcbc')
        with self.assertRaises(ValueError):training_binding('mqe',dict(agent_name='mqe',dataset_class='GCDataset'))
        with patch.dict(SAMPLERS,{k:v for k,v in SAMPLERS.items() if k!='MQEGCDataset'},clear=True):
            with self.assertRaises(ValueError):training_binding('mqe',dict(agent_name='mqe',dataset_class='MQEGCDataset'))

    def test_mqe_sampler_binding_preserves_offsets_and_random_stream(self):
        import copy
        import numpy as np
        from impls.data import dataset_type
        from impls.data.datasets import Dataset
        from impls.runtime.sources import ogpc_root
        cfg=read(ogpc_root()/'configs/recipes/stitch_baselines.json')['templates']['point/mqe']['recipe_flags']['agent']
        obs=np.arange(24,dtype=np.float32).reshape(12,2);term=np.array([0,0,0,0,0,1]*2)
        data=Dataset.create(seed=7,observations=obs,actions=np.zeros_like(obs),next_observations=np.roll(obs,-1,axis=0),terminals=term,valids=1-term)
        sampler=dataset_type('MQEGCDataset')(data,cfg,rng=np.random.default_rng(11))
        state=copy.deepcopy(sampler.rng.bit_generator.state);base=copy.deepcopy(data.rng.bit_generator.state)
        first=sampler.sample(16,evaluation=True)
        sampler.rng.bit_generator.state=state;data.rng.bit_generator.state=base
        second=sampler.sample(16,evaluation=True)
        self.assertTrue({'value_goals','actor_goals','intermediate_value_goals','value_goals_offsets','intermediate_value_goals_offsets'}<=set(first))
        for key in first:np.testing.assert_array_equal(first[key],second[key])

    def test_shared_recipe_has_no_completed_run_dependency(self):
        from impls.experiments.policy_training import batch as t
        from impls.runtime import training as commands
        from impls.runtime.sources import ogpc_root
        cfg=dict(self.configuration(),training_parent=None,recipe_plan=str(ogpc_root()/'configs/recipes/stitch_baselines.json'),maze_scales=['medium','large','giant'],bodies=['point'],methods=['gcbc','gcivl','gciql','hiql','crl'],seeds=[0,1])
        def no_history(path):
            if '/exp/' in str(path) or '/artifacts/' in str(path):raise AssertionError('Shared recipe read a training run')
            return read(path)
        with tempfile.TemporaryDirectory() as folder:
            cfg.update(run_root=str(Path(folder)/'uncreated'),groups_root=str(Path(folder)/'groups'))
            with patch.object(t,'read',side_effect=no_history),patch.object(commands,'read',side_effect=no_history),patch('subprocess.Popen',side_effect=AssertionError('No launch allowed')):
                result=t.preview_training(cfg)
            self.assertEqual((result['groups'],len(result['tasks'])),(15,30))
            self.assertFalse(Path(cfg['run_root']).exists())
            for row in result['tasks']:
                self.assertIn('impls.experiments.policy_training.train_one',row['command'])
                self.assertIn('--env_name='+row['dataset'],row['command'])
                self.assertEqual(row['target_metadata']['environment'],row['dataset'])
                self.assertEqual(row['environment']['CUDA_VISIBLE_DEVICES'],'1')
                config_positions=[i for i,arg in enumerate(row['command']) if arg.startswith('--agent=')]
                self.assertEqual(len(config_positions),1)
                for i,arg in enumerate(row['command']):
                    if arg.startswith('--agent.'):
                        self.assertLess(config_positions[0],i,'ml_collections requires config before overrides')
            with self.assertRaises(ValueError):resolve({k:v for k,v in cfg.items() if k!='maze_scales'})
            with self.assertRaises(ValueError):resolve(dict(cfg,training_parent='also-a-parent'))
            plan_file=Path(folder)/'plan.md';plan_file.write_text('Synthetic interface test only')
            cfg['design']=str(plan_file);cfg['training_search_roots']=[];cfg['import_parent_seeds']=[]
            def synthetic_data(raw,domain):
                env=t.dataset_name(domain)
                return {s:dict(path=str(raw/(env+suffix+'.npz')),sha256=env+s,bytes=1,rows=6,episodes=2,transitions=4,observations=[6,2],actions=[6,2]) for s,suffix in (('train',''),('validation','-val'))}
            with patch.object(t,'read',side_effect=no_history),patch.object(t,'dataset_identity',side_effect=synthetic_data),patch('subprocess.check_output',return_value='fixture'),patch('subprocess.Popen',side_effect=AssertionError('No launch allowed')):
                request=t.register_grouped(Path(cfg['run_root']),cfg)
            plan=read(request/'training_plan.json')
            self.assertEqual(len(plan['templates']),15)
            self.assertEqual(set(plan['dataset_identity']),{'point','point:medium','point:large'})

    def test_maze_scale_matrix_and_legacy_keys(self):
        from impls.experiments.policy_training import batch as t
        cfg=resolve(dict(self.configuration(),bodies=['point','ant','humanoid'],methods=['gcbc','gcivl','gciql','hiql','crl'],seeds=[0,1,2],maze_scales=['medium','large']))
        tasks=[dict(body=t.domain_parts(d)[0],data_key=d,method=m,seed=s) for d in t.training_domains(cfg) for m in cfg['methods'] for s in cfg['seeds']]
        self.assertEqual(len(tasks),90);self.assertEqual(len({t.task_name(x) for x in tasks}),90)
        self.assertEqual(t.task_name(dict(body='ant',method='hiql',seed=1)),'train__ant__hiql__1')
        with self.assertRaises(ValueError):t.task_domain(dict(body='point',data_key='point:medium',dataset='pointmaze-large-stitch-v0'))
        for bad in ([],['medium','medium'],['unknown']):
            with self.assertRaises(ValueError):resolve(dict(self.configuration(),maze_scales=bad))

    def test_medium_large_input_identity_is_content_based(self):
        import numpy as np
        from impls.experiments.policy_training import batch as t
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for maze in ('medium','large'):
                for suffix in ('','-val'):
                    np.savez(root/(f'pointmaze-{maze}-stitch-v0'+suffix+'.npz'),observations=np.zeros((6,2)),actions=np.zeros((6,2)),terminals=np.array([0,0,1,0,0,1]))
                data=t.dataset_identity(root,t.domain_key('point',maze))
                self.assertEqual(data['train']['episodes'],2)
                self.assertEqual(data['train']['transitions'],4)
                self.assertEqual(data['train']['sha256'],sha(data['train']['path']))

    def test_checkpoint_discovery_keeps_maze_slots_and_inputs_separate(self):
        from impls.experiments.policy_training import batch as t
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);datasets={d:dict(marker=d) for d in ('point:medium','point:large')};seen={}
            for maze in ('medium','large','giant'):
                env=f'pointmaze-{maze}-stitch-v0'
                write(root/env/'flags.json',dict(env_name=env,seed=0,agent=dict(agent_name='gcbc')))
            def discover(artifacts,flags,data,method,seed,env,hashes,evidence):
                seen[env]=data
                return dict(id=f'{method}__{env}__s{seed}',checkpoint=str(artifacts/'params.pkl'),checkpoint_sha256=env,source='/fixture',source_signature='fixture')
            with patch.object(t,'_discovered_checkpoint',side_effect=discover):
                found,rejected,scan=t.discover_stitch_checkpoints([root],datasets,['gcbc'],list(datasets),[0])
            self.assertEqual(len(found),2);self.assertFalse(rejected)
            self.assertEqual(seen['pointmaze-medium-stitch-v0'],datasets['point:medium'])
            self.assertEqual(seen['pointmaze-large-stitch-v0'],datasets['point:large'])
            self.assertNotIn('pointmaze-giant-stitch-v0',seen)
            self.assertIn('navigate_flags_by_seed',scan)

    def test_wrong_maze_checkpoint_rejected_before_loading_weights(self):
        from impls.experiments.policy_training import batch as t
        flags=dict(agent=dict(agent_name='gcbc'),experiment_git_commit='fixture')
        template=dict(source_signature='fixture',target_dataset='pointmaze-medium-stitch-v0')
        with patch.object(t,'effective_flags',return_value=flags),tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            old=t._metadata('point',0,dict(source_signature='fixture'))
            new=t._metadata('point:medium',0,template)
            self.assertNotEqual(old['configuration_signature'],new['configuration_signature'])
            write(root/'checkpoint_1.json',dict(metadata=old))
            with self.assertRaisesRegex(ValueError,'dataset'):
                t.validate_resume_checkpoint(root,1,'point:medium','gcbc',0,template,{})

    def test_training_registration_separates_mazes_and_collects_split_seeds(self):
        from impls.experiments.policy_training import batch as t
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);parent=root/'parent';art=root/'recipe/artifacts';plan_file=root/'plan.md';plan_file.write_text('Fixture only; no training')
            flags={k:None for k in t.SCIENTIFIC_FLAGS}
            flags.update(agent=dict(agent_name='gcbc',dataset_class='GCDataset',lr=.0003,batch_size=256),seed=0,env_name='pointmaze-giant-navigate-v0',train_steps=1000000,save_interval=100000,save_steps=['800000','900000','1000000'],log_interval=5000,eval_interval=100000,eval_episodes=50,experiment_code_signature='fixture',experiment_git_commit='fixture',restore_path=None,restore_epoch=None)
            write(art/'flags.json',flags);write(art/'reproducibility.json',dict(package_versions={}));write(art.parent/'run.json',{})
            template=dict(env=flags['env_name'],seed=0,artifacts=str(art),source='/fixture',source_signature='fixture',flags_sha256=sha(art/'flags.json'),template_run_sha256=sha(art.parent/'run.json'),template_runtime_sha256=sha(art/'reproducibility.json'),agent_overrides=dict(lr=.0005))
            write(parent/'training_plan.json',dict(templates={'point/gcbc':template},dataset_identity={'point':{s:dict(observations=[6,2],actions=[6,2]) for s in ('train','validation')}}))
            write(parent/'analysis/completion_audit.json',dict(training_plan_sha256=sha(parent/'training_plan.json')))
            write(parent/'stitch_inventory.json',dict(selected=[]))
            cfg=dict(self.configuration(),bodies=['point'],methods=['gcbc'],seeds=[0],maze_scales=['medium','large'],allow_recipe_transfer=True,training_parent=str(parent),design=str(plan_file),raw_directory=str(root/'data'),groups_root=str(root/'groups'),run_root=str(root/'campaign'),import_parent_seeds=[],training_search_roots=[])
            def data(raw,domain):
                env=t.dataset_name(domain)
                return {split:dict(path=str(raw/(env+suffix+'.npz')),sha256=env+split,bytes=1,rows=6,episodes=2,transitions=4,observations=[6,2],actions=[6,2]) for split,suffix in (('train',''),('validation','-val'))}
            with patch.object(t,'dataset_identity',side_effect=data),patch('subprocess.check_output',return_value='fixture'),patch('subprocess.Popen',side_effect=AssertionError('No training process allowed')):
                first=t.register_grouped(root/'campaign',cfg)
                second=t.register_grouped(root/'campaign',dict(cfg,seeds=[1,2]))
                a=read(first/'training_plan.json');b=read(second/'training_plan.json')
                self.assertEqual(a['groups'],b['groups']);self.assertEqual(len({g['path'] for g in b['groups'].values()}),2)
                for group in b['groups'].values():self.assertEqual(read(Path(group['path'])/'tasks.json')['seeds'],[0,1,2])
                self.assertEqual(t.effective_flags(b['templates']['point:medium/gcbc'],0)['agent']['lr'],.0005)
                self.assertIsNone(t.run_grouped(second,'point:medium','gcbc',1,allow_launch=False))
                self.assertIsNone(t.run_grouped(second,'point:large','gcbc',1,allow_launch=False))
                report=t.grouped_report(second)
                self.assertEqual((report['planned'],report['completed']),(4,0))
                text=(second/'FINDINGS.md').read_text()
                self.assertIn('pointmaze-medium-stitch-v0',text)
                self.assertIn('pointmaze-large-stitch-v0',text)
            with patch.object(t,'dataset_identity') as loader:
                with self.assertRaisesRegex(ValueError,'recipe transfer'):
                    t.register_grouped(root/'denied',dict(cfg,allow_recipe_transfer=False))
                loader.assert_not_called()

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
        from impls.experiments.policy_training.batch import grouped_main
        with patch('impls.experiments.policy_training.batch.register_grouped',return_value=Path('/unused')):
            self.assertIsNone(grouped_main('prepare',Path('/unused'),config={}))
        with patch('impls.experiments.policy_training.batch.grouped_request',return_value=(Path('/unused'),{})), \
             patch('impls.experiments.policy_training.batch.run_grouped',return_value={'status':'completed'}):
            self.assertIsNone(grouped_main('worker',Path('/unused'),job='["train","ant","hiql",1]'))


if __name__ == '__main__':
    unittest.main()
