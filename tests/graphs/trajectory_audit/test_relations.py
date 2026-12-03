import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from impls.graphs.trajectory_audit.geometry import Grid,frechet
from impls.graphs.trajectory_audit.alignment import bounded_frechet
from impls.graphs.trajectory_audit.relations import local_pairs,endpoint_pairs,endpoint_pairs_reference
from impls.graphs.trajectory_audit.support import speed_layer,chain_support,graph_csr,reachability,opportunities
from impls.runtime.configuration import resolve


class TrajectoryRelations(unittest.TestCase):
    def test_source_identity_covers_native_kernel_and_preserves_old_layout(self):
        from impls.experiments.trajectory_audit.stages import implementation,runtime_overlays
        from impls.runtime.sources import ogpc_root
        from impls.runtime.artifacts import sha
        repo=ogpc_root()
        current=implementation(repo)
        self.assertIn('impls/graphs/trajectory_audit/alignment.cpp',current)
        self.assertIn('impls/evaluation/trajectory_audit/report.py',current)
        self.assertTrue(all((repo/p).is_file() for p in runtime_overlays(repo)))
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder)
            old={}
            for name in current:
                historical=name.replace('graphs/trajectory_audit/','graphs/trajectory_').replace(
                    'evaluation/trajectory_audit/report.py','evaluation/trajectory_audit.py')
                target=base/historical;target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes((repo/name).read_bytes())
                old[historical]=sha(target)
            self.assertEqual(implementation(base),old)
            self.assertEqual(runtime_overlays(base),())
            (base/'impls/graphs/trajectory_alignment.cpp').write_text('changed')
            self.assertNotEqual(implementation(base),old)

    def test_local_only_tolerances_do_not_require_unrelated_duplicate_grouping(self):
        cfg=self.config()
        self.assertEqual(resolve(dict(cfg,statistics=[1],radius_cm=[5,10,20]))['radius_cm'],[5,10,20])
        with self.assertRaises(ValueError):resolve(dict(cfg,radius_cm=[10,20]))

    def test_sampling_check_covers_its_radius_even_with_smaller_main_tolerances(self):
        from impls.graphs.trajectory_audit.features import features
        from impls.evaluation.trajectory_audit.report import local_resolution_check
        cfg=dict(self.config(),statistics=[1],local_pair_rule='length_ratio',local_windows_m=[1.],radius_cm=[5])
        grid=Grid(np.zeros((3,3)),unit=1.,offset=(0.,0.))
        x=np.linspace(-.4,1.4,37);xy=np.vstack((np.c_[x,np.zeros(37)],np.c_[x,np.full(37,.08)]))
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);data=root/'inputs/point/train';data.mkdir(parents=True)
            for name,value in dict(qpos=xy,qvel=np.zeros_like(xy),actions=np.zeros_like(xy),starts=np.array([0,37]),ends=np.array([36,73])).items():np.save(data/(name+'.npy'),value)
            coarse=features(data,grid,[0,1])
            result=local_resolution_check(root,cfg,'point',coarse,[0,1],root/'check',grid)
            self.assertEqual(result['candidate_max_radius_m'],.1)
            self.assertEqual(result['windows'][0]['coarse_matches'],1)
            self.assertEqual(result['windows'][0]['fine_matches'],1)

    def test_length_ratio_replaces_both_angle_filters_and_has_inclusive_boundary(self):
        cfg=dict(self.config(),statistics=[1],local_pair_rule='length_ratio',local_length_ratio=1.2)
        grid=Grid(np.zeros((3,3)));a=self.event(0,0);b=self.event(1,41,.1)
        b['axis']['direction']=np.tile([-1.,0.],(41,1))
        acts=np.zeros((82,2));vel=np.zeros((82,2))
        self.assertEqual(list(local_pairs([a,b],grid,acts,vel,self.config())),[])
        b['axis']['arc']*=1.2
        self.assertTrue(list(local_pairs([a,b],grid,acts,vel,cfg)))
        b['axis']['arc']*=1.20001/1.2
        self.assertEqual(list(local_pairs([a,b],grid,acts,vel,cfg)),[])

    def test_length_rule_accepts_matched_bending_paths(self):
        cfg=dict(self.config(),statistics=[1],local_pair_rule='length_ratio',local_length_ratio=1.2)
        grid=Grid(np.zeros((3,3)));a=self.event(0,0);b=self.event(1,41,.1)
        theta=np.where(np.arange(41)%2,.5,-.5)
        for event in (a,b):event['axis']['direction']=np.c_[np.cos(theta),np.sin(theta)]
        acts=np.zeros((82,2));vel=np.zeros((82,2))
        self.assertEqual(list(local_pairs([a,b],grid,acts,vel,self.config())),[])
        self.assertTrue(list(local_pairs([a,b],grid,acts,vel,cfg)))

    def test_eligible_coverage_unions_repeated_events_and_respects_gaps(self):
        from impls.evaluation.trajectory_audit.report import local_eligible_coverage
        a=self.event(0,0)
        result=local_eligible_coverage(dict(events=[a,a]),1.,.05)
        self.assertAlmostEqual(result['eligible_metres'],2.)
        self.assertEqual(result['eligible_episodes'],1)
        axis=a['axis'];mask=axis['ticks']!=0
        axis['ticks']=axis['ticks'][mask];axis['arc']=axis['arc'][mask]
        self.assertEqual(local_eligible_coverage(dict(events=[a]),1.,.05)['eligible_metres'],0.)

    def test_all_four_axial_windows_are_evaluated_at_the_requested_length(self):
        cfg=dict(self.config(),statistics=[1],local_pair_rule='length_ratio',local_length_ratio=1.2)
        grid=Grid(np.zeros((3,3)));acts=np.zeros((322,2));vel=np.zeros((322,2))
        items=[]
        for episode in (0,1):
            ticks=np.arange(-80,81);x=ticks*.05
            items.append(dict(episode=episode,order=0,section=0,axis=dict(ticks=ticks,xy=np.c_[x,np.full(len(x),episode*.1)],
                rows=np.arange(161)+episode*161,arc=x+4,direction=np.tile([1.,0.],(161,1)))))
        for length in (1.,2.,3.,4.):
            rows=list(local_pairs(items,grid,acts,vel,dict(cfg,local_window_m=length)))
            self.assertEqual(len(rows),1)
            self.assertTrue(all(w['tick1']-w['tick0']==round(length/.05) for w in rows[0]['windows']))
            self.assertTrue(all(abs(w['tick0'])<=round(length/.05) and abs(w['tick1'])<=round(length/.05) for w in rows[0]['windows']))

    def test_dispatch_waits_for_point_and_body_specific_training_strata(self):
        from impls.experiments.trajectory_audit.stages import execution_jobs
        entries=[dict(body=b,split=s) for b in ('point','ant','humanoid') for s in ('train','val')]
        jobs={j.name:j for j in execution_jobs(entries)}
        self.assertEqual(jobs['audit-file__point__train'].requires,())
        for name,job in jobs.items():
            if name!='audit-file__point__train':self.assertIn('audit-file__point__train',job.requires)
        self.assertIn('audit-file__ant__train',jobs['audit-file__ant__val'].requires)
        self.assertNotIn('audit-file__ant__train',jobs['audit-file__humanoid__train'].requires)

    def test_worker_keeps_assigned_cpu_subset_and_dispatches_correct_file(self):
        from impls.experiments.trajectory_audit.stages import main
        from impls.runtime.sources import ogpc_root
        cfg=self.config()
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{'OGPC_TRAJECTORY_SOURCE':str(ogpc_root())}), \
             patch('impls.experiments.trajectory_audit.stages.registered_request',return_value=(Path(folder),cfg)), \
             patch('os.sched_getaffinity',return_value={8,9}),patch('os.sched_setaffinity') as affinity, \
             patch('impls.experiments.trajectory_audit.stages.file_worker') as worker:
            self.assertEqual(main('worker',Path(folder),cfg,parts=['audit-file','ant','val']),0)
            worker.assert_called_once_with(Path(folder),cfg,'ant','val');affinity.assert_not_called()

    def test_batched_endpoint_search_matches_exhaustive_reference(self):
        grid=Grid([[0,0,0],[0,1,0],[0,0,0]],unit=1,offset=(0,0))
        rng=np.random.default_rng(19);episodes=[]
        for i in range(12):
            endpoints={}
            for tail in (False,True):
                xy=rng.uniform(-.4,2.4,(4,2));tangent=rng.normal(size=(4,2));tangent/=np.linalg.norm(tangent,axis=1)[:,None]
                endpoints[tail]=dict(xy=xy,rows=np.arange(4)+i*10,arc=np.arange(4)*.1,inward=np.arange(4)*.1,direction=tangent)
            episodes.append(dict(episode=i,start=i*10,end=i*10+3,endpoints=endpoints))
        key=lambda r:(r['instance_id'],r['episode_a'],r['episode_b'],r['layer'])
        first=sorted(endpoint_pairs_reference(episodes,grid,self.config(),.5,exhaustive=True),key=key)
        second=sorted(endpoint_pairs(episodes,grid,self.config(),.5),key=key)
        self.assertEqual(first,second)

    def test_raw_terminal_rows_and_transition_denominator(self):
        from impls.data.trajectory_logs import prepare
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder)
            arrays=dict(qpos=np.zeros((5,2)),qvel=np.zeros((5,2)),observations=np.zeros((5,2)),
                        actions=np.zeros((5,2)),terminals=np.array([False,False,True,False,True]))
            np.savez(folder/'raw.npz',**arrays)
            with patch('impls.data.trajectory_logs._model',return_value=dict(nq=2,nv=2,step_seconds=.1)):
                result=prepare(folder/'raw.npz',folder/'fields','point',folder)
            self.assertEqual((result['rows'],result['episodes'],result['effective_transitions']),(5,2,3))
            np.testing.assert_array_equal(np.load(folder/'fields/starts.npy'),[0,3])
            np.testing.assert_array_equal(np.load(folder/'fields/ends.npy'),[2,4])

    def test_invalid_configuration_rejected_without_reading_data(self):
        cfg=self.config()
        for fields in [dict(physical_gpus=[0]),dict(spacing_m=0),dict(cpu_cores=[True]),dict(threads_per_worker=20),dict(statistics=[True]),dict(local_windows_m=[0]),dict(local_length_ratio=.9)]:
            with self.subTest(fields=fields),self.assertRaises(ValueError):resolve(dict(cfg,**fields))

    def config(self):
        return resolve(dict(schema_version=2,study_kind='trajectory_audit',run_root='/tmp/a',design='/tmp/p',raw_directory='/tmp/d'))

    def event(self,episode,offset,y=0,direction=1):
        x=np.arange(-20,21)*.05
        return dict(episode=episode,order=0,section=0,segment=0,row0=offset+19,row1=offset+20,
            step=offset+20,speed=2.,xy=[0,y],axis=dict(ticks=np.arange(-20,21),
            xy=np.c_[x,np.full(41,y)],rows=np.arange(41)+offset,arc=x+1,
            direction=np.tile([direction,0.],(41,1))))

    def test_parallel_reverse_and_fork_support(self):
        grid=Grid(np.zeros((3,3)))
        events=[self.event(0,0),self.event(1,41,.1),self.event(2,82,.2)]
        acts=np.zeros((123,2));vel=np.zeros((123,2));cfg=self.config()
        rows=list(local_pairs(events[:2],grid,acts,vel,cfg))
        self.assertEqual(len(rows),1);self.assertAlmostEqual(rows[0]['distance'],.1)
        reverse=self.event(1,41,.1,-1)
        self.assertEqual(list(local_pairs([events[0],reverse],grid,acts,vel,cfg)),[])
        visits=[dict(entry=e,status='completed',exit_cell=(1,0) if i<2 else (0,1),steps=10,length=4.) for i,e in enumerate(events)]
        forks=list(local_pairs(events,grid,acts,vel,cfg,True,visits))
        self.assertEqual(len(forks),2)

    def test_thresholds_and_layer_minimum(self):
        cfg=self.config();eps=cfg['distance_epsilon_m']
        self.assertEqual([x<=.1+eps for x in [.099,.100,.101]],[True,True,False])
        self.assertFalse(.6<=.5+eps);self.assertTrue(.6<=.7+eps)
        class Filter:
            def cell(self,p):return (0,0)
            def traverse(self,p,q):return [],None if np.linalg.norm(p-q)>=.39 else 'wall'
        def endpoint(xy,rows):
            return dict(xy=np.asarray(xy),rows=np.asarray(rows),arc=np.arange(len(rows),dtype=float),
                direction=np.tile([1.,0],(len(rows),1)),inward=np.arange(len(rows))*.1)
        a=dict(episode=0,start=0,end=1,endpoints={True:endpoint([[0.,0]],[1]),False:None})
        b=dict(episode=1,start=2,end=3,endpoints={False:endpoint([[.1,0],[.4,0]],[2,3]),True:None})
        rows=list(endpoint_pairs([a,b],Filter(),cfg,window=.5))
        values={r['layer']:r['distance'] for r in rows}
        self.assertAlmostEqual(values['distance'],.1);self.assertAlmostEqual(values['map'],.4)

    def test_chain_censoring_and_velocity_boundary(self):
        def event(section,row):return dict(section=section,segment=0,row0=row)
        features=dict(episodes=[dict(episode=0,events=[event(0,0),event(1,1)]),
                                dict(episode=1,events=[event(1,2),event(2,3)])],quality=[])
        row=next(r for r in chain_support(features) if r['sections']==[0,1,2])
        self.assertEqual(row['opportunities'],1);self.assertEqual(row['counts'],{'censored':1})
        self.assertEqual(speed_layer(2,[1,2,3]),'2')
        self.assertEqual(speed_layer(float('nan'),[1,2,3]),'unknown')

    def test_support_preserving_removal(self):
        edges={(0,1):{0,1},(1,2):{2}}
        self.assertEqual(int(reachability(graph_csr(edges,[],3,3),3).sum()),3)
        self.assertEqual(int(reachability(graph_csr(edges,[],3,3,[0]),3).sum()),3)
        self.assertEqual(int(reachability(graph_csr(edges,[],3,3,[2]),3).sum()),1)

    def test_crossing_does_not_invent_turn_and_censoring_conserves_entries(self):
        from impls.evaluation.trajectory_audit.report import instance_support
        grid=Grid(np.zeros((3,3)),unit=1,offset=(0,0))
        center=(1,1);west=(1,0);east=(1,2);south=(0,1);north=(2,1)
        def visit(episode,origin,exit_cell,status):
            return dict(episode=episode,cell=center,origin=origin,exit_cell=exit_cell,status=status,speed=2.,steps=10,
                entry=dict(section=grid.section_index[origin,center],episode=episode))
        features=dict(visits=[visit(0,west,east,'completed'),visit(1,south,north,'completed'),visit(2,west,None,'censored')])
        _,counts,owners=instance_support(features,grid,5)
        self.assertEqual(counts['1,1:1,0>2,1'],0)
        row=next(r for r in opportunities(features,grid,[1,2,3]) if r['statistic']==6 and r['instance_id']==grid.section_index[west,center])
        self.assertEqual((row['events'],row['completed'],row['censored']),(2,1,1))

    def test_native_alignment_matches_naive(self):
        with tempfile.TemporaryDirectory() as folder:
            os.environ['OGPC_TRAJECTORY_CACHE']=folder
            grid=Grid([[0,0,0],[0,1,0],[0,0,0]],unit=1,offset=(0,0))
            rng=np.random.default_rng(5)
            for _ in range(20):
                a=rng.uniform(-.4,2.4,(5,2));b=rng.uniform(-.4,2.4,(6,2))
                slow=frechet(a,b,grid);fast=bounded_frechet(a,b,grid,4.+1e-9)
                if np.isfinite(slow):self.assertAlmostEqual(slow,fast,places=12)
                else:self.assertTrue(np.isinf(fast))


if __name__=='__main__':unittest.main()
