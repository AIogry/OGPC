"""Resolve saved-float32 goal-boundary cases by replaying recorded actions."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from impls.runtime.artifacts import worker_source, worker_pythonpath, verify_study_sources
from impls.runtime.artifacts import read,write,sha,stamp,policy_for

PROJECT=Path(__file__).resolve().parents[3]
FILES=['scripts/legacy/navigation/navigation.py','impls/legacy/experiments/baseline_boundary_audit.py','impls/runtime/sources.py', 'impls/runtime/artifacts.py']


def locate(root,output):
    import numpy as np
    certificate=read(root/'analysis/final_verification.json')
    if not certificate['passed'] or certificate['noncompleted_jobs']:raise ValueError('Complete final audit required')
    expected=certificate['float32_goal_boundary_cases'];models={r['id']:r for r in read(root/'inventory.json')['selected']}
    hashes={r['id']:r['records_sha256'] for r in certificate['verified_evaluations']}
    candidates=[];deferred=[];found=[];files_read=0
    for job in read(root/'jobs.json'):
        if job['kind']!='eval':continue
        folder=root/'jobs'/job['id']
        if sha(folder/'records.json')!=hashes[job['id']]:raise ValueError('Audited records changed')
        records=read(folder/'records.json');item=(job,records)
        near=any(r['success'] or r.get('final_grid_distance') is None or r['final_grid_distance']<=1 for r in records)
        (candidates if near else deferred).append(item)
    for batch in (candidates,deferred):
        if len(found)==expected:break
        for job,records in batch:
            folder=root/'jobs'/job['id'];tol=1. if models[job['job']]['env'].startswith('point') else .5
            with np.load(folder/'trajectories.npz') as z:
                last=z['observations'][z['observation_offsets'][1:]-1,:2]
                goals=np.asarray([r['goal'][:2] for r in records]);distances=np.linalg.norm(last-goals,axis=1)
            files_read+=1
            for index,distance in enumerate(distances):
                if abs(distance-tol)<=1e-5:
                    record=records[index];found.append({'job':job,'index':index,'task':record['task'],'episode':record['episode'],
                        'success':record['success'],'steps':record['steps'],'distance_from_saved_float32':float(distance),
                        'tolerance':tol,'env':models[job['job']]['env']})
    if len(found)!=expected:raise ValueError(f'Boundary coverage differs:found{len(found)},expected{expected}')
    write(output,{'located_at':stamp(),'cases':found,'total_boundary_cases_in_full_audit':expected,
        'candidate_files_read':files_read,'full_audit_sha256':sha(root/'analysis/final_verification.json'),
        'scope':'All cases counted by the full audit. Near-goal file screening is an I/O shortcut; deferred files are scanned if necessary and complete count equality is required.'})


def prepare(root,cases_file,output):
    certificate=read(root/'analysis/final_verification.json');cases=read(cases_file)['cases']
    if not certificate['passed'] or certificate['noncompleted_jobs']:raise ValueError('Full record audit must pass first')
    if len(cases)!=certificate['float32_goal_boundary_cases']:raise ValueError('Boundary selection is incomplete')
    if len({(c['job']['id'],c['index']) for c in cases})!=len(cases):raise ValueError('Duplicate boundary selection')
    original={r['id']:r for r in certificate['verified_evaluations']}
    output.mkdir(parents=True,exist_ok=False)
    for rel in FILES:
        dst=output/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(PROJECT/rel,dst)
    for case in cases:
        folder=root/'jobs'/case['job']['id']
        if sha(folder/'records.json')!=original[case['job']['id']]['records_sha256']:raise ValueError('Audited records changed')
        case['records_sha256']=sha(folder/'records.json');case['trajectories_sha256']=sha(folder/'trajectories.npz')
    write(output/'source_manifest.json',{rel:sha(output/'source'/rel) for rel in FILES})
    write(output/'protocol.json',{'registered_at':stamp(),'root':str(root),'cases':cases,
        'full_audit_sha256':sha(root/'analysis/final_verification.json'),
        'scope':'Goal-label precision check using saved actions and original simulator. Does not recompute generating policy/controller actions. No training or added outcome selection.'})


def worker(output,index):
    import numpy as np
    cfg=read(output/'protocol.json');root=Path(cfg['root']);case=cfg['cases'][index];folder=root/'jobs'/case['job']['id']
    if sha(folder/'records.json')!=case['records_sha256'] or sha(folder/'trajectories.npz')!=case['trajectories_sha256']:
        raise ValueError('Boundary replay inputs changed')
    record=read(folder/'records.json')[case['index']]
    p=policy_for(root,case['job']['job'],platform='cpu');env=p.make_env()
    state,info=env.reset(seed=record['env_seed'],options={'task_id':record['task']})
    if 'transfer_pair' in record:
        if not p.record['env'].startswith('point'):raise ValueError('Unsupported transfer-state restoration')
        pair=record['transfer_pair'];start=np.asarray(pair['start']);goal=np.asarray(pair['goal'])
        env.unwrapped.set_state(start,np.zeros_like(env.unwrapped.data.qvel));env.unwrapped.set_goal(goal_xy=goal)
        state=np.asarray(env.unwrapped.get_ob()).copy();info={**info,'goal':goal.copy()}
    if not np.array_equal(np.asarray(info['goal']),np.asarray(record['goal'])):raise ValueError('Replayed goal differs')
    with np.load(folder/'trajectories.npz') as z:
        i=case['index'];obs=z['observations'][z['observation_offsets'][i]:z['observation_offsets'][i+1]]
        actions=z['actions'][z['action_offsets'][i]:z['action_offsets'][i+1]]
    if len(actions)!=record['steps'] or len(obs)!=len(actions)+1:raise ValueError('Boundary trace length differs')
    saved_distance=float(np.linalg.norm((obs[-1,:2]-np.asarray(record['goal'])[:2])[None],axis=1)[0])
    if abs(saved_distance-case['distance_from_saved_float32'])>1e-12 or abs(saved_distance-case['tolerance'])>1e-5:
        raise ValueError('Selected case is not the recorded precision boundary')
    if not np.array_equal(np.asarray(state,np.float32),obs[0]):raise ValueError('Boundary initial state differs')
    ended=False
    for step,action in enumerate(actions,1):
        state,_,terminated,truncated,info=env.step(action)
        if not np.array_equal(np.asarray(state,np.float32),obs[step]):raise ValueError(f'Boundary replay state differs at step{step}')
        ended=bool(terminated or truncated)
        if ended and step!=len(actions):raise ValueError('Boundary replay ended early')
    tolerance=float(env.unwrapped._goal_tol)
    distance=float(np.linalg.norm(env.unwrapped.get_xy()-env.unwrapped.cur_goal_xy))
    success=bool(info['success'])
    if not ended or success!=record['success'] or success!=bool(distance<=tolerance):
        raise ValueError('Exact simulator criterion disagrees with recorded success')
    if tolerance!=case['tolerance']:raise ValueError('Boundary tolerance changed')
    env.close();p.env.close()
    write(output/'cases'/f'{index:03d}.json',{'passed':True,'verified_at':stamp(),'job':case['job']['id'],
        'index':case['index'],'task':record['task'],'episode':record['episode'],'steps':len(actions),
        'recorded_success':bool(record['success']),'replayed_success':success,
        'saved_float32_distance':case['distance_from_saved_float32'],'simulator_distance':distance,
        'goal_tolerance':tolerance,'goal_predicate':'get_xy distance to cur_goal_xy <= _goal_tol',
        'simulator_observations_bitwise_equal':True,'records_sha256':case['records_sha256'],
        'trajectories_sha256':case['trajectories_sha256']})


def execute(output):
    verify_study_sources(output)
    cfg=read(output/'protocol.json');cores=sorted(os.sched_getaffinity(0))[2::6][:2]
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID='1',PYTHONPATH=worker_pythonpath())
    (output/'logs').mkdir(exist_ok=True)
    for index,case in enumerate(cfg['cases']):
        command=['taskset','-c',','.join(map(str,cores)),sys.executable,'-u',str(worker_source()/'scripts/legacy/navigation/navigation.py'),
                 'audit-goal-boundaries','worker','--output',str(output),'--case-index',str(index)]
        with (output/'logs'/f'{index:03d}.log').open('xb') as log:
            proc=subprocess.Popen(command,cwd=worker_source(),env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            write(output/'launcher.json',{'status':'running','updated_at':stamp(),'pid':os.getpid(),'worker_pid':proc.pid,'case_index':index})
            if proc.wait()!=0:raise RuntimeError('Goal-boundary replay failed: '+str(index))
    rows=[read(output/'cases'/f'{i:03d}.json') for i in range(len(cfg['cases']))]
    write(output/'summary.json',{'passed':True,'verified_at':stamp(),'cases':len(rows),'steps':sum(r['steps'] for r in rows),
        'rows':rows,'full_audit_sha256':cfg['full_audit_sha256'],'scope':cfg['scope']})
    write(output/'launcher.json',{'status':'completed','updated_at':stamp(),'live':None,'cases':len(rows)})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['locate','prepare','execute','worker'])
    p.add_argument('--root',type=Path);p.add_argument('--cases',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--case-index',type=int)
    a=p.parse_args()
    if a.action=='locate':locate(a.root,a.output)
    elif a.action=='prepare':prepare(a.root,a.cases,a.output)
    elif a.action=='execute':execute(a.output)
    else:worker(a.output,a.case_index)


if __name__=='__main__':main()
