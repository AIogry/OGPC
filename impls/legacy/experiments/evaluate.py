#!/usr/bin/env python3
"""Frozen 100k checkpoint evaluation; no training and no candidate retries."""
import argparse
from collections import Counter
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
import zipfile
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'impls')]
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
from impls.legacy.utils.source_layout import verify_files
from impls.legacy.utils.trajectory_data import RawData,sha256
from impls.legacy.utils.goal_spec import GoalSpec,errors,reached
from impls.runtime.execution import gpu_inventory,gpu_lock,process_identity,training_environment

from impls.legacy.experiments import settings as settings
DATA=settings.path('data')
VALIDATION=settings.path('validation')
TRAIN_HASH=settings.CONFIG['dataset_sha256']
TRAIN_RUN=settings.run('base_training')
CACHE=settings.path('cache')
TEMPERATURES=[0.,.05,.1,.2]
CONDITIONS=[{'name':'g_only','mode':'g_only','k':1,'scorer':0,'eta':2.},
            {'name':'K1_shared','mode':'planning','k':1,'scorer':0,'eta':2.}]
for k in (4,8):
    CONDITIONS += [{'name':f'G{j}_K{k}','mode':'planning','k':k,'scorer':j,'eta':2.} for j in range(3)]
CONDITIONS += [{'name':f'G2_K4_eta{eta}','mode':'planning','k':4,'scorer':2,'eta':float(eta)} for eta in (1,4)]
COMPARISONS=[('G2_K4','G0_K4'),('G2_K4','G1_K4')]


from impls.legacy.experiments.common import stamp, serializable, write, phase, snapshot, extract_snapshot


def archive_source(output):
    return snapshot(output, archive_name='evaluation_source.zip')


def prepare(output):
    from impls.legacy.evaluation.goal_protocol import load_validation,build_tasks,build_probes
    train=RawData(DATA,expected_hash=TRAIN_HASH)
    validation=load_validation(VALIDATION)
    tasks=build_tasks(validation,train,seed=20261111,total_per_band=50,max_per_episode=8)
    probes={split:build_probes(train,split=split,per_episode=8,seed=20261112)
            for split in ('calibration_select','calibration_audit')}
    write(output/'tasks.json',{'tasks':list(tasks),'summary':getattr(tasks,'summary',{}),
                             'validation_sha256':sha256(VALIDATION)})
    write(output/'probes.json',probes)
    envelope=json.loads((CACHE/'local_envelope.json').read_text())['q99']
    sources=archive_source(output)
    checkpoints={str(seed):str(TRAIN_RUN/f'seed_{seed:03d}'/'checkpoint_0100000.pkl') for seed in (0,1)}
    protocol={'version':'100k_complete_checkpoint_evaluation_v1','created_at':stamp(),
        'purpose':'complete evaluation of the two existing 100000-step checkpoints; no new training',
        'checkpoint_paths':checkpoints,'checkpoint_sha256':{s:sha256(p) for s,p in checkpoints.items()},
        'dataset_sha256':TRAIN_HASH,'validation_sha256':sha256(VALIDATION),
        'task_manifest_sha256':sha256(output/'tasks.json'),'probe_manifest_sha256':sha256(output/'probes.json'),
        'goal_spec':GoalSpec().to_dict(),'fit_only_envelope':envelope,'split':train.split,
        'temperatures':TEMPERATURES,'rho_grid':[round(i*.1,1) for i in range(1,10)],
        'calibration_min_accepted':100,'calibration_min_episodes':10,'calibration_min_success':.9,
        'calibration_requires_both_kinds':True,'calibration_selection':'max total coverage among passing temperature/threshold pairs; ties declared by selection code',
        'generated_probe_slots':'uniform candidate index 0..7, same keys across temperatures; invalid slots are not replaced',
        'teacher_reuse':'one actual rollout per teacher task, reused across temperature comparisons',
        'audit':'fixed selected temperature and threshold on distinct 25 episodes; no retuning',
        'on_calibration_failure':{'run_diagnostic_matrix':True,'rho_min':.1,'temperature':.1,
                                  'label':'uncalibrated exploratory comparison, not validated local-domain causal evidence'},
        'g_only':'directly execute final full-state goal for at most 2000 steps, no local admission gate',
        'conditions':CONDITIONS,'K1_aliases':['G0_K1','G1_K1','G2_K1'],
        'local_budget':100,'global_budget':2000,'no_retry':True,'low_action_temperature':0.,
        'batch_size':32,'task_count':len(tasks),'source_files':sources,
        'source_archive_sha256':sha256(output/'evaluation_source.zip'),
        'statistical_scope':'paired tasks and two observed training seeds; exploratory, not the proposed five-seed training study'}
    write(output/'protocol.json',protocol)
    write(output/'campaign.json',{'status':'prepared','prepared_at':stamp(),'task_count':len(tasks),'pid':os.getpid()})
    return protocol


def local_rollouts(policy,probes,kind,temperature,envelope,envs,seed,progress=None):
    """Actual full-state local executions; invalid generated slots count in coverage."""
    import jax
    from impls.legacy.evaluation.goal_planning import restore_env
    records=[];batch_size=len(envs)
    bounds=np.array(list(GoalSpec().to_dict().values())[:7])
    for offset in range(0,len(probes),batch_size):
        chunk=probes[offset:offset+batch_size];n=len(chunk)
        padded=chunk+[chunk[-1]]*(batch_size-n)
        initial=np.asarray([r['initial'] for r in padded],np.float32)
        final_goal=np.asarray([r['final_goal'] for r in padded],np.float32)
        if kind=='teacher':
            commands=np.asarray([r['teacher_goal'] for r in padded],np.float32)
            _,legal,_=policy.transform.decode(policy.transform.encode(commands))
        else:
            keys=np.stack([np.asarray(jax.random.fold_in(jax.random.PRNGKey(int(r['proposal_seed'])),seed)) for r in padded])
            candidates,valid,_=policy.proposals(initial,final_goal,keys,temperature,k=8)
            indices=np.asarray([r['candidate_id'] for r in padded],int)
            commands=candidates[np.arange(batch_size),indices];legal=valid[np.arange(batch_size),indices]
        low,_,_=policy.values(initial,commands[:,None],final_goal)
        rho=np.clip(1+.01*np.asarray(low)[:,0],0,1)
        active=~reached(initial,commands)
        in_envelope=np.all(errors(initial,commands)<=envelope,axis=-1)
        alive=legal&active&np.isfinite(rho);alive[n:]=False
        states=initial.copy();steps=np.zeros(batch_size,int);success=np.zeros(batch_size,bool)
        initial_errors=errors(states,commands);minimum=initial_errors.copy()
        component_ever=initial_errors<=bounds;xy_success=initial_errors[:,0]<=bounds[0]
        best_norm=np.max(initial_errors/bounds,axis=1);best_errors=initial_errors.copy()
        for i in np.flatnonzero(alive):
            restore_env(envs[i],initial[i],int(padded[i]['reset_seed']),commands[i])
        for step in range(100):
            if not alive.any():break
            actions=policy.actions(states,commands)
            for i in np.flatnonzero(alive):
                state,_,terminated,truncated,_=envs[i].step(actions[i])
                if not np.isfinite(state).all():raise FloatingPointError('Nonfinite local rollout state.')
                states[i]=state;steps[i]+=1
                if terminated or truncated:raise RuntimeError('Unexpected environment termination before local 100-step budget.')
            current=errors(states,commands);minimum=np.minimum(minimum,current)
            component_ever |= current<=bounds;xy_success |= current[:,0]<=bounds[0]
            norm=np.max(current/bounds,axis=1);better=norm<best_norm
            best_norm=np.minimum(best_norm,norm);best_errors[better]=current[better]
            hit=reached(states,commands)&alive;success|=hit;alive[hit]=False
        final_errors=errors(states,commands)
        for i,row in enumerate(chunk):
            records.append({'probe_id':row.get('probe_id',offset+i),'episode':int(row['source_episode']),
                'kind':kind,'temperature':temperature,'candidate_id':int(row['candidate_id']) if kind=='generated' else None,
                'legal':bool(legal[i]),'active':bool(active[i]),'in_envelope':bool(in_envelope[i]),
                'rho':float(rho[i]),'success':bool(success[i]),'steps':int(steps[i]),
                'xy_success':bool(xy_success[i]),'final_errors':final_errors[i].tolist(),
                'min_errors':minimum[i].tolist(),'component_ever':component_ever[i].tolist(),
                'best_simultaneous_errors':best_errors[i].tolist(),'best_max_normalized_error':float(best_norm[i]),
                'initial_errors':initial_errors[i].tolist(),'command':commands[i].tolist(),'final_state':states[i].tolist(),
                'teacher_offset':row.get('raw_witness_steps'),'duration_stratum':row.get('duration_stratum'),
                'body_error_stratum':row.get('body_error_stratum'),
                'reason':'invalid' if not legal[i] else 'already_reached' if not active[i] else 'nonfinite_value' if not np.isfinite(rho[i]) else 'success' if success[i] else 'budget_censored'})
        if progress:progress(min(offset+n,len(probes)),len(probes))
    return records


def fixed_candidate_diagnostics(policy,tasks,fit,envelope,temperature,seed):
    import jax
    results=[]
    for offset in range(0,len(tasks),32):
        chunk=tasks[offset:offset+32];padded=chunk+[chunk[-1]]*(32-len(chunk))
        s=np.asarray([r['initial'] for r in padded],np.float32);g=np.asarray([r['goal'] for r in padded],np.float32)
        keys=np.stack([np.asarray(jax.random.fold_in(jax.random.PRNGKey(seed),int(r['task_id']))) for r in padded])
        u,legal,_=policy.proposals(s,g,keys,temperature,k=8)
        low,remaining,baseline=policy.values(s,u,g);rho=np.clip(1+.01*low,0,1)
        local=np.all(errors(s[:,None],u)<=envelope,axis=-1)&~reached(np.broadcast_to(s[:,None],u.shape),u)
        for i,t in enumerate(chunk):
            goalcell=np.floor((g[i,:2]+6)/4).astype(int);gc=int(goalcell[1]*fit.ncols+goalcell[0])
            cell=np.floor((u[i,:,:2]+6)/4).astype(int);cells=cell[:,1]*fit.ncols+cell[:,0]
            valid_cells=(cell[:,0]>=0)&(cell[:,0]<fit.ncols)&(cell[:,1]>=0)
            distances=[fit.distances.get(int(c),{}).get(gc) if valid_cells[j] else None for j,c in enumerate(cells)]
            comparable=correct=ties=0
            for a in range(8):
                for b in range(a+1,8):
                    if not (legal[i,a] and legal[i,b]) or distances[a] is None or distances[b] is None or distances[a]==distances[b]:continue
                    comparable+=1
                    diff=float(remaining[i,a]-remaining[i,b]);true=distances[a]-distances[b]
                    correct+=int(diff*true>0);ties+=int(diff==0)
            results.append({'task_id':t['task_id'],'source_episode':t['source_episode'],'band':t['band'],
                'legal':legal[i],'local_envelope':local[i],'rho':rho[i],'high_remaining':remaining[i],
                'high_baseline':baseline[i],'map_remaining':distances,'map_pair_correct':correct,
                'map_pair_comparable':comparable,'map_pair_ties':ties,
                'note':'map ranking is position-only diagnostic, not full-state optimality truth'})
    return results


def worker(args):
    from impls.legacy.evaluation.goal_planning import FrozenPolicy,make_env,rollout_batch
    from impls.legacy.evaluation.goal_protocol import select_calibration,audit_calibration,build_aggregate
    root=args.run_root;root.mkdir(exist_ok=False)
    protocol=json.loads((args.campaign_root/'protocol.json').read_text())
    verify_files(ROOT, protocol['source_files'])
    for name,key in [('tasks.json','task_manifest_sha256'),('probes.json','probe_manifest_sha256')]:
        if sha256(args.campaign_root/name)!=protocol[key]:raise ValueError('Frozen task/probe manifest changed.')
    phase(root,'load_checkpoint',seed=args.worker)
    checkpoint=Path(protocol['checkpoint_paths'][str(args.worker)])
    if sha256(checkpoint)!=protocol['checkpoint_sha256'][str(args.worker)]:
        raise ValueError('Checkpoint changed after evaluation registration.')
    policy=FrozenPolicy(checkpoint)
    tasks=json.loads((args.campaign_root/'tasks.json').read_text())['tasks']
    probes=json.loads((args.campaign_root/'probes.json').read_text())
    envelope=np.asarray(protocol['fit_only_envelope']);envs=[make_env() for _ in range(32)]
    all_calibration=[]
    try:
        def local(kind,temp,split):
            phase(root,'local_probes',split=split,kind=kind,temperature=temp)
            return local_rollouts(policy,probes[split],kind,temp,envelope,envs,args.worker,
                lambda done,total:phase(root,'local_probes',split=split,kind=kind,temperature=temp,done=done,total=total))
        teacher=local('teacher',0.,'calibration_select')
        for temp in TEMPERATURES:
            generated=local('generated',temp,'calibration_select')
            all_calibration += [r|{'temperature':temp,'split':'calibration_select'} for r in teacher+generated]
            write(root/'local_probe_records.json',all_calibration)
        selection=select_calibration(all_calibration,temps=TEMPERATURES,rho_grid=protocol['rho_grid'])
        write(root/'calibration_selection.json',selection)
        # Selection failures never become invented calibrated thresholds.
        calibrated=bool(selection.get('calibrated',False))
        temp=float(selection.get('temperature',.1) if calibrated else .1)
        rho_min=float(selection['rho_min'] if calibrated else .1)
        teacher_audit=local('teacher',temp,'calibration_audit')
        generated_audit=local('generated',temp,'calibration_audit')
        audit_records=[r|{'split':'calibration_audit'} for r in teacher_audit+generated_audit]
        audit=audit_calibration(audit_records,selection)
        local_domain_validated=calibrated and bool(audit.get('calibrated',False))
        write(root/'calibration_audit.json',audit)
        all_calibration+=audit_records;write(root/'local_probe_records.json',all_calibration)
    finally:
        for env in envs:env.close()
    phase(root,'fixed_candidate_diagnostics',calibration_passed=calibrated,rho_min=rho_min,temperature=temp)
    fit=RawData(DATA,expected_hash=TRAIN_HASH)
    diagnostics=fixed_candidate_diagnostics(policy,tasks,fit,envelope,temp,args.worker)
    write(root/'candidate_diagnostics.json',diagnostics)
    del fit;gc.collect()
    results=[];trace_arrays={};started=time.monotonic()
    for condition in CONDITIONS:
        phase(root,'closed_loop',condition=condition['name'],completed_conditions=len({r['condition'] for r in results}),
              calibration_passed=calibrated,rho_min=rho_min,temperature=temp)
        records,traces=rollout_batch(policy,tasks,condition,envelope,rho_min,temp,
            local_budget=100,global_budget=2000,batch_size=32,
            progress_callback=lambda done,total,chunk_records:phase(root,'closed_loop',condition=condition['name'],done=done,total=total))
        for record in records:
            count=record['candidates_generated'];decisions=record['decision_count']-record['planning_failures']
            record.update(seed=args.worker,condition=condition['name'],calibrated_selection=calibrated,
                local_domain_validated=local_domain_validated,
                planning_failure=bool(record['planning_failures']),stop_reason=record['reason'],budget=2000,
                valid_candidate_fraction=record['candidates_accepted']/count if count else None,
                subgoal_success_rate=record['subgoal_successes']/decisions if decisions else None,
                excess_grid_crossings=max(0,record['crossings']-record['position_distance']))
        results.extend(records)
        trace_arrays.update({condition['name']+'__'+key:value for key,value in traces.items()})
        write(root/'closed_loop_records.json',results)
        write(root/'progress_summary.json',{name:{'tasks':sum(r['condition']==name for r in results),
            'successes':sum(r['condition']==name and r['success'] for r in results)}
            for name in sorted({r['condition'] for r in results})})
    phase(root,'save_trajectories',conditions=len(CONDITIONS),rollouts=len(results))
    np.savez_compressed(root/'trajectories.npz',**trace_arrays)
    phase(root,'aggregate',rollouts=len(results))
    write(root/'summary.json',{'aggregate':build_aggregate(results,comparisons=COMPARISONS),'seed':args.worker,
        'calibration':selection,'audit':audit,'effective_temperature':temp,'effective_rho_min':rho_min,
        'local_domain_validated':local_domain_validated,
        'interpretation':'selection and independent audit passed' if local_domain_validated else 'uncalibrated diagnostic matrix; no validated local-domain causal claim',
        'K1_shared_aliases':['G0_K1','G1_K1','G2_K1'],'unique_conditions':len(CONDITIONS),
        'closed_loop_wall_seconds':time.monotonic()-started})
    path=root/'run.json';status=json.loads(path.read_text());status.update(status='completed',completed_at=stamp(),
        rollouts=len(results),conditions=len(CONDITIONS),last_stage='complete');write(path,status)
    print('COMPLETED',json.dumps(status),flush=True)


def supervise(args):
    root=args.campaign_root.resolve();root.mkdir(parents=True,exist_ok=False)
    gpu=gpu_inventory(args.gpu,min_free_mib=10000)
    with gpu_lock(gpu['uuid']):
        gpu=gpu_inventory(args.gpu,min_free_mib=10000)
        protocol=prepare(root)
        jobs=[]
        from impls.legacy.experiments.common import extract_snapshot
        source=extract_snapshot(root/'evaluation_source.zip', root/'source')
        script=source/'impls/legacy/experiments/evaluate.py'
        try:
            for seed in (0,1):
                gpu_inventory(args.gpu,[j['identity'] for p,j in jobs],min_free_mib=5000)
                run_root=root/f'seed_{seed:03d}'
                command=[sys.executable,'-u',str(script),'--campaign-root',str(root),
                         '--run-root',str(run_root),'--worker',str(seed),'--gpu',str(args.gpu),'--frozen']
                env=training_environment(gpu,source,seed)
                with (root/f'seed_{seed:03d}.log').open('xb') as stream:
                    process=subprocess.Popen(command,cwd=source,env=env,stdin=subprocess.DEVNULL,
                        stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                job={'seed':seed,'pid':process.pid,'identity':process_identity(process.pid,script,run_root),
                     'run_root':str(run_root),'command':command}
                jobs.append((process,job));print('STARTED',json.dumps(job),flush=True)
            while True:
                for p,j in jobs:
                    path=Path(j['run_root'])/'run.json'
                    j['run']=json.loads(path.read_text()) if path.exists() else {'status':'starting'}
                    j['exit_code']=p.poll()
                    if p.poll() is not None and (p.returncode!=0 or j['run'].get('status')!='completed'):
                        j['run']['status']='failed'
                finished=all(p.poll() is not None for p,j in jobs)
                status='completed' if finished and all(j['run'].get('status')=='completed' for p,j in jobs) else 'failed' if finished else 'running'
                write(root/'campaign.json',{'status':status,'pid':os.getpid(),'gpu':gpu,'updated_at':stamp(),'workers':[j for p,j in jobs]})
                if finished:break
                time.sleep(5)
            if status=='completed':
                from impls.legacy.evaluation.goal_protocol import build_aggregate
                records=[]
                for seed in (0,1):records+=json.loads((root/f'seed_{seed:03d}'/'closed_loop_records.json').read_text())
                write(root/'comparison.json',build_aggregate(records,comparisons=COMPARISONS))
            return 0 if status=='completed' else 1
        except BaseException as error:
            for p,j in jobs:
                if p.poll() is None:p.terminate()
            deadline=time.monotonic()+30
            for p,j in jobs:
                try:p.wait(timeout=max(.01,deadline-time.monotonic()))
                except subprocess.TimeoutExpired:p.kill();p.wait()
            write(root/'campaign.json',{'status':'failed','error':repr(error),'updated_at':stamp(),'workers':[j for p,j in jobs]})
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign-root',type=Path,required=True)
    parser.add_argument('--run-root',type=Path)
    parser.add_argument('--worker',type=int,choices=[0,1])
    parser.add_argument('--gpu',type=int,default=settings.CONFIG['training']['gpu'])
    parser.add_argument('--frozen',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    def stopped(signum,frame):raise InterruptedError(f'Signal {signum}')
    signal.signal(signal.SIGTERM,stopped)
    if args.worker is None:return supervise(args)
    if args.run_root is None:parser.error('Worker requires --run-root.')
    try:worker(args)
    except BaseException as error:
        if args.run_root.exists():
            path=args.run_root/'run.json';status=json.loads(path.read_text()) if path.exists() else {}
            status.update(status='failed',error=repr(error),failed_at=stamp());write(path,status)
        raise
    return 0


if __name__=='__main__':sys.exit(main())
