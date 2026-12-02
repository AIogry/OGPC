#!/usr/bin/env python3
"""Prepare and run a bounded full-state dual-value engineering pilot.

Formal scorer comparisons require a separately calibrated local domain. This
entry point does not substitute uncalibrated rollout scores for that experiment.
"""
import argparse
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import shutil
import signal
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'impls'),str(ROOT)]
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')

import numpy as np
from impls.legacy.utils.source_layout import equivalent_data_contract
from impls.legacy.utils.trajectory_data import RawData, LabelPool, Samplers, sha256
from impls.legacy.utils.goal_spec import GoalSpec, errors, reached
from impls.runtime.execution import gpu_inventory, gpu_lock, training_environment

from impls.legacy.experiments import settings as settings
from impls.legacy.experiments.common import stamp, write, snapshot

DATA=settings.path('data')
DATA_SHA=settings.CONFIG['dataset_sha256']


def prepare(path,queries):
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    data=RawData(DATA,expected_hash=DATA_SHA)
    code={p.name:sha256(p) for p in (ROOT/'impls/legacy/utils/trajectory_data.py',ROOT/'impls/legacy/utils/goal_spec.py')}
    contract={'schema':1,'dataset_sha256':data.sha,'split':data.split,'queries':queries,'code':code,
              'route_adjust': [0.8,0.2],'route_distance_bins':[1,10,20],
              'raw_terminal_goal_allowed':True,'goal_spec':GoalSpec().to_dict()}
    manifest_path=path/'manifest.json'
    if manifest_path.exists():
        previous=json.loads(manifest_path.read_text())
        if not equivalent_data_contract(previous['contract'],contract,ROOT):raise ValueError('Prepared pool differs from requested contract; use another cache directory.')
        if sha256(path/'pool.npz')!=previous['pool_sha256']:raise ValueError('Pool checksum mismatch.')
        with np.load(path/'pool.npz') as z:pool=LabelPool(z['rows'],data)
        return data,pool,previous
    print('Preparing fit-only route/adjust pool',flush=True)
    pool=LabelPool.build(data,queries)
    np.savez_compressed(path/'pool.npz',rows=pool.rows)
    write(path/'split.json',data.split);write(path/'preprocessing.json',data.transform.to_dict())
    rng=np.random.default_rng(2026111001);pairs=[];total=0
    while total<100000:
        s=rng.choice(data.valid_fit,16384);end=data.ends[data.frame_episode[s]]
        g=np.minimum(s+rng.integers(1,51,len(s)),end)
        keep=~reached(data.obs[s],data.obs[g]);values=errors(data.obs[s[keep]],data.obs[g[keep]])
        pairs.append(values);total+=len(values)
    envelope=np.quantile(np.concatenate(pairs)[:100000],.99,axis=0)
    write(path/'local_envelope.json',{'fit_pairs':100000,'seed':2026111001,'q99':envelope.tolist(),
                                    'calibrated':False,'note':'Empirical envelope only; no reachability claim.'})
    manifest={'created_at':stamp(),'contract':contract,'pool_summary':pool.summary,
              'pool_sha256':sha256(path/'pool.npz'),'unique_labels':len(pool.rows)}
    write(manifest_path,manifest)
    return data,pool,manifest


def freeze_source(run_root,gpu):
    run_root.mkdir(parents=True,exist_ok=False)
    source=run_root/'source'
    inventory=snapshot(source)
    git=lambda *args:subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
    write(run_root/'source_manifest.json',{'created_at':stamp(),'git_commit':git('rev-parse','HEAD'),
        'git_status':git('status','--short'),'files':inventory,'physical_gpu':gpu})
    return source


def probes(data,states,run_root,seed,count):
    import gymnasium as gym
    import ogbench
    import jax
    from impls.legacy.agents.goal_planning import local_mean,proposal_mean
    env=ogbench.make_env_and_datasets('antmaze-giant-navigate-v0',env_only=True,
                                    terminate_at_goal=False,max_episode_steps=2000)
    rng=np.random.default_rng(seed+901);episodes=np.asarray(data.split['calibration_select'])
    records=[]
    try:
        for number in range(count):
            ep=int(episodes[number%len(episodes)]);lo,hi=data.starts[ep],data.ends[ep]
            for _ in range(100):
                start=int(rng.integers(lo,hi-50));target=start+int(rng.integers(1,51))
                if not reached(data.obs[start],data.obs[target]):break
            else:raise RuntimeError('Could not draw active calibration probe.')
            goal=int(rng.integers(target,hi+1))
            mean=np.asarray(proposal_mean(states['proposal'],data.normalized[start:start+1],data.normalized[goal:goal+1]))[0]
            generated,legal,norm=data.transform.decode(mean)
            for kind,command in [('teacher',data.obs[target]),('generated_mean',generated)]:
                row={'episode':ep,'start':start,'goal_index':goal,'teacher_target':target,'kind':kind,
                     'legal':bool(legal) if kind!='teacher' else True,'quaternion_norm_before_projection':float(norm),
                     'success':False,'steps':0,'calibrated':False}
                if not row['legal']:
                    row['reason']='invalid_proposal';records.append(row);continue
                env.reset(seed=seed+number)
                env.unwrapped.set_state(data.obs[start,:15].astype(float),data.obs[start,15:].astype(float))
                env.unwrapped.set_goal(goal_xy=command[:2])
                s=env.unwrapped.get_ob()
                np.testing.assert_allclose(s,data.obs[start],rtol=0,atol=1e-6)
                trajectory=[s.copy()];actions=[]
                for step in range(100):
                    if reached(s,command):row['success']=True;break
                    a=np.asarray(local_mean(states['low'],data.transform.encode(s[None]),data.transform.encode(command[None])))[0]
                    a=np.clip(a,-1,1);s,_,terminated,truncated,_=env.step(a)
                    if not np.isfinite(s).all():raise FloatingPointError('Nonfinite simulator state.')
                    actions.append(a);trajectory.append(s.copy());row['steps']=step+1
                    if reached(s,command):row['success']=True;break
                    if terminated or truncated:raise RuntimeError('Unexpected legacy termination in local probe.')
                row['final_errors']=errors(s,command).tolist()
                row['reason']='full_state_success' if row['success'] else 'budget_censored'
                np.savez_compressed(run_root/f'probe_{number:03d}_{kind}.npz',
                    observation=np.asarray(trajectory),actions=np.asarray(actions),command=command)
                records.append(row)
        result={'created_at':stamp(),'purpose':'uncalibrated engineering probes; not main experiment',
                'source_split':'calibration_select','local_budget':100,'records':records}
        write(run_root/'local_probes.json',result)
        return {kind:{'successes':sum(r['success'] for r in records if r['kind']==kind),
                      'episodes':sum(r['kind']==kind for r in records)} for kind in ('teacher','generated_mean')}
    finally:env.close()


def train(args,data,pool,manifest):
    import csv
    import flax.serialization
    import jax
    from impls.legacy.agents.goal_planning import create_models,update_low,update_mqe,update_proposal,local_mean,proposal_mean
    if not jax.devices() or any(d.platform!='gpu' for d in jax.devices()):
        raise RuntimeError(f'GPU required; got {jax.devices()}')
    output=args.run_root
    config={'purpose':'engineering_pilot','scientific_main_run':False,'seed':args.seed,'steps':args.steps,
            'batch_size':args.batch_size,'feature_dim':128,'mixer_width':args.width,'h_cycles':args.h,'l_cycles':args.l,
            'hidden_dims':[512,512,512],'mqe_latent':512,'mqe_components':8,'learning_rate':3e-4,
            'high_objective':'bc','gaussian_std':1.,'low_action_temperature':0.,'no_retry':True,
            'proposal_quaternion_projection':'normalize then canonical largest component sign',
            'physical_gpu':args.gpu,'cuda_visible_devices':os.environ['CUDA_VISIBLE_DEVICES'],
            'runtime_environment':{key:os.environ.get(key) for key in ('CUDA_VISIBLE_DEVICES','CUDA_DEVICE_ORDER',
                'XLA_FLAGS','JAX_DEFAULT_MATMUL_PRECISION','CUBLAS_WORKSPACE_CONFIG','MUJOCO_GL','MUJOCO_EGL_DEVICE_ID')},
            'goal_spec':GoalSpec().to_dict(),'pool_manifest':manifest,
            'normalization':data.transform.to_dict(),
            'versions':{p:importlib.metadata.version(p) for p in ('jax','jaxlib','flax','optax','numpy','mujoco','gymnasium')},
            'ogbench_import':str(__import__('ogbench').__file__),
            'remaining_formal_work':['calibrated local admissibility','full frozen-task scoring matrix',
                                     'AWR/score-guided proposal variants','multiseed comparison']}
    write(output/'flags.json',config)
    status={'status':'initializing','started_at':stamp(),'pid':os.getpid(),'physical_gpu':args.gpu,'last_step':0}
    write(output/'run.json',status)
    begin=time.monotonic();states=create_models(config,args.seed);samplers=Samplers(data,pool,args.seed)
    start_step=0
    if args.resume_checkpoint:
        from impls.legacy.utils.goal_checkpoints import load_resume
        states,start_step,lineage=load_resume(args.resume_checkpoint,config,states,samplers,ROOT)
        write(output/'resume.json',lineage)
        status.update(last_step=start_step,resumed_from=str(args.resume_checkpoint),resume_step=start_step)
        write(output/'run.json',status)
        print('RESUMED',json.dumps(lineage),flush=True)
    params={name:int(sum(x.size for x in jax.tree_util.tree_leaves(state.params))) for name,state in states.items()}
    write(output/'parameter_counts.json',params)
    print('GPU',jax.devices(),'PARAMETERS',params,flush=True)
    updates={'low':update_low,'mqe':update_mqe,'proposal':update_proposal}
    stream=(output/'train.csv').open('w');writer=None
    try:
        for step in range(start_step+1,args.steps+1):
            row={'step':step}
            for name in ('low','mqe','proposal'):
                batch=getattr(samplers,name)(args.batch_size)
                if step==start_step+1:
                    print('FIRST_GPU_UPDATE',name,stamp(),flush=True)
                    status.update(status='compiling_first_update',module=name);write(output/'run.json',status)
                states[name],metrics=updates[name](states[name],batch)
                metrics=jax.device_get(metrics)
                for key,value in metrics.items():
                    v=float(value)
                    if not np.isfinite(v):raise FloatingPointError(f'{name}/{key}={v} at {step}')
                    row[name+'/'+key]=v
            row['elapsed_seconds']=time.monotonic()-begin
            if step==start_step+1 or step%args.log_interval==0 or step==args.steps:
                if writer is None:writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader()
                writer.writerow(row);stream.flush()
                print(json.dumps(row),flush=True)
                status.update(status='training',last_step=step,updated_at=stamp());write(output/'run.json',status)
            if step%args.save_interval==0 or step==args.steps:
                checkpoint={'step':step,'config':config,'samplers':samplers.get_state(),
                    'models':{name:jax.device_get(flax.serialization.to_state_dict(state)) for name,state in states.items()}}
                path=output/f'checkpoint_{step:07d}.pkl';tmp=path.with_suffix('.tmp')
                with tmp.open('wb') as f:pickle.dump(checkpoint,f,pickle.HIGHEST_PROTOCOL)
                tmp.replace(path);write(output/f'checkpoint_{step:07d}.json',{'sha256':sha256(path),'step':step})
        # Reload actual serialized data and compare forward outputs, without updates.
        with (output/f'checkpoint_{args.steps:07d}.pkl').open('rb') as f:saved=pickle.load(f)
        restored={name:flax.serialization.from_state_dict(state,saved['models'][name]) for name,state in states.items()}
        s=data.normalized[data.valid_fit[:4]];u=data.normalized[data.valid_fit[:4]+1]
        for name,method in [('proposal',None),('low','policy')]:
            kwargs={} if method is None else {'method':method}
            np.testing.assert_array_equal(np.asarray(states[name](s,u,**kwargs)),np.asarray(restored[name](s,u,**kwargs)))
        # All scalar optimizer/state/constant arrays must survive serialization.
        for name in states:
            for before,after in zip(jax.tree_util.tree_leaves(flax.serialization.to_state_dict(states[name])),
                                    jax.tree_util.tree_leaves(flax.serialization.to_state_dict(restored[name]))):
                np.testing.assert_array_equal(np.asarray(before),np.asarray(after))
        write(output/'checkpoint_reload_check.json',{'all_models_optimizer_and_constants_exact':True,'forward_exact':True})
        status.update(status='probing',last_step=args.steps);write(output/'run.json',status)
        local=probes(data,states,output,args.seed,args.probes) if args.probes else None
        status.update(status='completed',completed_at=stamp(),elapsed_seconds=time.monotonic()-begin,
                      local_probes=local,all_training_metrics_finite=True,updates_this_run=args.steps-start_step)
        write(output/'run.json',status)
        print('COMPLETED',json.dumps(status),flush=True)
    except BaseException as error:
        status.update(status='failed',error=repr(error),failed_at=stamp())
        write(output/'run.json',status);raise
    finally:stream.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--cache',type=Path,default=settings.path('cache'))
    parser.add_argument('--run-root',type=Path)
    parser.add_argument('--queries',type=int,default=settings.CONFIG['training']['queries'])
    parser.add_argument('--gpu',type=int,default=settings.CONFIG['training']['gpu'])
    parser.add_argument('--seed',type=int,default=settings.CONFIG['training']['seed'])
    parser.add_argument('--steps',type=int,default=settings.CONFIG['training']['steps'])
    parser.add_argument('--batch-size',type=int,default=settings.CONFIG['training']['batch_size'])
    parser.add_argument('--width',type=int,default=settings.CONFIG['training']['width'])
    parser.add_argument('--h',type=int,default=settings.CONFIG['training']['h'])
    parser.add_argument('--l',type=int,default=settings.CONFIG['training']['l'])
    parser.add_argument('--log-interval',type=int,default=settings.CONFIG['training']['log_interval'])
    parser.add_argument('--save-interval',type=int,default=settings.CONFIG['training']['save_interval'])
    parser.add_argument('--probes',type=int,default=settings.CONFIG['training']['probes'])
    parser.add_argument('--resume-checkpoint',type=Path,help='Restore complete state into a NEW run; --steps is total target.')
    parser.add_argument('--frozen',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.prepare_only:
        _,pool,manifest=prepare(args.cache,args.queries);print(json.dumps(manifest,ensure_ascii=False));return
    if args.run_root is None:parser.error('--run-root is required for training.')
    if min(args.steps,args.batch_size,args.h,args.l,args.width,args.log_interval,args.save_interval)<1:parser.error('Positive sizes required.')
    if not args.frozen:
        gpu=gpu_inventory(args.gpu)
        with gpu_lock(gpu['uuid']):
            gpu=gpu_inventory(args.gpu)
            source=freeze_source(args.run_root,gpu)
            env=training_environment(gpu,source,args.seed)
            os.execve(sys.executable,[sys.executable,'-u',str(source/'impls/experiments'/Path(__file__).name),*sys.argv[1:],'--frozen'],env)
    if (args.run_root/'run.json').exists():raise FileExistsError('Refuse to overwrite an existing training attempt.')
    def terminated(signum,frame):raise InterruptedError(f'Received signal {signum}')
    signal.signal(signal.SIGTERM,terminated)
    try:
        data,pool,manifest=prepare(args.cache,args.queries)
        train(args,data,pool,manifest)
    except BaseException as error:
        path=args.run_root/'run.json'
        status=json.loads(path.read_text()) if path.exists() else {'pid':os.getpid(),'physical_gpu':args.gpu}
        status.update(status='failed',error=repr(error),failed_at=stamp())
        write(path,status)
        raise


if __name__=='__main__':main()
