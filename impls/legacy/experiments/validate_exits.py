#!/usr/bin/env python3
"""Supplementary actual exit-choice test; no learning, original results unchanged."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
import sys,json,pickle,subprocess,signal,time
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'impls'),str(ROOT)]
import numpy as np
from impls.legacy.utils.trajectory_data import sha256
from impls.runtime.execution import gpu_inventory,gpu_lock,process_identity,training_environment
from impls.legacy.evaluation.value_validation import MapReference,rollout_reference,pair_ranking
from impls.legacy.experiments.common import write, stamp, snapshot, extract_snapshot
from impls.legacy.utils.source_layout import verify_files
from impls.legacy.experiments import settings as settings
CAMPAIGN=settings.run('value_validation')


def worker(seed):
    import jax,flax.serialization
    from impls.legacy.evaluation.goal_planning import FrozenPolicy
    from impls.legacy.utils.goal_spec import errors
    protocol=json.loads((CAMPAIGN/'protocol.json').read_text());folder=CAMPAIGN/f'seed_{seed:03d}'
    registered=json.loads((CAMPAIGN/'exit_protocol.json').read_text())
    files=registered.get('source_files') or {'scripts/run_exit_value_diagnostic.py': registered['source_script_sha256']}
    verify_files(ROOT,files)
    if (folder/'exit_diagnostic.json').exists():raise FileExistsError('Exit diagnosis already exists.')
    tasks=[t for t in json.loads((CAMPAIGN/'tasks.json').read_text())['tasks'] if t['band']!='same']
    with np.load(CAMPAIGN/'banks.npz') as z:ref=MapReference(z['reference_maze'],z['reference_edge_keys'],z['reference_commands'])
    policy=FrozenPolicy(Path(protocol['checkpoints'][str(seed)]));n=len(tasks)
    candidates=np.zeros((n,4,29),np.float32);available=np.zeros((n,4),bool);flat=[];commands=[];locations=[]
    for i,t in enumerate(tasks):
        candidates[i]=np.asarray(t['initial']);src=ref.cell(t['initial'],True)
        neighbors=sorted(k for k,d in ref.distances[src].items() if d==1)
        for j,dst in enumerate(neighbors):
            u=ref.commands[(*src,*dst)];candidates[i,j]=u;available[i,j]=True
            flat.append({**t,'candidate_id':j,'query_index':i,'source_cell':list(src),'candidate_cell':list(dst)})
            commands.append(u);locations.append((i,j))
    outcomes,traces=rollout_reference(policy,flat,ref,np.asarray(commands),progress=lambda d,n:print(json.dumps({'seed':seed,'stage':'exit_choices','done':d,'total':n}),flush=True))
    np.savez_compressed(folder/'exit_traces.npz',**traces)
    costs=np.full((n,4),2000.);success=np.zeros((n,4),bool)
    for r,(i,j) in zip(outcomes,locations):costs[i,j]=r['restricted_steps'];success[i,j]=r['success']
    s=np.asarray([t['initial'] for t in tasks]);g=np.asarray([t['goal'] for t in tasks])
    low,_,_=policy.values(s,candidates,g);rho=np.clip(1+.01*low,0,1);safe=np.where(rho>0,rho,1.)
    active=np.linalg.norm(candidates[:,:,:2]-s[:,None,:2],axis=-1)>.5
    _,legal,_=policy.transform.decode(policy.transform.encode(candidates))
    raw=available&active&(rho>0);gate=raw&legal&np.all(errors(s[:,None],candidates)<=np.asarray(protocol['envelope']),axis=-1)&(rho>=.1)
    @jax.jit
    def dist(state,a,b):return state(a,b,method='distance').mean(0)
    def pred(state,a,b):
        aa=policy.transform.encode(a);bb=policy.transform.encode(b);return np.asarray(dist(state,aa,bb))
    result={'seed':seed,'purpose':'post-hoc true neighboring-exit candidate diagnosis, separately registered before its outcomes; not learned planner performance',
            'task_ids':[t['task_id'] for t in tasks],'source_episodes':[t['source_episode'] for t in tasks],
            'candidates':candidates.tolist(),'available':available.tolist(),'outcomes':outcomes,'steps':{}}
    for step in (100000,200000):
        path=Path(protocol['checkpoints'][str(seed)]) if step==100000 else folder/'critic_0200000.pkl'
        if sha256(path)!=json.loads(path.with_suffix('.json').read_text())['sha256']:raise ValueError('Checkpoint checksum mismatch.')
        with path.open('rb') as f:p=pickle.load(f)
        state=flax.serialization.from_state_dict(policy.states['mqe'],p['models']['mqe'] if step==100000 else p['critic'])
        remaining=pred(state,candidates.reshape(-1,29),np.repeat(g,4,0)).reshape(n,4);baseline=pred(state,s,g);delta=baseline[:,None]-remaining
        scores={'Q0':-remaining,'Q1':np.log(.995)/np.log(.99)*np.log(safe)-remaining,'Q2':rho**2*delta,
                'signed':np.where(delta>=0,rho**2*delta,delta/safe**2),'rho_only':rho,
                'euclidean':-np.linalg.norm(candidates[:,:,:2]-g[:,None,:2],axis=-1),
                'grid_reference':-np.array([[ref.distance(u,goal) for u in cc] for cc,goal in zip(candidates,g)])}
        result['steps'][str(step)]={mode:{name:pair_ranking(score,costs,valid,successes=success) for name,score in scores.items()} for mode,valid in [('raw_active',raw),('common_gate',gate)]}
    write(folder/'exit_diagnostic.json',result)
    print('COMPLETED',seed,flush=True)


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);p.add_argument('--run-root',type=Path);p.add_argument('--frozen',action='store_true');p.add_argument('--gpu',type=int,default=settings.CONFIG['training']['gpu']);args=p.parse_args()
    if args.worker is not None:return worker(args.worker)
    if (CAMPAIGN/'exit_protocol.json').exists():raise FileExistsError('Supplement already registered.')
    gpu=gpu_inventory(args.gpu,min_free_mib=8000)
    with gpu_lock(gpu['uuid']):
        files=snapshot(CAMPAIGN,archive_name='exit_source.zip')
        source=extract_snapshot(CAMPAIGN/'exit_source.zip',CAMPAIGN/'exit_source')
        script=source/'impls/legacy/experiments/validate_exits.py'
        write(CAMPAIGN/'exit_protocol.json',{'created_at':stamp(),'scope':'post-hoc follow-up to check true directional choices rather than only temporal offsets',
            'tasks':'same original near/middle/far tasks,60 perseed','candidates':'all adjacent free-cell commands from frozen reference, up to4, padded slots excluded',
            'execution':'same25-step first leg plus fixed reference to2000','checkpoints':[100000,200000],'no_training':True,
            'source_files':files,'source_script_sha256':sha256(__file__),'main_protocol_sha256':sha256(CAMPAIGN/'protocol.json')})
        jobs=[]
        try:
            for seed in (0,1):
                gpu_inventory(args.gpu,[j for p,j in jobs],min_free_mib=4000)
                run=CAMPAIGN/f'seed_{seed:03d}';cmd=[sys.executable,'-u',str(script),'--worker',str(seed),'--run-root',str(run),'--frozen']
                with (CAMPAIGN/f'exit_seed_{seed}.log').open('xb') as stream:
                    process=subprocess.Popen(cmd,cwd=source,env=training_environment(gpu,source,seed),stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                jobs.append((process,process_identity(process.pid,script,run)))
            while any(p.poll() is None for p,j in jobs):
                write(CAMPAIGN/'exit_status.json',{'status':'running','updated_at':stamp(),'pids':[j['pid'] for p,j in jobs]});time.sleep(5)
            success=all(p.returncode==0 for p,j in jobs)
            write(CAMPAIGN/'exit_status.json',{'status':'completed' if success else 'failed','completed_at':stamp(),'exit_codes':[p.returncode for p,j in jobs]})
            if not success:raise RuntimeError('Supplement failed; logs retained.')
        except BaseException:
            for p,j in jobs:
                if p.poll() is None:p.terminate()
            raise


if __name__=='__main__':main()
