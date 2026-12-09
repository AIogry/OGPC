"""Read-only parameter swaps diagnose the value-to-policy representation interface."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys

from impls.runtime.artifacts import worker_source, worker_pythonpath, verify_study_sources
from impls.runtime.artifacts import read, write, sha, stamp, plain

PROJECT=Path(__file__).resolve().parents[3]
FILES=['scripts/legacy/navigation/navigation.py','impls/legacy/experiments/baseline_interface_audit.py','impls/runtime/sources.py', 'impls/runtime/artifacts.py',
       'docs/experiments/baseline_interface_audit_20261117.md']


def prepare(root,output):
    output.mkdir(parents=True,exist_ok=False)
    models=[r['id'] for r in read(root/'inventory.json')['selected'] if r['method'] in ('hiql','ota','coghp') and r['seed']==0]
    if len(models)!=9:raise ValueError('Expected three methods and three bodies at seed0')
    for rel in FILES:
        dst=output/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(PROJECT/rel,dst)
    write(output/'source_manifest.json',{rel:sha(output/'source'/rel) for rel in FILES})
    write(output/'protocol.json',{'registered_at':stamp(),'root':str(root),'models':models,
        'checkpoint_step':25000,'arm':'value_then_actor','evaluation_split':'pilot',
        'queries_per_trajectory_set':256,'selection':'Uniformly spaced pre-action indices over the concatenated native and value-only25k saved trajectories,256 each. No outcome-based selection.',
        'variants':['original','value_only_25k','midpoint_original_goal_rep','original_midpoint_goal_rep'],
        'resources':'One CPU worker,2cores; no training updates or new environment rollouts. Existing recorded states only.',
        'scope':'Diagnoses whether a frozen actor changes behavior through the shared goal encoder. Does not estimate task performance of a transplanted model.'})


def ready(root,model):
    ids=[f'train__{model}__value_then_actor',f'eval__{model}__native__pilot',
         f'eval__{model}__value_then_actor__pilot_25000',f'eval__{model}__value_then_actor__pilot_50000']
    return all((root/'jobs'/ident/'status.json').exists() and read(root/'jobs'/ident/'status.json')['status']=='completed' for ident in ids)


def worker(output,model):
    import numpy as np
    import flax.serialization
    from flax.core import FrozenDict
    from impls.runtime.artifacts import policy_for
    cfg=read(output/'protocol.json');root=Path(cfg['root']);out=output/'jobs'/model;out.mkdir(parents=True,exist_ok=False)
    p=policy_for(root,model,platform='cpu');original=p.agent
    cp=root/'jobs'/f'train__{model}__value_then_actor'/'checkpoint_25000.pkl';meta=read(cp.with_suffix('.json'))
    if sha(cp)!=meta['sha256'] or meta['original_checkpoint_sha256']!=p.record['checkpoint_sha256']:
        raise ValueError('Interface audit checkpoint lineage differs')
    with cp.open('rb') as f:payload=pickle.load(f)
    if plain(dict(original.config))!=plain(payload['agent_config']):raise ValueError('Actor configuration changed')
    midpoint=p.jax.device_put(flax.serialization.from_state_dict(original,payload['agent']))
    deltas={}
    for name in original.network.params:
        before=p.jax.tree_util.tree_leaves(original.network.params[name]);after=p.jax.tree_util.tree_leaves(midpoint.network.params[name])
        deltas[name]=max(float(np.max(np.abs(np.asarray(a)-np.asarray(b)))) for a,b in zip(before,after))
    if any(value!=0. for name,value in deltas.items() if 'actor' in name):raise ValueError('Actor was not frozen at value-only midpoint')
    if 'modules_goal_rep' not in deltas:raise ValueError('No shared goal encoder')

    def swapped(agent,other):
        params=agent.network.params
        params=params.copy({'modules_goal_rep':other.network.params['modules_goal_rep']}) if isinstance(params,FrozenDict) else {**params,'modules_goal_rep':other.network.params['modules_goal_rep']}
        return agent.replace(network=agent.network.replace(params=params))
    variants={'original':original,'value_only_25k':midpoint,
              'midpoint_original_goal_rep':swapped(midpoint,original),'original_midpoint_goal_rep':swapped(original,midpoint)}
    budget=int(p.env.spec.max_episode_steps)
    @p.jax.jit
    def keys(seed):
        def step(key,_):
            next_key,action_key=p.jax.random.split(key);return next_key,action_key
        return p.jax.lax.scan(step,p.jax.random.PRNGKey(seed),None,length=budget)[1]
    states=[];goals=[];rng=[];recorded=[];ledger=[];record_sets=[];digests={}
    for source,suffix in [('original','native__pilot'),('value_only_25k','value_then_actor__pilot_25000')]:
        folder=root/'jobs'/f'eval__{model}__{suffix}';records=read(folder/'records.json');record_sets.append(records)
        digests[source]={'records':sha(folder/'records.json'),'trajectories':sha(folder/'trajectories.npz')}
        with np.load(folder/'trajectories.npz') as z:
            ao=z['action_offsets'];oo=z['observation_offsets'];actions=z['actions'];observations=z['observations']
            selected=np.linspace(0,len(actions)-1,cfg['queries_per_trajectory_set'],dtype=np.int64)
            if len(set(selected))!=len(selected):raise ValueError('Insufficient unique recorded states')
            cache={}
            for index in selected:
                ep=int(np.searchsorted(ao,index,side='right')-1);t=int(index-ao[ep]);record=records[ep]
                if ep not in cache:cache[ep]=np.asarray(keys(np.uint32(record['actor_seed'])))
                states.append(observations[int(oo[ep])+t]);goals.append(record['policy_goal']);rng.append(cache[ep][t]);recorded.append(actions[index])
                ledger.append({'source':source,'task':record['task'],'episode':record['episode'],'step':t,'action_index':int(index)})
    states=np.asarray(states,np.float32);goals=np.asarray(goals,np.float32);rng=np.asarray(rng,np.uint32);recorded=np.asarray(recorded)
    predictions={}
    for name,agent in variants.items():
        p.agent=agent
        predictions[name]=np.concatenate([p.actions(states[i:i+16],goals[i:i+16],rng[i:i+16]) for i in range(0,len(states),16)])
    n=cfg['queries_per_trajectory_set']
    if not np.array_equal(predictions['original'][:n],recorded[:n]) or not np.array_equal(predictions['value_only_25k'][n:],recorded[n:]):
        raise ValueError('Original/midpoint inference does not reproduce selected recorded actions')
    def difference(left,right):
        delta=predictions[left]-predictions[right]
        return {'max_abs':float(np.max(np.abs(delta))),'rmse':float(np.sqrt(np.mean(delta**2))),
                'bitwise_equal_rows':int(np.all(predictions[left]==predictions[right],axis=-1).sum()),'queries':len(delta)}
    checks={
        'midpoint_vs_original':difference('value_only_25k','original'),
        'restore_goal_rep_vs_original':difference('midpoint_original_goal_rep','original'),
        'transplant_goal_rep_vs_midpoint':difference('original_midpoint_goal_rep','value_only_25k')}
    final=read(root/'jobs'/f'eval__{model}__value_then_actor__pilot_50000'/'records.json');record_sets.append(final)
    reference={(r['task'],r['episode']):r for r in record_sets[0]};rates=[]
    for name,records in zip(('original','value_only_25k','actor_adapted_50k'),record_sets):
        if {(r['task'],r['episode']) for r in records}!=set(reference):raise ValueError('Outcome cases differ')
        for record in records:
            old=reference[(record['task'],record['episode'])]
            if any(record[k]!=old[k] for k in ('initial_state','goal','env_seed','actor_seed')):raise ValueError('Unpaired outcomes')
        rates.append({'condition':name,'episodes':len(records),'success':sum(r['success'] for r in records)/len(records),
                      'rescued':sum(r['success'] and not reference[(r['task'],r['episode'])]['success'] for r in records),
                      'harmed':sum(not r['success'] and reference[(r['task'],r['episode'])]['success'] for r in records)})
    p.agent=original;p.env.close()
    write(out/'queries.json',ledger)
    write(out/'summary.json',{'passed':True,'verified_at':stamp(),'model':model,'method':p.method,'environment':p.record['env'],
        'seed':p.record['seed'],'checkpoint_sha256':meta['sha256'],'original_checkpoint_sha256':p.record['checkpoint_sha256'],
        'records_sha256':digests,'queries_sha256':sha(out/'queries.json'),'parameter_max_changes':deltas,
        'action_comparisons':checks,'paired_observed_outcomes':rates,
        'scope':cfg['scope'],'native_and_midpoint_saved_actions_bitwise_reproduced':True})


def execute(output):
    lock=(output/'launcher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    verify_study_sources(output)
    cfg=read(output/'protocol.json');root=Path(cfg['root']);cores=sorted(os.sched_getaffinity(0))[2::6][:2]
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID='1',PYTHONPATH=worker_pythonpath())
    (output/'logs').mkdir(exist_ok=True)
    for model in cfg['models']:
        folder=output/'jobs'/model
        if (folder/'summary.json').exists():continue
        if not ready(root,model):continue
        if folder.exists():raise RuntimeError('Review incomplete interface audit before resuming: '+model)
        command=['taskset','-c',','.join(map(str,cores)),sys.executable,'-u',str(worker_source()/'scripts/legacy/navigation/navigation.py'),
                 'audit-value-interface','worker','--output',str(output),'--model',model]
        with (output/'logs'/f'{model}.log').open('xb') as log:
            proc=subprocess.Popen(command,cwd=worker_source(),env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            write(output/'launcher.json',{'status':'running','updated_at':stamp(),'pid':os.getpid(),'worker_pid':proc.pid,'model':model})
            if proc.wait()!=0:raise RuntimeError('Interface audit failed: '+model)
    rows=[read(output/'jobs'/m/'summary.json') for m in cfg['models'] if (output/'jobs'/m/'summary.json').exists()]
    remaining=[m for m in cfg['models'] if not (output/'jobs'/m/'summary.json').exists()]
    write(output/'summary.json',{'updated_at':stamp(),'completed_models':len(rows),'remaining_models':remaining,
        'passed':not remaining and all(r['passed'] for r in rows),'rows':rows,'scope':cfg['scope']})
    write(output/'launcher.json',{'status':'partially_completed' if remaining else 'completed','updated_at':stamp(),
        'remaining_models':remaining,'live':None,'note':'Finite pass over currently ready models; resume execute after remaining registered checkpoints finish.'})


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','execute','worker'])
    parser.add_argument('--root',type=Path);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--model')
    args=parser.parse_args()
    if args.action=='prepare':prepare(args.root,args.output)
    elif args.action=='execute':execute(args.output)
    else:worker(args.output,args.model)


if __name__=='__main__':main()
