#!/usr/bin/env python3
"""Frozen-outcome validation plus isolated MQE continuation to 200k updates."""
import argparse,csv,gc,json,os,pickle,signal,subprocess,sys,time,zipfile
from pathlib import Path
from collections import Counter
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'impls'),str(ROOT)]
import numpy as np
from impls.legacy.utils.source_layout import verify_files
from impls.legacy.utils.trajectory_data import RawData,Samplers,sha256
from impls.runtime.execution import gpu_inventory,gpu_lock,process_identity,training_environment
from impls.legacy.experiments.common import stamp, write, phase
from impls.legacy.experiments.settings import DATA, TRAIN_HASH, VALIDATION, TRAIN_RUN
from impls.legacy.evaluation.value_validation import MapReference,rollout_reference,local_probes,pair_ranking,auc
from impls.legacy.experiments import settings as settings
OLD=settings.run('base_evaluation')


def prepare(root):
    from impls.legacy.evaluation.goal_protocol import load_validation,build_tasks
    data=RawData(DATA,expected_hash=TRAIN_HASH);val=load_validation(VALIDATION)
    tasks=build_tasks(val,data,seed=2026111117,total_per_band=20,max_per_episode=4,require_xy_active=True)
    if len(tasks)!=80:raise ValueError('Could not fill frozen 80-task design.')
    free=sorted(data.distances);maze=np.ones((max(free)//data.ncols+2,data.ncols),int)
    for node in free:maze[node//data.ncols,node%data.ncols]=0
    keys=[];commands=[];indices=[]
    for src in free:
        sy,sx=divmod(src,data.ncols)
        for dst in sorted(data.adjacency.get(src,())):
            dy,dx=divmod(dst,data.ncols);center=np.array([dx*4-4,dy*4-4]);direction=np.array([dx-sx,dy-sy],float)
            choices=data.fit_frames[data.cells[data.fit_frames]==dst]
            velocity=data.obs[choices,15:17];cos=velocity@direction/np.maximum(np.linalg.norm(velocity,axis=1),.1)
            cost=np.sum((data.obs[choices,:2]-center)**2,axis=1)+.4*(1-cos)+.1*np.abs(data.obs[choices,2]-.5)
            chosen=int(choices[np.argmin(cost)]);keys.append([sy,sx,dy,dx]);commands.append(data.obs[chosen]);indices.append(chosen)
    reference=MapReference(maze,keys,commands)
    for a,dist in reference.distances.items():
        for b,d in dist.items():
            if d==1 and (*a,*b) not in reference.commands:raise ValueError('Missing observed reference edge.')
    teacher=[]
    for task in tasks:
        span=min(50,task['goal_index']-task['start_index'])
        offsets=np.maximum(1,np.rint(np.linspace(max(1,min(10,span)),span,4)).astype(int))
        teacher.append(val.obs[task['start_index']+offsets])
        task['teacher_offsets']=offsets.tolist()
    rng=np.random.default_rng(2026111118)
    g=rng.integers(0,len(val.obs),1024);u=rng.integers(0,len(val.obs),(1024,8))
    geom_g=val.obs[g];geom_u=val.obs[u]
    map_cost=np.array([[reference.distance(x,goal) for x in candidates] for candidates,goal in zip(geom_u,geom_g)])
    if not np.isfinite(map_cost).all():raise ValueError('Real validation state outside connected fitted map.')
    euclidean=np.linalg.norm(geom_u[:,:,:2]-geom_g[:,None,:2],axis=-1)
    np.savez_compressed(root/'banks.npz',teacher=np.asarray(teacher),geom_u=geom_u,geom_g=geom_g,
        geom_map_cost=map_cost,geom_euclidean=euclidean,geom_goal_episode=val.frame_episode[g],
        reference_maze=maze,reference_edge_keys=np.asarray(keys),reference_commands=np.asarray(commands),reference_raw_indices=indices)
    write(root/'tasks.json',{'tasks':list(tasks),'summary':tasks.summary})
    checkpoints={str(seed):str(TRAIN_RUN/f'seed_{seed:03d}'/'checkpoint_0100000.pkl') for seed in (0,1)}
    from impls.legacy.experiments.common import snapshot
    hashes=snapshot(root, archive_name='source.zip')
    protocol={'created_at':stamp(),'task_count':80,'per_band':20,'success':'XY <= 0.5m','candidate_families':['teacher_real_future_4','frozen_HRM_4'],
        'first_leg_budget':25,'global_budget':2000,'local_probe_budget':100,'reference_replan_interval':25,
        'reference':'Privileged fixed map routing reconstructed from fit observations plus real fitted state commands; low actor frozen at100k. Not learned-policy deployment and not an optimal-value oracle.',
        'Q_ground_truth':'execute each candidate from identical start for min(25, local XY hit, global XY hit), then identical reference continuation; success first, then restricted time; time differences<5 steps treated as ties',
        'high_value_ground_truth':'real teacher candidate nominal states restored directly, same reference to goal; fixed-policy costs, not optimal nominal-state truth',
        'geometry':'1024 goals x8 real validation states, geodesic cell distance; pair gaps>=2, Euclidean-conflict subset separate; position-only proxy',
        'checkpoints':checkpoints,'checkpoint_sha256':{s:sha256(p) for s,p in checkpoints.items()},
        'historical_steps':[20000,60000,100000],'new_steps':[150000,200000],'train_only':'mqe',
        'target_steps':200000,'batch_size':256,'freeze':['low actor','low value','HRM proposal','evaluation tasks','candidates','reference policy'],
        'baselines':['Euclidean distance','privileged grid distance','existing low value at100k (not training-matched to MQE)','rho-only','random candidate expectation','best observed candidate'],
        'gates':'report numerical/XY-active/positive-rho raw pool and original support/envelope/rho>=.1 pool separately; no hard map oracle filtering in learned scores',
        'source_files':hashes,'bank_sha256':sha256(root/'banks.npz'),'tasks_sha256':sha256(root/'tasks.json'),
        'data_sha256':data.sha,'validation_sha256':val.sha,'envelope':json.loads((OLD/'protocol.json').read_text())['fit_only_envelope'],
        'interpretation':'two-seed exploratory validation; actual outcomes conditional on fixed reference policy, unavailable comparisons remain ties; no validation data in continued gradients',
        'reference_paper':'https://arxiv.org/html/2511.07730v3'}
    write(root/'protocol.json',protocol)


def make_candidates(policy,tasks,teacher):
    from impls.legacy.evaluation.goal_planning import proposal_keys
    s=np.asarray([t['initial'] for t in tasks]);g=np.asarray([t['goal'] for t in tasks])
    keys=proposal_keys(policy.seed,[t['task_id'] for t in tasks],np.zeros(len(tasks),int))
    generated,legal,meta=policy.proposals(s,g,keys,.1,k=4)
    return np.concatenate([teacher,generated],axis=1)


def get_outcomes(policy,tasks,candidates,reference,root):
    flat_tasks=[];commands=[]
    for task,bank in zip(tasks,candidates):
        for cid,u in enumerate(bank):
            flat_tasks.append(dict(task_id=task['task_id'],source_episode=task['source_episode'],band=task['band'],
                                   candidate_id=cid,family='teacher' if cid<4 else 'hrm',initial=task['initial'],goal=task['goal'],reset_seed=task['reset_seed']))
            commands.append(u)
    phase(root,'reference_baseline',done=0,total=len(tasks))
    baseline,btr=rollout_reference(policy,tasks,reference,progress=lambda d,n:phase(root,'reference_baseline',done=d,total=n))
    write(root/'baseline.json',baseline)
    phase(root,'counterfactual_candidates',done=0,total=len(flat_tasks))
    outcomes,otr=rollout_reference(policy,flat_tasks,reference,np.asarray(commands),progress=lambda d,n:phase(root,'counterfactual_candidates',done=d,total=n))
    write(root/'outcomes.json',outcomes)
    nominal=[]
    for task,bank in zip(tasks,candidates):
        for cid in range(4):nominal.append(dict(task_id=task['task_id'],source_episode=task['source_episode'],band=task['band'],candidate_id=cid,
             initial=bank[cid].tolist(),goal=task['goal'],reset_seed=task['reset_seed']))
    phase(root,'nominal_real_candidates',done=0,total=len(nominal))
    nominal_results,ntr=rollout_reference(policy,nominal,reference,progress=lambda d,n:phase(root,'nominal_real_candidates',done=d,total=n))
    write(root/'nominal_outcomes.json',nominal_results)
    probes=local_probes(policy,flat_tasks,np.asarray(commands),progress=lambda d,n:phase(root,'local_candidate_probes',done=d,total=n))
    write(root/'local_outcomes.json',probes)
    packed={f'{kind}_{key}':value for kind,tr in [('baseline',btr),('counterfactual',otr),('nominal',ntr)] for key,value in tr.items()}
    np.savez_compressed(root/'traces.npz',**packed)
    return outcomes,nominal_results,probes


def score_checkpoint(policy,critic,bank,tasks,candidates,reference,outcomes,nominal,local,step,root):
    import jax
    # State is a dynamic JIT argument: swapping checkpoints cannot retain a stale captured critic.
    from impls.legacy.evaluation.value_validation import pair_ranking
    @jax.jit
    def distance(state,s,g):return state(s,g,method='distance').mean(0)
    @jax.jit
    def low_value(state,s,g):return state(s,g,method='value').mean(0)
    def evaluate(fn,state,s,g):
        s=policy.transform.encode(s);g=policy.transform.encode(g);result=[]
        for offset in range(0,len(s),256):
            ss,gg=s[offset:offset+256],g[offset:offset+256];n=len(ss)
            if n<256:ss=np.concatenate([ss,np.repeat(ss[-1:],256-n,0)]);gg=np.concatenate([gg,np.repeat(gg[-1:],256-n,0)])
            result.append(np.asarray(fn(state,ss,gg))[:n])
        return np.concatenate(result)
    from impls.legacy.utils.goal_spec import errors
    gu=bank['geom_u'];gg=bank['geom_g'];nc=len(gu)
    gd=evaluate(distance,critic,gu.reshape(-1,29),np.repeat(gg,8,axis=0)).reshape(nc,8)
    gl=evaluate(low_value,policy.states['low'],gu.reshape(-1,29),np.repeat(gg,8,axis=0)).reshape(nc,8)
    geo={name:pair_ranking(score,bank['geom_map_cost'],min_gap=2.) for name,score in [('mqe',-gd),('euclidean',-bank['geom_euclidean']),('low_value_100k',gl)]}
    # Only pairs for which Euclidean distance prefers the wrong map route.
    conflicts={name:[] for name in ('mqe','low_value_100k')}
    for i in range(nc):
        for a in range(8):
            for b in range(a+1,8):
                md=bank['geom_map_cost'][i,b]-bank['geom_map_cost'][i,a]
                ed=bank['geom_euclidean'][i,b]-bank['geom_euclidean'][i,a]
                if abs(md)>=2 and md*ed<0:
                    for name,scores in [('mqe',-gd),('low_value_100k',gl)]:
                        sd=scores[i,a]-scores[i,b];conflicts[name].append((i,.5 if sd==0 else float(sd*md>0)))
    conflict_summary={name:{'pairs':len(values),'accuracy':float(np.mean([v for i,v in values])) if values else None} for name,values in conflicts.items()}
    n=len(tasks);s=np.asarray([t['initial'] for t in tasks]);g=np.asarray([t['goal'] for t in tasks])
    rem=evaluate(distance,critic,candidates.reshape(-1,29),np.repeat(g,8,0)).reshape(n,8)
    base=evaluate(distance,critic,s,g)
    low=evaluate(low_value,policy.states['low'],np.repeat(s,8,0),candidates.reshape(-1,29)).reshape(n,8)
    low_remaining=evaluate(low_value,policy.states['low'],candidates.reshape(-1,29),np.repeat(g,8,0)).reshape(n,8)
    rho=np.clip(1+.01*low,0,1);delta=base[:,None]-rem
    active=np.linalg.norm(candidates[:,:,:2]-s[:,None,:2],axis=-1)>.5
    finite=np.isfinite(candidates).all(-1)&np.isfinite(rem)&np.isfinite(rho)&(np.linalg.norm(candidates[:,:,3:7],axis=-1)>1e-6)
    _,support,_=policy.transform.decode(policy.transform.encode(candidates))
    envelope=np.asarray(json.loads((root.parent/'protocol.json').read_text())['envelope'])
    gate=finite&active&support&np.all(errors(s[:,None],candidates)<=envelope,axis=-1)&(rho>=.1)
    safe=np.where(rho>0,rho,1.)
    map_remaining=np.array([[reference.distance(u,goal) for u in us] for us,goal in zip(candidates,g)])
    scorer={'Q0':-rem,'Q1':np.log(.995)/np.log(.99)*np.log(safe)-rem,'Q2':rho**2*delta,
            'signed':np.where(delta>=0,rho**2*delta,delta/safe**2),'rho_only':rho,
            'euclidean':-np.linalg.norm(candidates[:,:,:2]-g[:,None,:2],axis=-1),
            'grid_reference':-np.where(np.isfinite(map_remaining),map_remaining,1e6)}
    costs=np.asarray([r['restricted_steps'] for r in outcomes]).reshape(n,8);success=np.asarray([r['success'] for r in outcomes]).reshape(n,8)
    Q={}
    for family,sl in [('teacher',slice(0,4)),('hrm',slice(4,8))]:
        Q[family]={}
        for mode,valid in [('raw_active',finite&active&(rho>0)),('common_gate',gate)]:
            Q[family][mode]={name:pair_ranking(score[:,sl],costs[:,sl],valid[:,sl],successes=success[:,sl]) for name,score in scorer.items()}
    nomcost=np.asarray([r['restricted_steps'] for r in nominal]).reshape(n,4);nomsuccess=np.asarray([r['success'] for r in nominal]).reshape(n,4)
    H={name:pair_ranking(score[:,:4],nomcost,finite[:,:4],successes=nomsuccess) for name,score in [('mqe',-rem),('low_value_100k',low_remaining),('euclidean',scorer['euclidean']),('grid_reference',scorer['grid_reference'])]}
    local_report={}
    for family,sl in [('teacher',slice(0,4)),('hrm',slice(4,8))]:
        rr=np.asarray(local,dtype=object).reshape(n,8)[:,sl].ravel();pred=rho[:,sl].ravel();keep=(finite&active)[:,sl].ravel()
        full=np.array([r['full_hit_100'] for r in rr]);xy=np.array([r['xy_hit_100'] for r in rr]);xy25=np.array([r['xy_hit_25'] for r in rr])
        lo=np.array([.99**r['first_full_step'] if r['full_hit_100'] else 0 for r in rr]);hi=lo+(~full)*.99**101
        local_report[family]={'n':int(keep.sum()),'rho_mean':float(pred[keep].mean()),'full_rate_100':float(full[keep].mean()),
            'xy_rate_100':float(xy[keep].mean()),'xy_rate_25':float(xy25[keep].mean()),
            'rho_auc_full100':auc(pred[keep],full[keep]),'rho_auc_xy25':auc(pred[keep],xy25[keep]),
            'discounted_full_mean_lower':float(lo[keep].mean()),'discounted_full_mean_upper':float(hi[keep].mean())}
    result={'step':step,'geometry':geo,'euclidean_conflict':conflict_summary,'nominal_high_value':H,'Q':Q,
            'local_value':local_report,'candidate_gate_coverage':{'teacher':float(gate[:,:4].mean()),'hrm':float(gate[:,4:].mean())}}
    write(root/f'scores_{step:07d}.json',result)
    np.savez_compressed(root/f'predictions_{step:07d}.npz',geometry_high=gd,remaining=rem,baseline=base,low=low,rho=rho,gate=gate,
                        **{f'score_{k}':v for k,v in scorer.items()})
    return result


def worker(args):
    import flax.serialization,jax
    from impls.legacy.evaluation.goal_planning import FrozenPolicy,make_env
    from impls.legacy.agents.goal_planning import update_mqe
    root=args.run_root;root.mkdir(exist_ok=False);protocol=json.loads((args.campaign_root/'protocol.json').read_text())
    verify_files(ROOT, protocol['source_files'])
    if sha256(args.campaign_root/'banks.npz')!=protocol['bank_sha256']:raise ValueError('Changed frozen bank.')
    checkpoint=Path(protocol['checkpoints'][str(args.worker)])
    if sha256(checkpoint)!=protocol['checkpoint_sha256'][str(args.worker)]:raise ValueError('Changed original checkpoint.')
    phase(root,'initialize',seed=args.worker);policy=FrozenPolicy(checkpoint)
    with np.load(args.campaign_root/'banks.npz') as z:bank={k:z[k] for k in z.files}
    tasks=json.loads((args.campaign_root/'tasks.json').read_text())['tasks']
    reference=MapReference(bank['reference_maze'],bank['reference_edge_keys'],bank['reference_commands'])
    env=make_env();np.testing.assert_array_equal(reference.maze,env.unwrapped.maze_map);env.close()
    candidates=make_candidates(policy,tasks,bank['teacher']);np.savez_compressed(root/'candidates.npz',states=candidates)
    outcomes,nominal,local=get_outcomes(policy,tasks,candidates,reference,root)
    template=policy.states['mqe']
    for step in protocol['historical_steps']:
        path=TRAIN_RUN/f'seed_{args.worker:03d}'/f'checkpoint_{step:07d}.pkl'
        if sha256(path)!=json.loads(path.with_suffix('.json').read_text())['sha256']:raise ValueError('Historical checkpoint digest mismatch.')
        with path.open('rb') as f:saved=pickle.load(f)
        critic=flax.serialization.from_state_dict(template,saved['models']['mqe'])
        if int(critic.step)!=step+1:raise ValueError('Critic step mismatch.')
        phase(root,'score_frozen_outcomes',step=step)
        score_checkpoint(policy,critic,bank,tasks,candidates,reference,outcomes,nominal,local,step,root)
    # Continue only original MQE, preserving its optimizer and exact sampling stream.
    with checkpoint.open('rb') as f:saved=pickle.load(f)
    critic=flax.serialization.from_state_dict(template,saved['models']['mqe'])
    data=RawData(DATA,expected_hash=TRAIN_HASH);samplers=Samplers(data,None,args.worker)
    samplers.set_state(saved['samplers']);del saved;gc.collect()
    begin=time.monotonic();writer=None
    with (root/'critic_training.csv').open('w') as stream:
        for step in range(100001,protocol['target_steps']+1):
            critic,metrics=update_mqe(critic,samplers.mqe(256))
            metrics={k:float(v) for k,v in jax.device_get(metrics).items()}
            if not all(np.isfinite(v) for v in metrics.values()):raise FloatingPointError(f'Nonfinite MQE at{step}.')
            if step==100001 or step%1000==0:
                row={'step':step,'elapsed_seconds':time.monotonic()-begin,**metrics}
                if writer is None:writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader()
                writer.writerow(row);stream.flush();phase(root,'critic_only_training',step=step,elapsed_seconds=row['elapsed_seconds'],critic_loss=metrics['critic_loss'])
            if step in protocol['new_steps']:
                path=root/f'critic_{step:07d}.pkl';tmp=path.with_suffix('.tmp')
                payload={'step':step,'critic':jax.device_get(flax.serialization.to_state_dict(critic)),
                    'sampler_mqe':samplers.rngs['mqe'].bit_generator.state,'source_checkpoint':str(checkpoint),
                    'source_sha256':protocol['checkpoint_sha256'][str(args.worker)],'config':policy.config,'scope':'MQE-only continuation; other models frozen100k'}
                with tmp.open('wb') as f:pickle.dump(payload,f,pickle.HIGHEST_PROTOCOL)
                tmp.replace(path);write(path.with_suffix('.json'),{'step':step,'sha256':sha256(path)})
                phase(root,'score_frozen_outcomes',step=step)
                score_checkpoint(policy,critic,bank,tasks,candidates,reference,outcomes,nominal,local,step,root)
    status=json.loads((root/'run.json').read_text());status.update(status='completed',completed_at=stamp(),last_step=protocol['target_steps']);write(root/'run.json',status)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--campaign-root',type=Path,required=True)
    parser.add_argument('--run-root',type=Path);parser.add_argument('--worker',type=int,choices=[0,1]);parser.add_argument('--gpu',type=int,default=settings.CONFIG['training']['gpu'])
    parser.add_argument('--frozen',action='store_true',help=argparse.SUPPRESS);args=parser.parse_args()
    def stop(signum,frame):raise InterruptedError(f'Signal{signum}')
    signal.signal(signal.SIGTERM,stop)
    if args.worker is not None:
        try:worker(args)
        except BaseException as error:
            if args.run_root.exists():write(args.run_root/'run.json',{'status':'failed','error':repr(error),'pid':os.getpid(),'failed_at':stamp()})
            raise
        return
    gpu=gpu_inventory(args.gpu,min_free_mib=12000)
    with gpu_lock(gpu['uuid']):
        gpu=gpu_inventory(args.gpu,min_free_mib=12000);root=args.campaign_root.resolve();root.mkdir(parents=True,exist_ok=False)
        write(root/'campaign.json',{'status':'preparing','pid':os.getpid(),'created_at':stamp()});prepare(root);jobs=[]
        from impls.legacy.experiments.common import extract_snapshot
        source=extract_snapshot(root/'source.zip', root/'source')
        script=source/'impls/legacy/experiments/validate_values.py'
        try:
            for seed in (0,1):
                gpu_inventory(args.gpu,[j['identity'] for p,j in jobs],min_free_mib=6000);target=root/f'seed_{seed:03d}'
                cmd=[sys.executable,'-u',str(script),'--campaign-root',str(root),'--run-root',str(target),'--worker',str(seed),'--gpu',str(args.gpu),'--frozen']
                with (root/f'seed_{seed:03d}.log').open('xb') as f:p=subprocess.Popen(cmd,cwd=source,env=training_environment(gpu,source,seed),stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                jobs.append((p,{'seed':seed,'pid':p.pid,'run_root':str(target),'identity':process_identity(p.pid,script,target)}))
            while True:
                for p,j in jobs:
                    path=Path(j['run_root'])/'run.json';j['run']=json.loads(path.read_text()) if path.exists() else {'status':'starting'};j['exit_code']=p.poll()
                done=all(p.poll() is not None for p,j in jobs)
                status='completed' if done and all(p.returncode==0 and j['run'].get('status')=='completed' for p,j in jobs) else 'failed' if done else 'running'
                write(root/'campaign.json',{'status':status,'pid':os.getpid(),'gpu':gpu,'updated_at':stamp(),'workers':[j for p,j in jobs]})
                if done:break
                time.sleep(5)
            if status!='completed':raise RuntimeError('Validation worker failed.')
        except BaseException:
            for p,j in jobs:
                if p.poll() is None:p.terminate()
            deadline=time.monotonic()+30
            for p,j in jobs:
                try:p.wait(timeout=max(.01,deadline-time.monotonic()))
                except subprocess.TimeoutExpired:p.kill();p.wait()
            raise


if __name__=='__main__':main()
