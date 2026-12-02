#!/usr/bin/env python3
"""Bounded periodic replanning study and HRM cause probes on frozen data."""
import argparse,copy,gc,json,os,pickle,signal,subprocess,sys,time,zipfile
from pathlib import Path
from collections import Counter
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'impls'),str(ROOT)]
import numpy as np
from impls.legacy.utils.source_layout import verify_files
from impls.legacy.utils.trajectory_data import RawData,LabelPool,sha256
from impls.legacy.utils.goal_spec import StateTransform,reached,canonical
from impls.runtime.execution import gpu_inventory,gpu_lock,process_identity,training_environment
from impls.legacy.experiments.common import stamp, write, phase
from impls.legacy.experiments.settings import DATA, TRAIN_HASH, VALIDATION, TRAIN_RUN, CACHE
from impls.legacy.experiments import settings as settings
OLD=settings.run('base_evaluation')
CONDITIONS=[dict(name=f'Q1_C{c}',mode='planning',k=4,scorer=1,eta=2.,period=c) for c in (100,50,25,10)]
CONDITIONS += [dict(name='Q0_C25',mode='planning',k=4,scorer=0,eta=2.,period=25),
               dict(name='Q2_C25',mode='planning',k=4,scorer=2,eta=2.,period=25),
               dict(name='signed_C25',mode='planning',k=4,scorer=2,eta=2.,g2_form='signed_power',period=25)]


def prepare(root):
    from impls.legacy.evaluation.goal_protocol import load_validation
    train=RawData(DATA,expected_hash=TRAIN_HASH)
    with np.load(CACHE/'pool.npz') as z:fitpool=LabelPool(z['rows'],train)
    validation=load_validation(VALIDATION)
    view=object.__new__(RawData)
    view.obs=validation.obs;view.starts=validation.starts;view.ends=validation.ends;view.frame_episode=validation.frame_episode
    view.ncols=train.ncols;view.distances=train.distances
    cells=np.floor((view.obs[:,:2]+6)/4).astype(np.int32)
    view.cells=cells[:,1]*view.ncols+cells[:,0];view.core=np.max(np.abs(view.obs[:,:2]-(-4+4*cells)),1)<=1.6
    view.visit=np.zeros(len(view.obs),np.int32)
    for ep,(lo,hi) in enumerate(zip(view.starts,view.ends)):
        hits=np.flatnonzero(view.core[lo:hi+1])+lo
        if len(hits):
            cc=view.cells[hits];times=hits[np.flatnonzero(np.r_[True,np.diff(cc)!=0])]
            view.visit[lo:hi+1]=ep*10000+np.maximum(0,np.searchsorted(times,np.arange(lo,hi+1),side='right')-1)
    rng=np.random.default_rng(2026111103);valid=np.setdiff1d(np.arange(len(view.obs)),view.ends);rows=set()
    for i in range(4096):
        s=int(rng.choice(valid));end=int(view.ends[view.frame_episode[s]])
        r=rng.random();g=int(np.round((s+1)*r+end*(1-r)));rows.update(view.extract(s,g))
        g=min(s+int(rng.integers(1,51)),end);d=view.distances[int(view.cells[s])].get(int(view.cells[g]),-1)
        if 0<=d<=2 and not reached(view.obs[s],view.obs[g]):rows.add((s,view.first_hit(s,g),g,g,1,-1))
    rows=np.asarray(sorted(rows),np.int32);rows=rows[~reached(view.obs[rows[:,0]],view.obs[rows[:,3]])]
    valpool=LabelPool(rows,view)
    banks={}
    for name,pool,data,count in [('fit',fitpool,train,1024),('heldout',valpool,view,1024),('retrieval',fitpool,train,8192)]:
        sampled=pool.draw(count,rng);s,g,u=sampled[:,0],sampled[:,2],sampled[:,3]
        banks.update({name+'_s':data.obs[s],name+'_g':data.obs[g],name+'_u':data.obs[u],name+'_rows':sampled})
    np.savez_compressed(root/'diagnostic_banks.npz',**banks)
    pairlabels=np.unique(fitpool.rows[:,[0,2,3]],axis=0)
    _,counts=np.unique(pairlabels[:,:2],axis=0,return_counts=True)
    all_tasks=json.loads((OLD/'tasks.json').read_text())['tasks']
    tasks=[t for t in all_tasks if np.linalg.norm(np.asarray(t['initial'])[:2]-np.asarray(t['goal'])[:2])>.5]
    write(root/'tasks.json',tasks)
    from impls.legacy.experiments.common import snapshot
    source=snapshot(root, archive_name='source.zip')
    protocol={'created_at':stamp(),'conditions':CONDITIONS,'task_count':len(tasks),'excluded_initial_xy_hits':len(all_tasks)-len(tasks),
        'success_mode':'xy','xy_tolerance':.5,'global_budget':2000,'local_hard_limit':100,'temperature':.1,'rho_min':.1,
        'gates':'same original empirical support and seven-component envelope; already-completed test uses XY; no new map oracle gate',
        'value_semantics':'frozen values trained for full-state/nominal-state targets; all scores remain uncalibrated proxies for this XY periodic protocol',
        'source_files':source,'data_sha256':train.sha,'validation_sha256':validation.sha,
        'bank_sha256':sha256(root/'diagnostic_banks.npz'),'task_sha256':sha256(root/'tasks.json'),
        'label_banks':{'fit':fitpool.summary,'heldout':valpool.summary,'heldout_query_count':4096,'bank_sizes':{'fit':1024,'heldout':1024,'retrieval':8192}},
        'exact_label_ambiguity':{'unique_input_pairs':len(counts),'pairs_with_multiple_distinct_targets':int((counts>1).sum()),'maximum_targets':int(counts.max())},
        'checkpoint_steps':[10000,20000,40000,60000,80000,100000],
        'memorization_probe':{'source':'first 512 unique (s,g) pairs from fit bank','updates':1000,'batch_size':128,
                              'initialization':'100k proposal including optimizer','purpose':'capacity/optimization diagnostic; discarded, never used for evaluation'},
        'retrieval_probe':'nearest real target vs arithmetic mean of 5 nearest normalized (s,g) training-bank targets; geometry sanity control, not deployed planner',
        'scoring_screen':'For w(rho)*signed_progress, d/drho=w_prime*progress; no nonconstant w makes both rho and signed progress globally monotone. Additive log is rank-equivalent to Q1. Signed power eta2 keeps the original positive branch unchanged to isolate the negative-branch repair; it is not a claimed optimum.',
        'theory_for_periodic':'tau=min(period, subgoal XY hit, global XY hit); Bellman target depends on actual S_tau, not necessarily nominal u.',
        'references':['https://people.eecs.berkeley.edu/~russell/classes/cs294/f05/papers/sutton%2Bal-1999.pdf',
                      'https://diffusion-policy.cs.columbia.edu/','https://implicitbc.github.io/','https://arxiv.org/abs/2511.07730'],
        'checkpoint_paths':{str(s):str(TRAIN_RUN/f'seed_{s:03d}'/'checkpoint_0100000.pkl') for s in (0,1)},
        'envelope':json.loads((OLD/'protocol.json').read_text())['fit_only_envelope'],'no_retry':True,
        'study_scope':'exploratory paired diagnosis on previously examined tasks, two frozen model seeds, no selection of a universal best formula'}
    write(root/'protocol.json',protocol)
    return protocol


def geometry(raw,transform,maze):
    raw=np.asarray(raw);cell=np.floor((raw[:,:2]+6)/4).astype(int)
    inside=(cell[:,0]>=0)&(cell[:,0]<maze.shape[1])&(cell[:,1]>=0)&(cell[:,1]<maze.shape[0])
    wall=np.ones(len(raw),bool);wall[inside]=maze[cell[inside,1],cell[inside,0]]!=0
    normalized=transform.encode(raw);_,legal,_=transform.decode(normalized)
    return {'count':len(raw),'wall_or_outside_rate':float(wall.mean()),'original_support_valid_rate':float(legal.mean()),
            'height_min':float(raw[:,2].min()),'height_max':float(raw[:,2].max())}


def diagnose(policy,bank,protocol,root):
    import flax.serialization,jax,jax.numpy as jnp
    from impls.legacy.agents.goal_planning import proposal_mean,update_proposal
    from impls.legacy.evaluation.goal_planning import make_env
    from scipy.spatial.distance import cdist
    transform=policy.transform;env=make_env();maze=env.unwrapped.maze_map.copy();env.close()
    template=policy.states['proposal'];seed=policy.seed
    @jax.jit
    def predict(state,s,g):return state(s,g)
    def prediction(state,s,g):
        s,g=transform.encode(s),transform.encode(g);outs=[]
        for start in range(0,len(s),128):
            a,b=s[start:start+128],g[start:start+128];n=len(a)
            if n<128:a=np.concatenate([a,np.repeat(a[-1:],128-n,0)]);b=np.concatenate([b,np.repeat(b[-1:],128-n,0)])
            outs.append(np.asarray(predict(state,a,b))[:n])
        return np.concatenate(outs)
    def evaluate(state,name):
        output=prediction(state,bank[name+'_s'],bank[name+'_g']);raw,legal,norm=transform.decode(output)
        target=transform.encode(bank[name+'_u']);mse=(output-target)**2
        return {**geometry(raw,transform,maze),'original_support_valid_rate':float(legal.mean()),
                'raw_head_quaternion_invalid_rate':float((norm<1e-6).mean()),
                'normalized_mse':float(mse.mean()),'xy_rmse_m':float(np.sqrt(np.mean(np.sum((raw[:,:2]-bank[name+'_u'][:,:2])**2,axis=1)))),
                'group_mse':{key:float(mse[:,a:b].mean()) for key,a,b in [('xy',0,2),('quat',3,7),('joints',7,15),('velocities',15,29)]}}
    report={'seed':seed,'architecture':'unchanged HRM128 H8/L4, independent fixed-variance Gaussian BC',
            'Q_affects_proposal_training':False,'curves':[],'labels':{}}
    for name in ('fit','heldout'):
        report['labels'][name]=geometry(bank[name+'_u'],transform,maze)
        recovered,_,_=transform.decode(transform.encode(bank[name+'_u']))
        report['labels'][name]['preprocessing_roundtrip_max_abs']=float(np.max(np.abs(recovered-canonical(bank[name+'_u']))))
    original_tasks=json.loads((OLD/'tasks.json').read_text())['tasks']
    task_s=np.asarray([t['initial'] for t in original_tasks]);task_g=np.asarray([t['goal'] for t in original_tasks])
    for step in protocol['checkpoint_steps']:
        path=TRAIN_RUN/f'seed_{seed:03d}'/f'checkpoint_{step:07d}.pkl'
        if seed==0 and step==10000:path=TRAIN_RUN.parent/'dual_value_full_state_gpu1_pilot_20261111'/'checkpoint_0010000.pkl'
        sidecar=json.loads(path.with_suffix('.json').read_text())
        if sha256(path)!=sidecar['sha256']:raise ValueError('Checkpoint digest mismatch.')
        with path.open('rb') as f:saved=pickle.load(f)
        state=flax.serialization.from_state_dict(template,saved['models']['proposal'])
        if int(state.step)!=step+1:raise ValueError('Checkpoint model counter mismatch.')
        output=prediction(state,task_s,task_g);raw,_,_=transform.decode(output)
        row={'step':step,'checkpoint_sha256':sidecar['sha256'],'fit':evaluate(state,'fit'),
             'heldout':evaluate(state,'heldout'),'fixed_tasks_mean':geometry(raw,transform,maze)}
        report['curves'].append(row);write(root/'proposal_diagnosis.json',report)
        phase(root,'proposal_checkpoint_audit',step=step,fit_wall=row['fit']['wall_or_outside_rate'],heldout_wall=row['heldout']['wall_or_outside_rate'])
        del saved,state;gc.collect()
    # Non-convex support control. No retrieved target is used in navigation.
    x=np.concatenate([transform.encode(bank['retrieval_s']),transform.encode(bank['retrieval_g'])],1)
    queries=np.concatenate([transform.encode(bank['heldout_s']),transform.encode(bank['heldout_g'])],1)
    distance=cdist(queries,x,'sqeuclidean');nearest=np.argsort(distance,axis=1)[:,:5]
    encoded_targets=transform.encode(bank['retrieval_u'])
    raw_one=bank['retrieval_u'][nearest[:,0]]
    raw_mean,_,_=transform.decode(encoded_targets[nearest].mean(1))
    report['retrieval_control']={'nearest_real_state':geometry(raw_one,transform,maze),'five_neighbor_mean':geometry(raw_mean,transform,maze),
                                'note':'Demonstrates support effects only; nearest states may be irrelevant or unreachable from the query.'}
    # Limited scratch overfitting tests representational/optimization capacity.
    _,ids=np.unique(bank['fit_rows'][:,[0,2]],axis=0,return_index=True);ids=np.sort(ids)[:512]
    scratch=template
    sx=transform.encode(bank['fit_s'][ids]);gx=transform.encode(bank['fit_g'][ids]);ux=transform.encode(bank['fit_u'][ids])
    def memory_stats(state):
        output=prediction(state,bank['fit_s'][ids],bank['fit_g'][ids]);raw,_,_=transform.decode(output)
        return {**geometry(raw,transform,maze),'normalized_mse':float(np.mean((output-ux)**2))}
    before=memory_stats(scratch);rng=np.random.default_rng(2026111104)
    for index in range(1000):
        batch=rng.integers(0,len(ids),128)
        scratch,metrics=update_proposal(scratch,dict(s=sx[batch],g=gx[batch],u=ux[batch],raw_u=bank['fit_u'][ids[batch]]))
        if not all(np.isfinite(np.asarray(v)).all() for v in jax.device_get(metrics).values()):raise FloatingPointError('Scratch fit nonfinite.')
        if (index+1)%250==0:phase(root,'memorization_probe',updates=index+1)
    report['memorization_probe']={'examples':len(ids),'updates':1000,'before':before,'after':memory_stats(scratch),
        'heldout_after':evaluate(scratch,'heldout'),'discarded':True,'note':'Fit-only scratch diagnostic. Does not establish global expressivity or replace the frozen 100k evaluation model.'}
    write(root/'proposal_diagnosis.json',report)
    del scratch;gc.collect()


def worker(args):
    from impls.legacy.evaluation.goal_planning import FrozenPolicy,rollout_batch
    from impls.legacy.evaluation.goal_protocol import build_aggregate
    root=args.run_root;root.mkdir(exist_ok=False)
    protocol=json.loads((args.campaign_root/'protocol.json').read_text())
    verify_files(ROOT, protocol['source_files'])
    if sha256(args.campaign_root/'diagnostic_banks.npz')!=protocol['bank_sha256']:raise ValueError('Bank changed.')
    if sha256(args.campaign_root/'tasks.json')!=protocol['task_sha256']:raise ValueError('Tasks changed.')
    phase(root,'initialize',seed=args.worker)
    policy=FrozenPolicy(Path(protocol['checkpoint_paths'][str(args.worker)]))
    with np.load(args.campaign_root/'diagnostic_banks.npz') as z:bank={name:z[name] for name in z.files}
    diagnose(policy,bank,protocol,root);del bank;gc.collect()
    tasks=json.loads((args.campaign_root/'tasks.json').read_text());results=[];traces={}
    for cond in CONDITIONS:
        phase(root,'periodic_evaluation',condition=cond['name'],done=0,total=len(tasks))
        records,packed=rollout_batch(policy,tasks,cond,np.asarray(protocol['envelope']),.1,.1,
            local_budget=100,global_budget=2000,batch_size=32,success_mode='xy',replan_interval=cond['period'],
            progress_callback=lambda done,total,rows:phase(root,'periodic_evaluation',condition=cond['name'],done=done,total=total))
        for row in records:
            row.update(seed=args.worker,condition=cond['name'],budget=2000,stop_reason=row['reason'],
                       planning_failure=bool(row['planning_failures']))
        results.extend(records);traces.update({cond['name']+'__'+key:value for key,value in packed.items()})
        write(root/'records.json',results)
        write(root/'progress.json',{name:{'tasks':sum(r['condition']==name for r in results),
            'successes':sum(r['condition']==name and r['success'] for r in results)} for name in sorted({r['condition'] for r in results})})
    phase(root,'saving')
    np.savez_compressed(root/'trajectories.npz',**traces)
    comparisons=[('Q1_C25',f'Q1_C{c}') for c in (100,50,10)]+[(x,'Q1_C25') for x in ('Q0_C25','Q2_C25','signed_C25')]
    write(root/'summary.json',build_aggregate(results,comparisons=comparisons))
    status=json.loads((root/'run.json').read_text());status.update(status='completed',completed_at=stamp(),rollouts=len(results));write(root/'run.json',status)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign-root',type=Path,required=True);parser.add_argument('--run-root',type=Path)
    parser.add_argument('--gpu',type=int,default=settings.CONFIG['training']['gpu']);parser.add_argument('--worker',type=int,choices=[0,1])
    parser.add_argument('--frozen',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    def interrupted(signum,frame):raise InterruptedError(f'Signal {signum}')
    signal.signal(signal.SIGTERM,interrupted)
    if args.worker is not None:
        try:worker(args)
        except BaseException as error:
            if args.run_root.exists():write(args.run_root/'run.json',{'status':'failed','error':repr(error),'failed_at':stamp(),'pid':os.getpid()})
            raise
        return
    gpu=gpu_inventory(args.gpu,min_free_mib=10000)
    with gpu_lock(gpu['uuid']):
        gpu=gpu_inventory(args.gpu,min_free_mib=10000);root=args.campaign_root.resolve();root.mkdir(parents=True,exist_ok=False)
        write(root/'campaign.json',{'status':'preparing','created_at':stamp(),'pid':os.getpid()})
        prepare(root);jobs=[]
        from impls.legacy.experiments.common import extract_snapshot
        source=extract_snapshot(root/'source.zip', root/'source')
        script=source/'impls/legacy/experiments/replanning.py'
        try:
            for seed in (0,1):
                gpu_inventory(args.gpu,[j['identity'] for p,j in jobs],min_free_mib=5000)
                target=root/f'seed_{seed:03d}'
                command=[sys.executable,'-u',str(script),'--campaign-root',str(root),'--run-root',str(target),
                         '--worker',str(seed),'--gpu',str(args.gpu),'--frozen']
                with (root/f'seed_{seed:03d}.log').open('xb') as stream:
                    p=subprocess.Popen(command,cwd=source,env=training_environment(gpu,source,seed),stdin=subprocess.DEVNULL,
                        stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                jobs.append((p,{'seed':seed,'pid':p.pid,'run_root':str(target),'identity':process_identity(p.pid,script,target)}))
            while True:
                for p,j in jobs:
                    path=Path(j['run_root'])/'run.json';j['run']=json.loads(path.read_text()) if path.exists() else {'status':'starting'};j['exit_code']=p.poll()
                finished=all(p.poll() is not None for p,j in jobs)
                status='completed' if finished and all(p.returncode==0 and j['run'].get('status')=='completed' for p,j in jobs) else 'failed' if finished else 'running'
                write(root/'campaign.json',{'status':status,'pid':os.getpid(),'updated_at':stamp(),'gpu':gpu,'workers':[j for p,j in jobs]})
                if finished:break
                time.sleep(5)
            if status!='completed':raise RuntimeError('At least one worker failed; original logs retained.')
        except BaseException:
            for p,j in jobs:
                if p.poll() is None:p.terminate()
            deadline=time.monotonic()+30
            for p,j in jobs:
                try:p.wait(timeout=max(.01,deadline-time.monotonic()))
                except subprocess.TimeoutExpired:p.kill();p.wait()
            raise


if __name__=='__main__':main()
