"""Episode-split residual dynamics for registered execution-aware diagnostics."""
import argparse
import hashlib
import os
from pathlib import Path
import pickle
import resource
import time
import numpy as np

from impls.runtime.artifacts import read, write, sha, stamp

from impls.legacy.utils.supervision_sources import freeze_stage, verify_snapshot



def prepare(root):
    root=Path(root);cfg=read(root/'config.json')
    if not read(root/'analysis/B_entry_decision.json')['enter_execution_prediction_diagnostics']:
        raise ValueError('B entry condition not met')
    ext=root/'extensions/B';ext.mkdir(parents=True,exist_ok=False)
    if sha(cfg['raw_data'])!=cfg['raw_sha256']:raise ValueError('Raw dynamics data changed')
    with np.load(cfg['raw_data']) as z:obs=z['observations'];actions=z['actions'];terminals=z['terminals'].astype(bool)
    ends=np.flatnonzero(terminals);starts=np.r_[0,ends[:-1]+1];episode=np.searchsorted(ends,np.arange(len(obs)),side='left')
    if len(ends)!=500 or ends[-1]!=len(obs)-1:raise ValueError('Unexpected episode layout')
    rng=np.random.default_rng(28112026);permutation=rng.permutation(500)
    fit,cal,test=permutation[:400],permutation[400:450],permutation[450:]
    fit_indices=np.flatnonzero(np.isin(episode,fit)&~terminals)
    inputs=np.concatenate([obs[fit_indices],actions[fit_indices]],axis=1).astype(np.float64)
    deltas=(obs[fit_indices+1]-obs[fit_indices]).astype(np.float64)
    normalization={'input_mean':inputs.mean(0).astype(np.float32),'input_scale':np.maximum(inputs.std(0),1e-6).astype(np.float32),
                   'delta_mean':deltas.mean(0).astype(np.float32),'delta_scale':np.maximum(deltas.std(0),1e-6).astype(np.float32)}
    cohorts={}
    for name,eps,seed in [('calibration',cal,28112027),('test',test,28112028)]:
        random=np.random.default_rng(seed)
        cohorts[name]=np.concatenate([random.choice(np.arange(starts[e]+1,ends[e]-25+1),size=200,replace=False) for e in eps])
    rewritten=np.sort(np.random.default_rng(28112029).choice(500000,100000,replace=False))
    np.savez_compressed(ext/'data_split.npz',fit_episodes=fit,calibration_episodes=cal,test_episodes=test,
        episode_starts=starts,episode_ends=ends,fit_transition_indices=fit_indices,
        calibration_window_starts=cohorts['calibration'],test_window_starts=cohorts['test'],
        rewritten_training_query_ids=rewritten,**normalization)
    protocol={'registered_at':stamp(),'phase':'B','entry_decision_sha256':sha(root/'analysis/B_entry_decision.json'),
        'raw_sha256':cfg['raw_sha256'],'data_split_sha256':sha(ext/'data_split.npz'),
        'split_seed':28112026,'fit_calibration_test_episodes':[400,50,50],
        'normalization':'Fit episodes only, population mean/std, floor1e-6. Input is currentXY and action; output is residualXY.',
        'models':3,'hidden_dims':[256,256,256],'activation':'GELU','batch_size':256,'updates_per_member':50000,
        'milestones':[10000,50000],'learning_rate':.0003,'optimizer':'Adam','C':25,'K':8,
        'member_initialization_seed_base':28112100,'bootstrap_seed_base':28112200,'minibatch_seed_base':28112300,
        'bootstrap':'Draw400 fit-episode IDs with replacement per member; each batch samples an entry uniformly then a valid nonterminal step uniformly.',
        'calibration_and_test_windows':'200 fixed distinct starts per held-out episode, each has one prior observation and25 future transitions; free rollout never resets to truth.',
        'motion_baseline':'Extrapolate the previous observed displacement at constant velocity; this baseline uses one past observation, no hidden simulator velocity.',
        'model_evaluation_horizons':[1,5,10,25],
        'reliability_mask':'Maximum nearest-training-node distance over all3 predicted paths <=99th percentile of all true calibration-episode observations; normalized endpoint variance across members <=95th percentile on fixed recorded-action25step calibration windows. Linear quantiles; variance normalized by fit position scales.',
        'candidate_rule':'Include common-readout G4 graph-teacher command. Other unique training nodes must have directed local graph distance2..6m and at least one recorded observation. Seven equal angular sectors relative to goal direction: choose one per sector closest to4m local distance, then greater support, then lower node ID. Fill empty sectors from remaining candidates by closest-to4m distance, greater support, node ID. Deduplicate node identity, keep at most8; no outcome-based candidates.',
        'score':'Shared d_bar:0 after first original-goal success; otherwise min(D_max, endpoint attachment distance + directed graph distance + goal attachment distance), unreachable=>D_max. D_max=max finite training graph distance+6m. PG scores candidate positions; PM scores mean member predicted endpoints. Ties prefer G4 then candidate ID.',
        'candidate_attachment':'Actual0.5m bin if supported, otherwise nearest original representative; record fallback and distance. Model reliability always records distance to nearest representative.',
        'snapshot_source_windows':{'development':[400,409],'confirmation':[410,419]},
        'snapshot_source':'For each executor/seed and each half,5tasks x10episodes x2drivers (NATIVE and the trained G4 student),100 snapshots. One preterminal snapshot per source episode. Choose phase bin=(episode-offset)%5, then the least represented visited map cell within that phase for that task/driver, with fixed random tie-breaking. Use actual episode-length fractions only for diagnostic sampling; never train on these outcomes.',
        'snapshot_state_contract':'Save full MuJoCo integration state, TimeLimit elapsed steps, environment goal and RNG, actor key and any controller state. Validate identical-action replay before branching; restore original remaining budget. No simulator outcome enters offline model fitting or calibration.',
        'continuation_snapshot_selection':'Per half/driver/task select episode offsets(task-1)%5 and that offset+5, yielding20 per half and40 per executor/seed; after candidate prefix all branches use the same G4 student.',
        'diagnostic_random_seed':28112400,
        'student_expansion_gate':{
            'development':'PM1 must reduce true25step endpoint d_bar by at least0.25m on average versus PG1, with positive reduction for at least4of6 executor/seed groups; mean full-continuation success must not fall by more than2pp.',
            'confirmation':'Apply the frozen rule once. Require the same>=0.25m mean improvement and>=4of6 positive groups, a positive one-sided95% lower bound for paired snapshot mean improvement (resample original source episodes within model/task/driver), and no>2pp mean continuation-success drop.',
            'oracle':'An oracle gap alone never passes this gate. Nonfinite models or no useful same-candidate choices block student-label expansion.',
            'model_sanity':'Finite free predictions required. Recorded-action baselines and error strata are reported irrespective of the gate; lower model MSE alone never passes.'},
        'student_label_queries':{'rewritten_train':100000,'remaining_G4_train':400000,'validation':20000,'ids_frozen_before_B_outcomes':True},
        'student_budget_if_gate_passes':{'networks':12,'updates_per_network':30000,'new_physical_episodes':4500,
             'mandatory_throughput_benchmark_queries':1000,'upper_model_transitions':432000000},
        'branch_budget':{'snapshots':1200,'candidate_short_branches_at_most':9600,'short_steps_at_most':240000,
                         'full_continuation_branches_at_most':1920,'snapshot_collection_episodes':1200},
        'scope':'Pure offline model training and teacher construction. Simulator counterfactuals are diagnostic only. Graph includes all original training episodes, including model holdouts; holdout statements concern dynamics prediction, not unseen graph states.'}
    write(ext/'protocol.json',protocol)
    files=['impls/legacy/utils/supervision_execution_model.py','impls/runtime/artifacts.py','impls/legacy/networks/baseline_planner.py']
    freeze_stage(ext/'source', files)
    write(ext/'registration.json',{n:sha(ext/n) for n in ['protocol.json','data_split.npz','source_manifest.json']})
    write(ext/'status.json',{'status':'prepared','updated_at':stamp(),'next':'Train three50k members on authorized GPU0/1.'})
    return protocol


def inputs(root):
    root=Path(root);ext=root/'extensions/B';cfg=read(root/'config.json');protocol=read(ext/'protocol.json')
    for name,digest in read(ext/'registration.json').items():
        if sha(ext/name)!=digest:raise ValueError('B registration changed:'+name)
    verify_snapshot(ext/'source', ext/'source_manifest.json')
    with np.load(ext/'data_split.npz') as z:split={k:z[k] for k in z.files}
    with np.load(cfg['raw_data']) as z:obs=z['observations'];actions=z['actions'];terminals=z['terminals']
    return root,ext,cfg,protocol,split,obs,actions,terminals


def model_functions(protocol,normalization,seed):
    import jax
    import jax.numpy as jnp
    import optax
    from flax.training.train_state import TrainState
    from impls.legacy.networks.baseline_planner import model_class
    model=model_class()(tuple(protocol['hidden_dims']),2)
    parameters=model.init(jax.random.PRNGKey(seed),jnp.zeros((1,4)))['params']
    state=TrainState.create(apply_fn=model.apply,params=parameters,tx=optax.adam(protocol['learning_rate']))
    mean,scale=jnp.asarray(normalization['input_mean']),jnp.asarray(normalization['input_scale'])
    dmean,dscale=jnp.asarray(normalization['delta_mean']),jnp.asarray(normalization['delta_scale'])
    @jax.jit
    def update(current,s,a,nxt):
        x=(jnp.concatenate([s,a],axis=-1)-mean)/scale;y=(nxt-s-dmean)/dscale
        def loss(p):return jnp.mean((model.apply({'params':p},x)-y)**2)
        value,gradient=jax.value_and_grad(loss)(current.params)
        return current.apply_gradients(grads=gradient),value
    @jax.jit
    def predict(params,s,a):
        x=(jnp.concatenate([s,a],axis=-1)-mean)/scale
        return s+model.apply({'params':params},x)*dscale+dmean
    return state,update,predict


def train_member(root,member):
    root,ext,cfg,p,split,obs,actions,terminals=inputs(root)
    import jax
    from flax.serialization import to_bytes
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    if jax.default_backend()!='gpu' or visible not in {x['uuid'] for x in cfg['gpu_slots']}:raise RuntimeError('B updates require an authorized GPU')
    out=root/'jobs'/f'dynamics__member{member}';out.mkdir(parents=True,exist_ok=False)
    state,update,predict=model_functions(p,split,p['member_initialization_seed_base']+member)
    initial=hashlib.sha256(to_bytes(jax.device_get(state.params))).hexdigest()
    bootstrap=np.random.default_rng(p['bootstrap_seed_base']+member).choice(split['fit_episodes'],400,replace=True)
    np.save(out/'bootstrap_episodes.npy',bootstrap)
    rng=np.random.default_rng(p['minibatch_seed_base']+member);digest=hashlib.sha256();batch_hashes=np.empty((50000,32),np.uint8)
    history=[];checkpoints=[];began=time.monotonic();cpu0=os.times()
    write(out/'protocol.json',{'member':member,'created_at':stamp(),'B_protocol_sha256':sha(ext/'protocol.json'),
         'data_split_sha256':sha(ext/'data_split.npz'),'initial_parameter_sha256':initial,'visible_gpu_uuid':visible,
         'updates':50000,'batch_size':256,'bootstrap_episodes_sha256':sha(out/'bootstrap_episodes.npy'),
         'parameter_count':sum(x.size for x in jax.tree_util.tree_leaves(state.params)),
         'input':'currentXY,action','target':'actual nonterminal nextXY residual','normalization_source':'fit episodes only'})
    for step in range(1,50001):
        ep=bootstrap[rng.integers(len(bootstrap),size=256)]
        lengths=split['episode_ends'][ep]-split['episode_starts'][ep]
        indices=split['episode_starts'][ep]+rng.integers(lengths)
        if np.any(terminals[indices]):raise ValueError('Terminal/reset edge entered model fit')
        encoded=indices.astype(np.int64).tobytes();digest.update(encoded);batch_hashes[step-1]=np.frombuffer(hashlib.sha256(encoded).digest(),np.uint8)
        state,loss=update(state,obs[indices],actions[indices],obs[indices+1])
        if step==1 or step%1000==0:
            scalar=float(loss)
            if not np.isfinite(scalar):raise FloatingPointError('Nonfinite dynamics training')
            ids=split['calibration_window_starts'][:1000]
            pred=np.asarray(predict(state.params,obs[ids],actions[ids]))
            history.append({'step':step,'batch_normalized_mse':scalar,'calibration_one_step_error_m':float(np.linalg.norm(pred-obs[ids+1],axis=1).mean()),'seconds':time.monotonic()-began})
            write(out/'history.json',history);write(out/'status.json',{'status':'running','updated_at':stamp(),'pid':os.getpid(),'step':step,'total':50000})
        if step in p['milestones']:
            path=out/f'checkpoint_{step}.pkl'
            payload={'member':member,'steps':step,'params':jax.device_get(state.params),'optimizer_state':jax.device_get(state.opt_state),
                     'normalization':{k:split[k] for k in ['input_mean','input_scale','delta_mean','delta_scale']},
                     'rng_state':rng.bit_generator.state,'B_protocol_sha256':sha(ext/'protocol.json')}
            with path.open('xb') as stream:pickle.dump(payload,stream,pickle.HIGHEST_PROTOCOL)
            write(path.with_suffix('.json'),{'sha256':sha(path),'member':member,'steps':step})
            checkpoints.append({'step':step,'path':str(path),'sha256':sha(path)})
    np.savez_compressed(out/'batch_indices_hashes.npz',sha256_bytes=batch_hashes)
    cpu1=os.times()
    summary={'completed_at':stamp(),'member':member,'updates':50000,'query_examples_seen':12800000,
        'initial_parameter_sha256':initial,'training_index_stream_sha256':digest.hexdigest(),
        'batch_hashes_sha256':sha(out/'batch_indices_hashes.npz'),'checkpoints':checkpoints,
        'visible_gpu_uuid':visible,'wall_seconds':time.monotonic()-began,'process_user_cpu_seconds':cpu1.user-cpu0.user,
        'process_system_cpu_seconds':cpu1.system-cpu0.system,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'device_memory_stats':jax.devices()[0].memory_stats(),
        'resource_scope':'Worker wall time and allocator peaks; not active-kernel profiler time.'}
    write(out/'summary.json',summary);write(out/'status.json',{'status':'completed','updated_at':stamp(),'pid':os.getpid(),'updates':50000})
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','train'])
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--members',default='0')
    args=parser.parse_args()
    if args.action=='prepare':print(prepare(args.root))
    else:
        for member in map(int,args.members.split(',')):
            result=train_member(args.root,member);print({k:result[k] for k in ['member','updates','wall_seconds']},flush=True)
