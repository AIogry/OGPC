"""Direct(s,g)->action students supervised by pi_frozen(s,G4_teacher(s,g))."""
from pathlib import Path
import hashlib
import os
import pickle
import resource
import time
import numpy as np

from impls.runtime.artifacts import read,write,sha,stamp,policy_for,record_for
from impls.legacy.utils.supervision_decomposition_training import construction,query_features,device_contract


def produce_labels(root,model):
    root=Path(root);ext=root/'extensions/C_action';cfg=read(root/'config.json');registration=read(ext/'protocol.json')
    out=root/'labels'/('ACTION_G4__'+model);out.mkdir(parents=True,exist_ok=False)
    p=policy_for(root,model,platform='cpu');began=time.monotonic();cpu0=os.times()
    with np.load(root/'inputs/queries.npz') as z:q={k:z[k] for k in z.files}
    with np.load(root/'labels/G4/labels.npz') as z:targets=z['label_state']
    with np.load(cfg['raw_data']) as z:raw_actions=z['actions'][q['state_indices']]
    n=len(q['states']);jax=p.jax
    key_base=jax.random.PRNGKey(registration['teacher_key_seed']+p.record['seed'])
    key_for=jax.jit(jax.vmap(lambda index:jax.random.fold_in(key_base,index)))
    # Scalar-preserving policy inference must remain identical when batching
    # more queries for teacher generation than for physical evaluation.
    probe=np.arange(256,dtype=np.uint32);keys=np.asarray(key_for(probe))
    large=p.actions(np.tile(q['states'][:256],(2,1)),np.tile(targets[:256],(2,1)),np.tile(keys,(2,1)))[:256]
    small=np.concatenate([p.actions(q['states'][i:i+16],targets[i:i+16],keys[i:i+16]) for i in range(0,256,16)])
    if not np.array_equal(large,small):raise ValueError('Teacher CPU512/CPU16 actions differ')
    actions=np.empty((n,2),np.float32)
    for at in range(0,n,512):
        ix=np.arange(at,min(at+512,n),dtype=np.uint32);valid=len(ix)
        if valid<512:ix=np.pad(ix,(0,512-valid),mode='edge')
        prediction=p.actions(q['states'][ix],targets[ix],np.asarray(key_for(ix)))
        if not np.isfinite(prediction).all() or np.max(np.abs(prediction))>1.+1e-6:raise ValueError('Invalid teacher action')
        actions[at:at+valid]=prediction[:valid]
        if at%(512*100)==0:write(out/'status.json',{'status':'running','updated_at':stamp(),'pid':os.getpid(),'queries_completed':at+valid,'total':n})
    np.savez_compressed(out/'actions.npz',actions=actions,raw_dataset_actions=raw_actions,
        query_id=np.arange(n),state_index=q['state_indices'],goal_index=q['goal_indices'])
    probe_ids=np.sort(np.random.default_rng(registration['teacher_key_seed']+p.record['seed']).choice(n,512,replace=False))
    np.savez_compressed(out/'probe.npz',query_id=probe_ids,states=q['states'][probe_ids],original_goals=q['goals'][probe_ids],
        improved_goals=targets[probe_ids],teacher_actions=actions[probe_ids],raw_actions=raw_actions[probe_ids],keys=np.asarray(key_for(probe_ids.astype(np.uint32))))
    if sha(p.record['checkpoint'])!=p.record['checkpoint_sha256']:raise ValueError('Frozen teacher changed')
    cpu1=os.times();metadata={'completed_at':stamp(),'model':model,'queries':n,'training_queries':500000,'validation_queries':20000,
        'original_executor_checkpoint_sha256':p.record['checkpoint_sha256'],'original_executor_source_signature':p.record['source_signature'],
        'query_sha256':sha(root/'inputs/queries.npz'),'G4_label_sha256':sha(root/'labels/G4/labels.npz'),
        'teacher_key_seed':registration['teacher_key_seed']+p.record['seed'],'label_sha256':sha(out/'actions.npz'),
        'probe_sha256':sha(out/'probe.npz'),'CPU512_CPU16_probe_bitwise_equal':True,
        'teacher_action_difference_from_record_mean_l2':float(np.linalg.norm(actions-raw_actions,axis=1).mean()),
        'wall_seconds':time.monotonic()-began,'process_user_cpu_seconds':cpu1.user-cpu0.user,'process_system_cpu_seconds':cpu1.system-cpu0.system,
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'executor_queries_including_padding_and_probes':int(np.ceil(n/512))*512+768,
        'teacher_version':sha(ext/'protocol.json')+':'+p.record['checkpoint_sha256']+':'+sha(root/'labels/G4/labels.npz'),
        'scope':'Target is the frozen complete policy action for the exact G4 teacher goal. The direct student input remains(s,original g). Raw recorded actions are saved for distinction, never used as student targets.'}
    write(out/'metadata.json',metadata);write(out/'status.json',{'status':'completed','updated_at':stamp(),'pid':os.getpid(),'queries':n});p.env.close()
    return metadata


def action_fit(predict,params,x,target,train_n=500000,*,per_dimension=False):
    raw=np.concatenate([np.asarray(predict(params,x[i:i+512])) for i in range(0,len(x),512)])
    action=np.clip(raw,-1,1);error=np.linalg.norm(action-target,axis=1);squared=(raw-target)**2
    mse=np.mean(squared,axis=1)
    metrics={'training_action_l2':float(error[:train_n].mean()),'validation_action_l2':float(error[train_n:].mean()),
        'training_raw_mse':float(mse[:train_n].mean()),'validation_raw_mse':float(mse[train_n:].mean()),
        'raw_output_outside_action_bounds_fraction':float(np.mean(np.any(np.abs(raw)>1,axis=1)))}
    if per_dimension:
        metrics['training_raw_mse_per_dim']=squared[:train_n].mean(axis=0,dtype=np.float64).tolist()
        metrics['validation_raw_mse_per_dim']=squared[train_n:].mean(axis=0,dtype=np.float64).tolist()
    return metrics,error


def train(root,model):
    root=Path(root);cfg=read(root/'config.json');record=record_for(root,model);seed=record['seed'];ext=root/'extensions/C_action'
    out=root/'jobs'/('action__'+model);out.mkdir(parents=True,exist_ok=False);visible=device_contract(cfg)
    import jax
    with np.load(root/'inputs/queries.npz') as z:q={k:z[k] for k in z.files}
    label_dir=root/'labels'/('ACTION_G4__'+model);meta=read(label_dir/'metadata.json')
    if sha(label_dir/'actions.npz')!=meta['label_sha256']:raise ValueError('Action teacher cache changed')
    with np.load(label_dir/'actions.npz') as z:target=z['actions'];ids=z['query_id']
    if not np.array_equal(ids,np.arange(520000)):raise ValueError('Teacher query order differs')
    x=query_features(q);_,state,update,predict,initial=construction(cfg,seed)
    if initial!=read(root/'jobs/preflight_gpu0/summary.json')['initial_parameter_sha256_by_seed'][str(seed)]:raise ValueError('Direct student initialization differs')
    protocol={'created_at':stamp(),'model':model,'seed':seed,'C_action_protocol_sha256':sha(ext/'protocol.json'),
        'input':'Normalized(s,original g,g-s), exactly the common query bank','target':'raw teacher action units; MSE, no XY-output denormalization',
        'parameter_count':133890,'updates':30000,'milestones':[10000,30000],'batch_size':256,'learning_rate':.0003,
        'initial_parameter_sha256':initial,'sampling_seed':cfg['sampling_seed']+seed,'visible_gpu_uuid':visible,
        'label_sha256':meta['label_sha256'],'teacher_version':meta['teacher_version'],'executor_updates':0,
        'capacity_scope':'Matches the outer MLP, not the total deployed outer-MLP-plus-original-policy capacity. Direct deployment does not call that original policy.'}
    write(out/'protocol.json',protocol);rng=np.random.default_rng(cfg['sampling_seed']+seed);stream=hashlib.sha256();hashes=np.empty((30000,32),np.uint8)
    history=[];checkpoints=[];began=time.monotonic();cpu0=os.times()
    for step in range(1,30001):
        index=rng.integers(500000,size=256);encoded=index.astype(np.int64).tobytes();stream.update(encoded);hashes[step-1]=np.frombuffer(hashlib.sha256(encoded).digest(),np.uint8)
        state,loss=update(state,x[index],target[index])
        if step==1 or step%1000==0:
            scalar=float(loss)
            if not np.isfinite(scalar):raise FloatingPointError('Nonfinite direct-action loss')
            pred=np.concatenate([np.asarray(predict(state.params,x[i:i+512])) for i in range(500000,520000,512)])
            history.append({'step':step,'batch_mse':scalar,'validation_action_l2':float(np.linalg.norm(np.clip(pred,-1,1)-target[500000:],axis=1).mean()),'seconds':time.monotonic()-began})
            write(out/'history.json',history);write(out/'status.json',{'status':'running','updated_at':stamp(),'pid':os.getpid(),'step':step,'total':30000})
        if step in [10000,30000]:
            fit,error=action_fit(predict,state.params,x,target)
            payload={'kind':'direct_action','params':jax.device_get(state.params),'optimizer_state':jax.device_get(state.opt_state),
                'model':model,'seed':seed,'steps':step,'hidden':cfg['hidden_dims'],'outputs':2,
                'offset':q['offset'],'scale':q['scale'],'rng_state':rng.bit_generator.state,'teacher_version':meta['teacher_version'],'metrics':fit}
            cp=out/f'checkpoint_{step}.pkl'
            with cp.open('xb') as f:pickle.dump(payload,f,pickle.HIGHEST_PROTOCOL)
            write(cp.with_suffix('.json'),{'sha256':sha(cp),'kind':'direct_action','model':model,'seed':seed,'steps':step,'parameter_count':133890})
            np.savez_compressed(out/f'fit_error_{step}.npz',action_l2=error);checkpoints.append({'step':step,'file':cp.name,'sha256':sha(cp),**fit})
    np.savez_compressed(out/'batch_index_hashes.npz',sha256_bytes=hashes,steps=np.arange(1,30001));cpu1=os.times()
    summary={'completed_at':stamp(),'model':model,'seed':seed,'updates':30000,'initial_parameter_sha256':initial,
        'common_query_indices_sha256':stream.hexdigest(),'batch_hashes_sha256':sha(out/'batch_index_hashes.npz'),'checkpoints':checkpoints,
        'query_examples_seen':7680000,'validation_forward_batches':1240,'full_fit_forward_batches':2032,
        'visible_gpu_uuid':visible,'wall_seconds':time.monotonic()-began,'process_user_cpu_seconds':cpu1.user-cpu0.user,
        'process_system_cpu_seconds':cpu1.system-cpu0.system,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'device_memory_stats':jax.devices()[0].memory_stats(),'resource_scope':'Worker wall time/allocator peak, not active-kernel profiler time.'}
    write(out/'summary.json',summary);write(out/'status.json',{'status':'completed','updated_at':stamp(),'pid':os.getpid(),'updates':30000})
    return summary


class DirectActor:
    def __init__(self,policy,checkpoint):
        cp=Path(checkpoint)
        if sha(cp)!=read(cp.with_suffix('.json'))['sha256']:raise ValueError('Direct actor changed')
        with cp.open('rb') as f:self.data=pickle.load(f)
        if self.data['kind']!='direct_action':raise ValueError('Not a direct-action checkpoint')
        from impls.legacy.networks.baseline_planner import model_class
        model=model_class()(tuple(self.data['hidden']),self.data.get('outputs',2))
        self.predict=policy.jax.jit(lambda x:model.apply({'params':self.data['params']},x))

    def actions(self,states,goals,keys=None):
        d=self.data
        x=np.concatenate(((states-d['offset'])/d['scale'],(goals-d['offset'])/d['scale'],(goals-states)/d['scale']),axis=-1)
        return np.clip(np.asarray(self.predict(x)),d.get('action_low',-1),d.get('action_high',1))
