"""Matched 30k supervised students, with independent legacy-update parity checks."""
import hashlib
import os
from pathlib import Path
import pickle
import resource
import shutil
import time
import numpy as np

from impls.runtime.artifacts import baseline_artifact, read,write,sha,stamp
from impls.legacy.utils.supervision_sources import round4_planner


def query_features(q):
    return np.concatenate(((q['states']-q['offset'])/q['scale'],(q['goals']-q['offset'])/q['scale'],
                           (q['goals']-q['states'])/q['scale']),axis=-1).astype(np.float32)


def construction(cfg,seed,*,input_dim=6,output_dim=2):
    import jax
    import jax.numpy as jnp
    import optax
    from flax.training.train_state import TrainState
    from flax.serialization import to_bytes
    from impls.legacy.networks.baseline_planner import model_class
    model=model_class()(tuple(cfg['hidden_dims']),output_dim)
    params=model.init(jax.random.PRNGKey(seed),jnp.zeros((1,input_dim)))['params']
    signature=hashlib.sha256(to_bytes(jax.device_get(params))).hexdigest()
    state=TrainState.create(apply_fn=model.apply,params=params,tx=optax.adam(cfg['learning_rate']))
    @jax.jit
    def update(state,x,y):
        def loss(params):return jnp.mean((model.apply({'params':params},x)-y)**2)
        value,gradient=jax.value_and_grad(loss)(state.params)
        return state.apply_gradients(grads=gradient),value
    predict=jax.jit(lambda parameters,x:model.apply({'params':parameters},x))
    return model,state,update,predict,signature


def device_contract(cfg):
    import jax
    if jax.default_backend()!='gpu':raise RuntimeError('Student updates require an authorized GPU')
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible not in {g['uuid'] for g in cfg['gpu_slots']}:raise RuntimeError('Unregistered GPU identity')
    return visible


def preflight(root,slot):
    root=Path(root);cfg=read(root/'config.json');out=root/'jobs'/f'preflight_gpu{slot}'
    out.mkdir(parents=True,exist_ok=False);visible=device_contract(cfg)
    if visible!=cfg['gpu_slots'][slot]['uuid']:raise ValueError('GPU slot mismatch')
    import jax
    with np.load(root/'inputs/queries.npz') as z:q={k:z[k] for k in z.files}
    features=query_features(q);labels=((q['route']-q['offset'])/q['scale']).astype(np.float32)
    initial={};counts={}
    for seed in cfg['seeds']:
        _,state,_,_,signature=construction(cfg,seed);initial[str(seed)]=signature
        counts[str(seed)]=sum(x.size for x in jax.tree_util.tree_leaves(state.params))
    if set(counts.values())!={133890}:raise ValueError('Student architecture is not the registered regression head')
    legacy=out/'legacy';(legacy/'planner_data').mkdir(parents=True)
    shutil.copyfile(root/'inputs/queries.npz',legacy/'planner_data/queries.npz')
    legacy_cfg=read(baseline_artifact(cfg['origin'])/'config.json');write(legacy/'config.json',legacy_cfg)
    module=round4_planner(root)
    legacy_out=legacy/'result';legacy_out.mkdir()
    # Same code as the original experiment, actually executed, not a second
    # copy of the new loss formula. This is a numerical test, not a new arm.
    module.train_planner(legacy,'route_regression',0,legacy_out,steps=128)
    with (legacy_out/'planner.pkl').open('rb') as stream:reference=pickle.load(stream)
    _,state,update,_,_=construction(cfg,0);rng=np.random.default_rng(cfg['sampling_seed'])
    for _ in range(128):
        idx=rng.integers(cfg['training_queries'],size=cfg['batch_size']);state,loss=update(state,features[idx],labels[idx])
    leaves=jax.tree_util.tree_leaves(jax.device_get(state.params));other=jax.tree_util.tree_leaves(reference['params'])
    error=max(float(np.max(np.abs(a-b))) for a,b in zip(leaves,other))
    if error>1e-6 or not np.isfinite(float(loss)):raise ValueError(f'Original training-update parity failed: {error}')
    result={'passed':True,'verified_at':stamp(),'gpu_slot':slot,'visible_gpu_uuid':visible,
        'initial_parameter_sha256_by_seed':initial,'parameter_counts':counts,
        'legacy_128_update_parameter_max_error':error,'numerical_verification_updates':256,
        'scope':'128 updates in frozen original code and128 in new code, same query stream and initialization; no scientific condition or new evaluation score.'}
    write(out/'summary.json',result);write(out/'status.json',{'status':'completed','updated_at':stamp(),'pid':os.getpid()})
    return result


def evaluate_fit(predict,params,features,labels_xy,offset,scale,train_count):
    normalized=[]
    for at in range(0,len(features),512):normalized.append(np.asarray(predict(params,features[at:at+512])))
    normalized=np.concatenate(normalized);xy=normalized*scale+offset
    error=np.linalg.norm(xy-labels_xy,axis=1);target=(labels_xy-offset)/scale
    squared=np.mean((normalized-target)**2,axis=1)
    return {'training_xy_error_m':float(error[:train_count].mean()),'validation_xy_error_m':float(error[train_count:].mean()),
            'training_normalized_mse':float(squared[:train_count].mean()),'validation_normalized_mse':float(squared[train_count:].mean())},error


def train(root,condition,seed,extension=None):
    root=Path(root);cfg=read(root/'config.json');out=root/'jobs'/f'train__{condition}__s{seed}'
    out.mkdir(parents=True,exist_ok=False);visible=device_contract(cfg)
    if extension is None:
        if condition not in cfg['new_label_conditions']:raise ValueError('Unregistered core training condition')
    else:
        registration=read(root/'extensions'/extension/'protocol.json')
        if condition!=registration['condition'] or seed not in cfg['seeds']:
            raise ValueError('Unregistered extension training condition')
        if registration['training_updates_per_network']!=cfg['training_updates']:
            raise ValueError('Extension changes the matched student training budget')
    import jax
    with np.load(root/'inputs/queries.npz') as z:q={k:z[k] for k in z.files}
    label_meta=read(root/'labels'/condition/'metadata.json');label_path=root/'labels'/condition/'labels.npz'
    if sha(label_path)!=label_meta['labels_sha256'] or label_meta['fallbacks']:raise ValueError('Unverified training labels')
    with np.load(label_path) as z:label_xy=z['label_state'].copy()
    features=query_features(q);labels=((label_xy-q['offset'])/q['scale']).astype(np.float32)
    _,state,update,predict,initial=construction(cfg,seed)
    expected=read(root/'jobs/preflight_gpu0/summary.json')['initial_parameter_sha256_by_seed'][str(seed)]
    if initial!=expected:raise ValueError('Training initialization differs from the cross-device preflight')
    protocol={'created_at':stamp(),'condition':condition,'seed':seed,'updates':cfg['training_updates'],'milestones':cfg['milestones'],
        'initial_parameter_sha256':initial,'parameter_count':133890,'visible_gpu_uuid':visible,'logical_devices':[str(d) for d in jax.devices()],
        'queries_sha256':cfg['query_sha256'],'labels_sha256':label_meta['labels_sha256'],'teacher_version':label_meta['teacher_version'],
        'sampling_seed':cfg['sampling_seed']+seed,'batch_size':cfg['batch_size'],'learning_rate':cfg['learning_rate'],
        'training_queries':cfg['training_queries'],'validation_queries':cfg['validation_queries'],
        'optimizer':'Adam from new matching initialization','execution_model_updates':0}
    if extension is not None:
        protocol['extension_protocol_sha256']=sha(root/'extensions'/extension/'protocol.json')
    write(out/'protocol.json',protocol)
    rng=np.random.default_rng(cfg['sampling_seed']+seed);stream=hashlib.sha256();history=[];started=time.monotonic();cpu0=os.times();checkpoints=[]
    batch_digests=np.empty((cfg['training_updates'],32),np.uint8)
    for step in range(1,cfg['training_updates']+1):
        indices=rng.integers(cfg['training_queries'],size=cfg['batch_size'])
        encoded=indices.astype(np.int64).tobytes();stream.update(encoded)
        batch_digests[step-1]=np.frombuffer(hashlib.sha256(encoded).digest(),dtype=np.uint8)
        state,loss=update(state,features[indices],labels[indices])
        if step==1 or step%1000==0:
            scalar=float(loss)
            if not np.isfinite(scalar):raise FloatingPointError('Student loss is not finite')
            val=[]
            for at in range(cfg['training_queries'],len(features),512):val.append(np.asarray(predict(state.params,features[at:at+512])))
            pred=np.concatenate(val)*q['scale']+q['offset']
            row={'step':step,'batch_loss':scalar,'validation_xy_error_m':float(np.linalg.norm(pred-label_xy[cfg['training_queries']:],axis=1).mean()),
                 'seconds':time.monotonic()-started};history.append(row);write(out/'history.json',history)
            write(out/'status.json',{'status':'running','updated_at':stamp(),'pid':os.getpid(),'step':step,'total':cfg['training_updates']})
        if step in cfg['milestones']:
            metrics,error=evaluate_fit(predict,state.params,features,label_xy,q['offset'],q['scale'],cfg['training_queries'])
            payload={'params':jax.device_get(state.params),'optimizer_state':jax.device_get(state.opt_state),
                'variant':'route_regression','condition':condition,'seed':seed,'hidden':cfg['hidden_dims'],'outputs':2,
                'offset':q['offset'],'scale':q['scale'],'nodes':q['nodes'],'steps':step,'rng_state':rng.bit_generator.state,
                'labels_sha256':label_meta['labels_sha256'],'metrics':metrics}
            cp=out/f'checkpoint_{step}.pkl'
            with cp.open('xb') as streamfile:pickle.dump(payload,streamfile,pickle.HIGHEST_PROTOCOL)
            write(cp.with_suffix('.json'),{'sha256':sha(cp),'condition':condition,'seed':seed,'steps':step,'parameter_count':133890})
            np.savez_compressed(out/f'fit_error_{step}.npz',xy_error=error)
            checkpoints.append({'step':step,'file':cp.name,'sha256':sha(cp),**metrics})
    np.savez_compressed(out/'batch_index_hashes.npz',sha256_bytes=batch_digests,steps=np.arange(1,cfg['training_updates']+1))
    cpu1=os.times();memory=jax.devices()[0].memory_stats()
    summary={'completed_at':stamp(),'condition':condition,'seed':seed,'updates':cfg['training_updates'],
        'checkpoints':checkpoints,'initial_parameter_sha256':initial,'common_query_indices_sha256':stream.hexdigest(),
        'batch_index_hashes_sha256':sha(out/'batch_index_hashes.npz'),
        'query_examples_seen':cfg['training_updates']*cfg['batch_size'],'validation_forward_batches':len(history)*40,
        'full_fit_forward_batches':len(checkpoints)*int(np.ceil(len(features)/512)),
        'wall_seconds':time.monotonic()-started,'process_user_cpu_seconds':cpu1.user-cpu0.user,'process_system_cpu_seconds':cpu1.system-cpu0.system,
        'process_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'device_memory_stats':memory,
        'visible_gpu_uuid':visible,'resource_scope':'Wall time includes compilation and audits. GPU device allocator statistics are not a profiler measure of active kernel time.'}
    if sha(label_path)!=label_meta['labels_sha256']:raise ValueError('Labels changed during training')
    write(out/'summary.json',summary);write(out/'status.json',{'status':'completed','updated_at':stamp(),'pid':os.getpid(),'updates':cfg['training_updates']})
    return summary
