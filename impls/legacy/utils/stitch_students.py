"""Prepare one reusable action cache and train students on matched sample streams."""
import hashlib
import os
from pathlib import Path
import pickle
import time

import numpy as np

from impls.runtime.artifacts import read, sha, stamp, use_local_diagnostics, write
from impls.runtime.sources import local_teacher_record
from impls.legacy.utils.supervision_decomposition import statistics
from impls.legacy.utils.supervision_decomposition_training import construction, query_features


def prepare_cache(root,cfg):
    root=Path(root);folder=root/'inputs';raw=read(root/'protocol.json')['dataset_identity']['train']
    if sha(raw['path'])!=raw['sha256']:raise ValueError('Raw data changed before cache preparation')
    with np.load(raw['path']) as data:obs=data['observations'].astype(np.float32)
    with np.load(folder/'normalization.npz') as z:norm=dict(z)
    n_train=cfg['training_queries'];banks={arm:[] for arm in cfg['conditions']}
    parts={which:[] for which in ('same','mixed')}; summary=read(folder/'summary.json')
    for split in ('train','validation'):
        file=folder/(split+'.npz'); assert sha(file)==summary['splits'][split]['sha256']
        with np.load(file) as q:
            s=obs[q['start']]
            for which in parts:
                parts[which].append(query_features({'states':s,'goals':obs[q[which+'_goal']],**norm}))
            for arm in banks:
                banks[arm].append(np.concatenate((s,q[arm+'_xy']),axis=1))
    for which,values in parts.items():np.save(folder/(which+'_features.npy'),np.concatenate(values))
    inputs=np.concatenate([np.concatenate(banks[a]) for a in cfg['conditions']]);unique,inv=np.unique(inputs,axis=0,return_inverse=True)
    inv=inv.reshape(len(cfg['conditions']),-1).astype(np.int32)
    if not np.array_equal(unique[inv.reshape(-1)],inputs):raise ValueError('Shared query cache is not invertible')
    np.save(folder/'teacher_inputs.npy',unique);np.savez_compressed(folder/'action_indices.npz',**dict(zip(cfg['conditions'],inv)))
    files=['same_features.npy','mixed_features.npy','teacher_inputs.npy','action_indices.npz']
    write(folder/'cache_plan.json',{'created_at':stamp(),'unique_state_landmark_queries':len(unique),'logical_queries':len(inputs),
        'row_order':'train then validation; shared inputs keyed by the four exact float32 coordinates of (s,u).',
        'train_rows_per_arm':n_train,'files':{f:sha(folder/f) for f in files}})
    print('Logical/unique teacher queries',len(inputs),len(unique),flush=True)


def teacher_identity(root,cfg):
    root=Path(root); art=root/'teacher/artifacts';protocol=read(root/'protocol.json');inv=read(root/'teacher/invocation.json')
    done=read(art/'completion.json');meta=read(art/'checkpoint_metadata.json');check=read(art/'checkpoint_1000000.json')
    f=read(art/'flags.json'); runtime=read(art/'reproducibility.json');cp=art/'params_1000000.pkl'
    if (done['status'],done['final_step'],f['env_name'],f['seed'],f['agent']['agent_name'],f['restore_path'])!=('completed',1000000,cfg['dataset'],0,'gcivl',None):
        raise ValueError('Stitch teacher is not the prespecified from-scratch final checkpoint')
    if runtime['jax_backend']!='gpu' or runtime['cuda_visible_devices']!='1' or runtime['data_sizes']['train_valid_transitions']!=1000000:
        raise ValueError('Unexpected teacher runtime or dataset')
    if f['agent']!=read(protocol['reference_flags'])['agent'] or sha(cp)!=check['sha256'] or meta['code_signature']!=protocol['teacher_code_signature']:
        raise ValueError('Teacher weights, original configuration, or source changed')
    for v in protocol['dataset_identity'].values():
        if sha(v['path'])!=v['sha256']:raise ValueError('Raw stitch data changed')
    record={'id':'gcivl__pointmaze-giant-stitch-v0__s0','method':'gcivl','env':cfg['dataset'],'seed':0,'source':protocol['teacher_source'],
        'source_signature':meta['code_signature'],'artifacts':str(art),'checkpoint':str(cp),'checkpoint_sha256':check['sha256'],
        'dataset_identity':protocol['dataset_identity'],'flags_sha256':sha(art/'flags.json'),'code_commit':f['experiment_git_commit'],
        'updates':done['final_step'],'temperature':f['eval_temperature'],'command':inv['command']}
    write(root/'teacher/identity.json',record)
    return record


def load_teacher(root, diagnostics=None):
    from importlib import import_module
    record=read(Path(root)/'teacher/identity.json')
    if sha(record['checkpoint'])!=record['checkpoint_sha256']:raise ValueError('Frozen checkpoint changed')
    use_local_diagnostics()
    return import_module('diagnostics.adapter').Policy(local_teacher_record(record), platform='cpu')


def action_labels(root,cfg,diagnostics=None):
    root=Path(root);folder=root/'inputs';plan=read(folder/'cache_plan.json');teacher=teacher_identity(root,cfg)
    for f,h in plan['files'].items():
        if sha(folder/f)!=h:raise ValueError('Cached inputs changed: '+f)
    p=load_teacher(root);z=np.load(folder/'teacher_inputs.npy',mmap_mode='r');n=len(z);bs=512
    actions=np.empty((n,2),np.float32);keys=np.zeros((bs,2),np.uint32)
    # At temperature zero GCIVL's action does not depend on RNG. Check both keys and padded batch shapes.
    sample=np.random.default_rng(20261118).choice(n,bs,replace=False);s=z[sample,:2];u=z[sample,2:]
    candidate=p.actions(s,u,keys);rng=np.random.default_rng(20261119);ak=rng.integers(0,2**32,size=keys.shape,dtype=np.uint32)
    expected=np.concatenate([p.actions(s[i:i+16],u[i:i+16],ak[i:i+16]) for i in range(0,bs,16)])
    if not np.array_equal(candidate,expected):raise ValueError('Frozen teacher actions vary by batch shape or key')
    t=time.monotonic()
    for i in range(0,n,bs):
        x=z[i:i+bs]; size=len(x)
        if size<bs:x=np.pad(x,((0,bs-size),(0,0)),mode='edge')
        actions[i:i+size]=p.actions(x[:,:2],x[:,2:],keys)[:size]
        if i%(bs*100)==0:write(folder/'label_progress.json',{'done':i+size,'total':n,'time':stamp()})
    if not np.isfinite(actions).all() or np.max(np.abs(actions))>1. or not np.array_equal(actions[sample],expected):raise ValueError('Invalid action labels')
    np.save(folder/'teacher_actions.npy',actions);p.env.close()
    write(folder/'action_labels.json',{'completed_at':stamp(),'teacher_sha256':teacher['checkpoint_sha256'],'cache_plan_sha256':sha(folder/'cache_plan.json'),
        'actions_sha256':sha(folder/'teacher_actions.npy'),'logical_queries':plan['logical_queries'],'unique_queries':n,
        'physical_teacher_inputs_including_padding_and_parity':((n+bs-1)//bs)*bs+2*bs,
        'teacher_batched_calls_for_labels':(n+bs-1)//bs,'additional_probe_batch_calls':1+bs//16,'seconds':time.monotonic()-t,
        'target':'Frozen temperature-zero GCIVL action for exact (s,landmark); no new state transition is inferred.'})


def train(root,cfg,arm,seed):
    import jax
    from flax.serialization import to_bytes
    root=Path(root);folder=root/'inputs';out=root/'students'/f'{arm}__s{seed}'
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('1','GPU-8c1feab3-0fcf-396d-1a2e-f12af187f066') or jax.default_backend()!='gpu' or len(jax.devices())!=1:
        raise ValueError('Student training requires physical GPU 1')
    labels=read(folder/'action_labels.json');plan=read(folder/'cache_plan.json')
    split=arm.split('_')[0];xp=folder/(split+'_features.npy'); checkpoint=out/'checkpoint_30000.pkl'
    for file,h in [(xp,plan['files'][xp.name]),(folder/'action_indices.npz',plan['files']['action_indices.npz']),(folder/'teacher_actions.npy',labels['actions_sha256'])]:
        if sha(file)!=h:raise ValueError('Student input changed: '+str(file))
    if checkpoint.exists():raise FileExistsError(checkpoint)
    out.mkdir(parents=True,exist_ok=True);x=np.load(xp,mmap_mode='r')
    with np.load(folder/'action_indices.npz') as z:indices=z[arm]
    y=np.load(folder/'teacher_actions.npy',mmap_mode='r')[indices];n=cfg['training_queries'];assert len(y)==len(x)==n+cfg['validation_queries']
    _,state,update,predict,initial=construction(cfg,seed)
    write(out/'training_config.json',{'created_at':stamp(),'arm':arm,'seed':seed,'training_rows':n,'steps':cfg['training_updates'],
        'hidden_dims':cfg['hidden_dims'],'output':'two raw action coordinates','batch_size':cfg['batch_size'],'loss':'MSE',
        'optimizer':'Adam','learning_rate':cfg['learning_rate'],'rng':cfg['sampling_seed']+seed,'initial_sha256':initial,
        'x_sha256':plan['files'][xp.name],'cache_indices_sha256':sha(folder/'action_indices.npz'),'actions_sha256':labels['actions_sha256'],
        'teacher_sha256':labels['teacher_sha256'],'normalization_sha256':sha(folder/'normalization.npz'),'device':os.environ['CUDA_VISIBLE_DEVICES'],
        'parameter_count':sum(a.size for a in jax.tree_util.tree_leaves(state.params))})
    rng=np.random.default_rng(cfg['sampling_seed']+seed);stream=hashlib.sha256();hist=[];start=time.monotonic()
    def validation():
        pred=np.concatenate([np.asarray(predict(state.params,x[k:k+512])) for k in range(n,len(x),512)])
        return np.linalg.norm(np.clip(pred,-1.,1.)-y[n:],axis=1)
    for step in range(1,cfg['training_updates']+1):
        ids=rng.integers(n,size=cfg['batch_size']);stream.update(ids.astype(np.int64,copy=False).tobytes())
        state,loss=update(state,x[ids],y[ids]);
        if step==1 or step%5000==0:
            loss=float(loss);errors=validation()
            if not np.isfinite(loss) or not np.isfinite(errors).all():raise ValueError('Nonfinite student fit')
            hist.append({'step':step,'batch_mse':loss,'validation_action_l2':float(errors.mean()),'time':stamp()});write(out/'history.json',hist)
    with np.load(folder/'normalization.npz') as z:norm=dict(z)
    data={'kind':'direct_action','params':jax.device_get(state.params),'optimizer_state':jax.device_get(state.opt_state),
          'model':arm,'seed':seed,'steps':step,'hidden':cfg['hidden_dims'],'outputs':2,**norm,'teacher_version':labels['teacher_sha256']}
    tmp=checkpoint.with_suffix('.tmp')
    with tmp.open('wb') as f:pickle.dump(data,f,pickle.HIGHEST_PROTOCOL)
    tmp.rename(checkpoint);digest=sha(checkpoint);write(checkpoint.with_suffix('.json'),{'sha256':digest,'updates':step})
    np.save(out/'validation_action_l2.npy',errors)
    with np.load(folder/'validation.npz') as q:
        changed=np.any(q['mixed_global_xy']!=q['mixed_local_xy'],axis=1);far=q[split+'_graph_distance']>=8.
        groups={'graph_distance_at_least_8m':far,'graph_distance_below_8m':~far}
        if split=='mixed':groups.update(cross=q['replaced'],unchanged_goals=~q['replaced'],changed_landmark=changed,unchanged_landmark=~changed)
        quality={k:statistics(errors[mask]) for k,mask in groups.items()}
    write(out/'summary.json',{'completed_at':stamp(),'arm':arm,'seed':seed,'updates':step,'checkpoint_sha256':digest,'parameter_sha256':hashlib.sha256(to_bytes(data['params'])).hexdigest(),
        'common_initial_sha256':initial,'batch_row_stream_sha256':stream.hexdigest(),'training_examples':step*cfg['batch_size'],
        'validation_action_l2_mean':float(errors.mean()),'validation_action_l2_by_group':quality,'elapsed_seconds':time.monotonic()-start})
    print(arm,seed,'complete',float(errors.mean()),flush=True)
