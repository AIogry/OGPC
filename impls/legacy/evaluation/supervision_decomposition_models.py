"""Read-only full-query fitting audit of the original twelve Round4 planners."""
import os
from pathlib import Path
import pickle
import time
import numpy as np

from impls.runtime.artifacts import baseline_artifact, read, write, sha, stamp
from impls.legacy.utils.supervision_decomposition import statistics
from impls.legacy.utils.supervision_sources import verify_snapshot


def run(root, seed):
    root=Path(root);cfg=read(root/'config.json');out=root/'analysis/model_fit'/f'seed{seed}'
    out.mkdir(parents=True,exist_ok=False)
    verify_snapshot(root/'model_audit_source', root/'model_audit_source_manifest.json')
    import jax
    import jax.numpy as jnp
    from impls.legacy.networks.baseline_planner import model_class
    if jax.default_backend()!='gpu':raise ValueError('Read-only planner inference expected an authorized GPU')
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible not in {g['uuid'] for g in cfg['gpu_slots']}:raise ValueError('Unexpected physical device')
    with np.load(root/'inputs/queries.npz') as z:q={k:z[k] for k in z.files}
    features=np.concatenate(((q['states']-q['offset'])/q['scale'],(q['goals']-q['offset'])/q['scale'],
                             (q['goals']-q['states'])/q['scale']),axis=-1).astype(np.float32)
    n=cfg['training_queries'];all_rows=[];began=time.monotonic()
    for variant in ['trajectory_regression','trajectory_classification','route_regression','route_classification']:
        origin=baseline_artifact(cfg['origin'])/'jobs'/f'planner__seed{seed}__{variant}';cp=origin/'planner.pkl'
        digest=sha(cp)
        if digest!=read(origin/'planner.json')['sha256']:raise ValueError('Original planner changed')
        with cp.open('rb') as stream:data=pickle.load(stream)
        label=variant.split('_')[0];classification=variant.endswith('classification')
        model=model_class()(tuple(data['hidden']),data['outputs']);params=jax.device_put(data['params'])
        @jax.jit
        def infer(x,target_xy,target_class):
            prediction=model.apply({'params':params},x)
            if classification:
                ids=jnp.argmax(prediction,axis=-1)
                xy=jnp.asarray(data['nodes'])[ids]
                losses=-jnp.take_along_axis(jax.nn.log_softmax(prediction),target_class[:,None],axis=1)[:,0]
                correct=ids==target_class
            else:
                xy=prediction*jnp.asarray(data['scale'])+jnp.asarray(data['offset'])
                normalized=(target_xy-jnp.asarray(data['offset']))/jnp.asarray(data['scale'])
                losses=jnp.mean((prediction-normalized)**2,axis=-1)
                correct=jnp.zeros(len(x),bool)
            return xy,losses,correct
        prediction=np.empty((len(features),2),np.float32);losses=np.empty(len(features),np.float32);correct=np.empty(len(features),bool)
        t0=time.monotonic()
        # Separate training/validation partitions preserve the historical 512-row validation batches.
        for lo,hi in [(0,n),(n,len(features))]:
            for at in range(lo,hi,512):
                stop=min(at+512,hi)
                pred,loss,hit=infer(features[at:stop],q[label][at:stop],q[label+'_class'][at:stop])
                prediction[at:stop]=np.asarray(pred);losses[at:stop]=np.asarray(loss);correct[at:stop]=np.asarray(hit)
        error=np.linalg.norm(prediction-q[label],axis=1)
        if not np.isfinite(prediction).all() or not np.isfinite(losses).all():raise FloatingPointError('Nonfinite planner audit')
        expected=read(origin/'summary.json')['heldout_mean_xy_error']
        actual=float(error[n:].mean())
        if abs(actual-expected)>1e-4:raise ValueError(f'Historical validation mismatch:{variant}:{actual}:{expected}')
        if sha(cp)!=digest:raise ValueError('Checkpoint changed during read-only audit')
        np.savez_compressed(out/(variant+'.npz'),prediction=prediction,xy_error=error,per_query_loss=losses,correct_class=correct)
        row={'seed':seed,'variant':variant,'source_checkpoint':str(cp),'checkpoint_sha256':digest,'parameter_count':sum(x.size for x in jax.tree_util.tree_leaves(params)),
             'training':{'queries':n,'mean_loss':float(losses[:n].mean()),'xy_error_m':statistics(error[:n])},
             'validation':{'queries':len(features)-n,'mean_loss':float(losses[n:].mean()),'xy_error_m':statistics(error[n:])},
             'classification_accuracy':{'training':float(correct[:n].mean()),'validation':float(correct[n:].mean())} if classification else None,
             'historical_validation_mean_xy_error':expected,'validation_reproduction_absolute_error':abs(actual-expected),
             'seconds':time.monotonic()-t0,'arrays_sha256':sha(out/(variant+'.npz'))}
        all_rows.append(row);write(out/'status.json',{'status':'running','updated_at':stamp(),'pid':os.getpid(),'completed_variants':len(all_rows),'last_variant':variant})
    write(out/'summary.json',{'passed':True,'audited_at':stamp(),'seed':seed,'rows':all_rows,'queries_sha256':cfg['query_sha256'],
        'visible_gpu_uuid':visible,'logical_devices':[str(x) for x in jax.devices()],'seconds':time.monotonic()-began,
        'scope':'Frozen original planner inference on all500k training/20k held-out queries; no optimization or physical environment execution. Full-training prediction error is distinct from the last historical minibatch loss.'})
    write(out/'status.json',{'status':'completed','updated_at':stamp(),'pid':os.getpid()})
    return all_rows
