"""Frozen-value weighting for the existing route/trajectory planner factorial."""
from pathlib import Path
import hashlib
import numpy as np
from impls.runtime.artifacts import read,write,status,policy_for,sha,stamp


def preflight(root,job,output,platform='gpu'):
    root,output=Path(root),Path(output);cfg=read(root/'config.json');p=policy_for(root,job,platform=platform)
    if p.method!='coghp' or p.record['env']!='pointmaze-giant-navigate-v0':raise ValueError('CoGHP Point teacher only')
    import jax
    import jax.numpy as jnp
    from impls.legacy.networks.baseline_planner import model_class,planner_loss
    with np.load(root/'planner_data/queries.npz') as z:data={k:z[k] for k in z.files}
    outputs={};metrics={};n=cfg['planner_training_queries'];alpha=p.config['high_alpha']
    def values(states,goals):
        out=[]
        for at in range(0,len(states),2048):
            out.append(np.asarray(p.value(jnp.asarray(states[at:at+2048]),jnp.asarray(goals[at:at+2048]))))
        result=np.concatenate(out)
        if not np.isfinite(result).all():raise FloatingPointError('Teacher value is not finite')
        return result
    start_value=values(data['states'],data['goals'])
    for label in ('trajectory','route'):
        advantage=values(data[label],data['goals'])-start_value
        raw=np.exp(np.minimum(advantage.astype(np.float64)*alpha,np.log(100.)))
        mean=float(raw[:n].mean())
        if not mean>0:raise ValueError('No positive training weight')
        outputs[label]=(raw/mean).astype(np.float32)
        metrics[label]={'training_raw_weight_mean':mean,'training_clipped_fraction':float(np.mean(raw[:n]>=100.-1e-10)),
            'validation_normalized_weight_mean':float(outputs[label][n:].mean()),
            'training_advantage_mean':float(advantage[:n].mean())}
    features=np.concatenate(((data['states']-data['offset'])/data['scale'],
        (data['goals']-data['offset'])/data['scale'],(data['goals']-data['states'])/data['scale']),axis=-1).astype(np.float32)
    checks=[]
    for classification in (False,True):
        model=model_class()(tuple(cfg['planner_hidden_dims']),len(data['nodes']) if classification else 2)
        params=model.init(jax.random.PRNGKey(p.record['seed']),jnp.zeros((1,6)))['params']
        x=jnp.asarray(features[:256]);y=jnp.asarray(data['trajectory_class'][:256] if classification else
            ((data['trajectory'][:256]-data['offset'])/data['scale']).astype(np.float32))
        reference,gr=jax.value_and_grad(lambda par:planner_loss(model,par,x,y,classification))(params)
        weighted,gw=jax.value_and_grad(lambda par:planner_loss(model,par,x,y,classification,jnp.ones(256)))(params)
        error=max(float(np.max(np.abs(np.asarray(a)-np.asarray(b)))) for a,b in zip(jax.tree_util.tree_leaves(gr),jax.tree_util.tree_leaves(gw)))
        if not np.allclose(float(reference),float(weighted),rtol=1e-6,atol=1e-6) or error>1e-6:
            raise AssertionError('Unit-weight planner loss/gradient differs')
        checks.append({'classification':classification,'loss':float(reference),'unit_weight_loss':float(weighted),'gradient_max_abs_error':error})
    dest=root/'weights'/f"seed{p.record['seed']}.npz";dest.parent.mkdir(exist_ok=True)
    if dest.exists():raise FileExistsError(dest)
    np.savez_compressed(dest,**outputs)
    meta={'sha256':sha(dest),'queries_sha256':sha(root/'planner_data/queries.npz'),
        'teacher_model':job,'teacher_checkpoint_sha256':p.record['checkpoint_sha256'],'high_alpha':alpha,
        'normalization':'One training-set mean per label type; validation uses training mean. Same raw-state label weight shared by regression and classification.',
        'platform':platform,'metrics':metrics,'checks':checks}
    write(dest.with_suffix('.json'),meta);write(output/'summary.json',{'passed':True,**meta})
    p.env.close();status(output,'completed',stage='planner_weight_preparation',seed=p.record['seed'])


def verify_queries(root):
    root=Path(root);cfg=read(root/'config.json');results=[]
    expected={}
    for seed in cfg['planner_seeds']:
        rng=np.random.default_rng(cfg['sampling_seed']+seed);h=hashlib.sha256()
        for _ in range(cfg['planner_steps']):h.update(rng.integers(cfg['planner_training_queries'],size=cfg['planner_batch_size']).astype(np.int64).tobytes())
        expected[seed]=h.hexdigest()
    for job in read(root/'jobs.json'):
        if job['kind']!='planner' or not job['condition'].endswith('_awr'):continue
        out=root/'jobs'/job['id']
        if not(out/'status.json').exists() or read(out/'status.json')['status']!='completed':continue
        summary=read(out/'summary.json')
        if summary['common_query_indices_sha256']!=expected[job['seed']]:raise ValueError('Planner batch recipe differs')
        results.append(job['id'])
    result={'verified_at':stamp(),'passed':True,'checked_weighted_planners':results,'expected_streams':expected,
        'scope':'New weighted runs have full index hashes. Old unweighted controls are supported by original frozen code/configuration and input hashes; no old batch hash is invented.'}
    write(root/'analysis/query_pairing.json',result);return result
