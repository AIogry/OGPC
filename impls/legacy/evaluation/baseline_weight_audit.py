"""Offline, CPU-only audit of hierarchical AWR weights and actor gradients."""
import copy
import hashlib
from pathlib import Path
import numpy as np
from impls.legacy.agents.baseline_actor_weights import actor_components, actor_weight_loss, MODES
from impls.runtime.artifacts import read, write, status, policy_for, sha
from impls.legacy.utils.baseline_training import sampler_class


def capture_goal_indices(ds, size, indices, rng):
    """Observe exact index-to-array assignments without resampling anything."""
    original = ds.get_observations; calls = []
    def observe(idxs):
        observations = original(idxs)
        calls.append((observations, np.asarray(idxs).copy()))
        return observations
    before = copy.deepcopy(rng.bit_generator.state)
    ds.get_observations = observe
    try: batch = ds.sample(size, idxs=indices, rng=rng, evaluation=True)
    finally: ds.get_observations = original
    found = {}
    for key in ('value_goals', 'high_actor_goals', 'high_actor_targets', 'low_actor_goals'):
        if key not in batch: continue
        matches = [idx for obs, idx in calls if obs is batch[key]]
        if len(matches) != 1: raise ValueError('Cannot identify native goal assignment: '+key)
        found[key] = matches[0]
    return batch, found, before


def statistics(weights, advantages):
    w = np.asarray(weights, dtype=np.float64); a = np.asarray(advantages, dtype=np.float64)
    if not len(w): return {'samples': 0}
    return {'samples': len(w), 'weight_mean': float(w.mean()), 'weight_median': float(np.median(w)),
        'clipped_fraction': float(np.mean(w>=100.)), 'weight_below_one_fraction': float(np.mean(w<1.)),
        'weight_below_point01_fraction': float(np.mean(w<.01)),
        'positive_advantage_fraction': float(np.mean(a>0)),
        'advantage_mean': float(a.mean()), 'advantage_sd': float(a.std()),
        'effective_weight_fraction': float(w.sum()**2/(len(w)*np.square(w).sum()+1e-30))}


def gradients(agent, method, batch, rng):
    import jax
    import jax.numpy as jnp
    modules = [k for k in agent.network.params if 'actor' in k]
    def vector(tree, module):
        return jnp.concatenate([x.reshape(-1) for x in jax.tree_util.tree_leaves(tree[module])])
    def original(params):
        if method == 'coghp': return agent.actor_loss(batch, params, rng)[0]
        return agent.high_actor_loss(batch, params)[0]+agent.low_actor_loss(batch, params)[0]
    native_loss, native_grad = jax.value_and_grad(original)(agent.network.params)
    rows = {}; vectors = {}
    for mode in MODES:
        loss, grad = jax.value_and_grad(lambda params: actor_weight_loss(agent, method, batch, params, rng, mode))(agent.network.params)
        per_module = {}
        for module in modules:
            x = vector(grad, module); ref = vector(native_grad, module)
            if mode == 'native' and not np.allclose(np.asarray(x), np.asarray(ref), rtol=2e-5, atol=2e-6):
                raise AssertionError(f'Native actor gradient differs for {module}')
            norm, refnorm = float(jnp.linalg.norm(x)), float(jnp.linalg.norm(ref))
            per_module[module] = {'norm': norm,
                'cosine_to_native': float(jnp.dot(x,ref)/(norm*refnorm)) if norm*refnorm else None,
                'max_abs_delta_to_native': float(jnp.max(jnp.abs(x-ref)))}
            vectors[(mode, module)] = x
        if mode == 'native' and not np.allclose(float(loss),float(native_loss),rtol=2e-5,atol=2e-6):
            raise AssertionError('Native actor loss differs')
        rows[mode] = {'loss': float(loss), 'modules': per_module}
    for module in modules:
        unit, matched = vectors[('unit', module)], vectors[('matched_mean', module)]
        nu, nm = float(jnp.linalg.norm(unit)), float(jnp.linalg.norm(matched))
        correction = vectors[('native',module)]-matched
        nc = float(jnp.linalg.norm(correction))
        rows['matched_mean']['modules'][module].update(
            cosine_to_unit=float(jnp.dot(unit,matched)/(nu*nm)) if nu*nm else None,
            selection_correction_norm=nc,
            correction_to_mean_weight_bc_ratio=nc/nm if nm else None,
            correction_vs_mean_weight_bc_cosine=float(jnp.dot(correction,matched)/(nc*nm)) if nc*nm else None)
    return rows


def audit(root, job, output, batches=16, gradient_batches=2):
    import jax
    root, output = Path(root), Path(output)
    p = policy_for(root, job, platform='cpu')
    if p.method not in ('hiql', 'ota', 'coghp'): raise ValueError(p.method)
    if p.config['actor_p_randomgoal'] != 0. or p.config['frame_stack'] is not None:
        raise ValueError('Registered audit expects same-trajectory actor goals and unstacked states')
    from impls.legacy.utils.datasets import Dataset
    from ogbench.utils import load_dataset
    validation_path = Path(p.flags['dataset_dir'])/(p.record['env']+'-val.npz')
    data = load_dataset(str(validation_path), compact_dataset=True)
    ds = sampler_class(p.config['dataset_class'])(Dataset.create(seed=0, **data),p.config,rng=np.random.default_rng(0))
    del data
    # Only held-out offline records, no environment rollouts or online labels.
    size = int(p.config['batch_size']); index_rng = np.random.default_rng(17112026+91)
    goal_rng = np.random.default_rng(17112026+92); collected = {}; horizons = []; target_horizons = {}; gradient_rows = []
    digest = hashlib.sha256(); start_params = p.jax.tree_util.tree_map(lambda x: np.asarray(x).copy(), p.agent.network.params)
    component_fn = jax.jit(lambda a,b,k: tuple((c['weights'],c['advantage']) for c in actor_components(a,p.method,b,a.network.params,k)))
    for number in range(batches):
        idx = ds.dataset.get_random_idxs(size, rng=index_rng)
        batch, labels, before = capture_goal_indices(ds,size,idx,goal_rng)
        if number == 0:
            check_rng = np.random.default_rng(); check_rng.bit_generator.state = before
            native = ds.sample(size, idxs=idx, rng=check_rng, evaluation=True)
            if any(not np.array_equal(batch[k],native[k]) for k in batch): raise AssertionError('Instrumentation changed native batch')
            if goal_rng.bit_generator.state != check_rng.bit_generator.state: raise AssertionError('Instrumentation consumed RNG')
        horizon = labels['high_actor_goals']-idx
        if np.any(horizon<0): raise ValueError('Unexpected backward high goal')
        horizons.append(horizon); digest.update(idx.astype(np.int64).tobytes())
        _, key = p.jax.random.split(p.agent.rng)
        parts = component_fn(p.agent,batch,key)
        names = [f'high_{i}' for i in range(p.agent.config['num_subgoals'])]+['low'] if p.method=='coghp' else ['high','low']
        for name, (w,a) in zip(names,parts):
            collected.setdefault(name, {'weights':[], 'advantages':[]})
            collected[name]['weights'].append(np.asarray(w)); collected[name]['advantages'].append(np.asarray(a))
            if name == 'low':
                target_idx = labels['high_actor_targets'][:,-1] if p.method=='coghp' else labels['low_actor_goals']
            else:
                target_idx = labels['high_actor_targets'][:,int(name.split('_')[1])] if p.method=='coghp' else labels['high_actor_targets']
            target_horizons.setdefault(name,[]).append(target_idx-idx)
        if number<gradient_batches:
            gradient_rows.append({'batch':number, 'modes':gradients(p.agent,p.method,batch,key)})
        status(output,'running',stage='offline_weight_audit',batch=number+1,total=batches)
    for k in start_params:
        for a,b in zip(jax.tree_util.tree_leaves(start_params[k]),jax.tree_util.tree_leaves(p.agent.network.params[k])):
            if not np.array_equal(a,np.asarray(b)): raise AssertionError('Read-only audit changed model weights')
    h = np.concatenate(horizons); aggregate = {}; stratified = {}
    bands = [(0,25),(26,100),(101,250),(251,500),(501,1000),(1001,10**9)]
    for name, values in collected.items():
        w = np.concatenate(values['weights']); a = np.concatenate(values['advantages'])
        aggregate[name] = statistics(w,a); strata = []
        times = np.concatenate(target_horizons[name])
        aggregate[name]['target_future_steps_mean'] = float(times.mean())
        aggregate[name]['target_future_steps_median'] = float(np.median(times))
        for lo,hi in bands:
            mask = (h>=lo)&(h<=hi)
            strata.append({'future_goal_steps':[lo,hi], **statistics(w[mask],a[mask]),
                'sample_fraction':float(mask.mean()),'weight_mass_fraction':float(w[mask].sum()/(w.sum()+1e-30))})
        stratified[name] = strata
    write(output/'summary.json',{'job':job,'method':p.method,'environment':p.record['env'],'seed':p.record['seed'],
        'checkpoint_sha256':p.record['checkpoint_sha256'],'validation_dataset_sha256':sha(validation_path),
        'samples':len(h),'native_batch_size':size,'batches':batches,'gradient_batches':gradient_batches,
        'aggregate':aggregate,'by_future_goal_steps':stratified,'gradient_comparisons':gradient_rows,
        'native_sampling_unchanged':True,'model_parameters_unchanged':True,'state_indices_sha256':digest.hexdigest(),
        'protocol':{'data':'Original held-out offline trajectories, native sampler; same index/goal seeds across methods, samplers may consume them differently.',
            'native':'Original capped exp(alpha*advantage) weights and original high/low loss coefficients.',
            'unit':'Weights1 removes sample selection and changes their mean.',
            'normalized':'Original weights divided by their batch mean within each head.',
            'matched_mean':'Uniform weights equal to the native batch mean within each head.',
            'decomposition':'With frozen weights, weighted gradient = mean-weight BC gradient + sample-dependent correction. Matched_mean preserves weight mean, not gradient norm. Correction is measured per actor parameter module.',
            'strata':'All temporal strata refer to the high actor final goal. Each head also records its own target horizon; low weights still use the native local goal.',
            'scope':'Gradient and weight diagnostics, no learning steps committed, no task-performance claims. Native actor loss/gradient parity checked before interpreting modes; high and low weights both modified in global modes.'}})
    p.env.close();status(output,'completed',samples=len(h),gradient_batches=gradient_batches)
