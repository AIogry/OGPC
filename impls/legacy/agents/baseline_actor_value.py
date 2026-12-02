"""Actor/value interventions on the original, immutable baseline agent classes.

No network is added. An update retains the baseline optimizer and target-network
convention. Frozen blocks restore both parameters and Adam moments, so momentum
cannot silently move a supposedly frozen critic or representation.
"""
import copy
import numpy as np


HIERARCHICAL = ('hiql', 'ota', 'coghp')
TD_METHODS = ('gcivl', 'gciql', 'hiql', 'coghp')
DDPG_METHODS = ('gciql', 'crl', 'qrl', 'mqe')
AWR_METHODS = ('gcivl', 'hiql', 'ota', 'coghp')


def arms_for(method):
    arms = ['joint']
    if method == 'gcbc':
        return arms
    arms += ['actor_only', 'value_then_actor']
    if method in HIERARCHICAL:
        arms += ['joint_fixed_rep']
    if method in ('hiql', 'ota'):
        arms += ['high_actor_only']
    if method in AWR_METHODS:
        arms += ['actor_unweighted']
    if method in DDPG_METHODS:
        arms += ['actor_bc_tenth', 'actor_bc_tenfold']
    if method in TD_METHODS:
        arms += ['joint_td5', 'joint_td25']
    return arms


def phase_for(arm, step, steps):
    if arm == 'value_then_actor':
        return 'value_only' if step <= steps // 2 else 'actor_only'
    if arm.startswith('actor_'):
        return 'actor_only'
    return arm if arm in ('high_actor_only', 'joint_fixed_rep') else 'joint'


def config_for(original, arm):
    c = copy.deepcopy(original)
    if arm == 'actor_unweighted':
        for key in ('alpha', 'low_alpha', 'high_alpha'):
            if key in c:
                c[key] = 0.
    elif arm in ('actor_bc_tenth', 'actor_bc_tenfold'):
        c['alpha'] *= .1 if arm.endswith('tenth') else 10.
    return c


def mutable_modules(params, phase):
    actor = {k for k in params if 'actor' in k}
    if phase == 'actor_only':
        return actor
    if phase == 'high_actor_only':
        if 'modules_high_actor' not in params:
            raise ValueError('This architecture has no separate high actor block')
        return {'modules_high_actor'}
    if phase == 'low_actor_only':
        if 'modules_low_actor' not in params:
            raise ValueError('This architecture has no separate low actor block')
        return {'modules_low_actor'}
    if phase == 'value_only':
        return set(params) - actor
    if phase == 'joint_fixed_rep':
        if 'modules_goal_rep' not in params:
            raise ValueError('No shared goal representation')
        return set(params) - {'modules_goal_rep'}
    if phase != 'joint':
        raise ValueError(phase)
    return set(params)


def restore_frozen(old, new, allowed):
    """Restore leaves addressed by a module name, including optimizer slots."""
    import jax
    def select(path, before, after):
        modules = [p.key for p in path if isinstance(getattr(p, 'key', None), str)
                   and p.key.startswith('modules_')]
        return before if modules and modules[0] not in allowed else after
    return new.replace(
        params=jax.tree_util.tree_map_with_path(select, old.params, new.params),
        opt_state=jax.tree_util.tree_map_with_path(select, old.opt_state, new.opt_state),
    )


def sample_with_goal_indices(ds, size, idxs, rng):
    """Observe the native sampler's first ordinary goal draw without changing it."""
    calls = []
    original = ds.sample_goals
    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(np.asarray(result).copy())
        return result
    ds.sample_goals = capture
    try:
        batch = ds.sample(size, idxs=idxs, rng=rng)
    finally:
        ds.sample_goals = original
    if not calls:
        raise ValueError('Native sampler made no ordinary goal draw')
    if not np.array_equal(ds.get_observations(calls[0]), batch['value_goals']):
        raise ValueError('Captured indices do not describe the native value goals')
    return batch, calls[0]


def segment_return(idxs, goal_idxs, terminal_locs, horizon, gamma):
    """Exact negative-reward n-step return, with reward evaluated at s_t.

    Recording boundaries shorten the segment and bootstrap at its final state;
    they are not physical goal terminals. Never cross into the next trajectory.
    A goal at the bootstrap endpoint remains a bootstrap, matching native n=1.
    """
    idxs, goal_idxs = np.asarray(idxs), np.asarray(goal_idxs)
    ends = terminal_locs[np.searchsorted(terminal_locs, idxs)]
    n = np.minimum(horizon, ends - idxs)
    if np.any(n < 1):
        raise ValueError('Cannot start a transition at a final observation')
    delta = goal_idxs - idxs
    hit = (delta >= 0) & (delta < n)
    costs = np.where(hit, delta, n)
    rewards = -costs.astype(float) if gamma == 1. else -(1. - gamma ** costs) / (1. - gamma)
    bootstrap = gamma ** n * (~hit)
    return idxs + n, rewards.astype(np.float32), bootstrap.astype(np.float32), n


def recording_endpoints(ds):
    """Locate final observations, not the sampler's last-transition markers.

    OGBench compact data mark both the last valid transition and its following
    final observation as `terminal`. Only the latter has valids=0. The native
    goal sampler's terminal_locs must stay unchanged; multi-step rollouts use
    the true final observation so the last valid one-step transition is kept.
    """
    if not hasattr(ds, '_segment_recording_endpoints'):
        if 'valids' not in ds.dataset or 'next_observations' in ds.dataset:
            raise ValueError('Registered multi-step intervention requires compact OGBench data')
        endpoints = np.flatnonzero(np.asarray(ds.dataset['valids']) == 0)
        if not len(endpoints) or endpoints[-1] != len(ds.dataset['observations'])-1:
            raise ValueError('Compact recording has no final observation boundary')
        if np.any(np.asarray(ds.dataset['terminals'])[endpoints] <= 0):
            raise ValueError('Invalid observation lacks a terminal marker')
        ds._segment_recording_endpoints = endpoints
    return ds._segment_recording_endpoints


def add_segment_batch(ds, batch, idxs, goal_idxs, horizon, gamma):
    endpoints, rewards, discount, lengths = segment_return(idxs, goal_idxs, recording_endpoints(ds), horizon, gamma)
    return {**batch, 'segment_next': ds.get_observations(endpoints),
            'segment_rewards': rewards, 'segment_discount': discount,
            'segment_lengths': lengths.astype(np.float32)}


def critic_loss(agent, method, batch, params, rng):
    """Original critic terms only; do not let CoGHP actor gradients train phi."""
    import jax
    terms = []
    if method == 'ota':
        terms = [('low_value', agent.low_value_loss(batch, params)),
                 ('high_value', agent.high_value_loss(batch, params))]
    elif method == 'gciql':
        terms = [('value', agent.value_loss(batch, params)), ('critic', agent.critic_loss(batch, params))]
    elif method == 'crl':
        terms = [('critic', agent.contrastive_loss(batch, params, 'critic'))]
    elif method == 'mqe':
        _, key = jax.random.split(rng)
        terms = [('critic', agent.critic_loss(batch, params, key))]
    elif method == 'qrl':
        terms = [('value', agent.value_loss(batch, params)), ('dynamics', agent.dynamics_loss(batch, params))]
    elif method in ('gcivl', 'hiql', 'coghp'):
        terms = [('value', agent.value_loss(batch, params))]
    else:
        raise ValueError(method)
    return sum(x[1][0] for x in terms), {f'{name}/{k}': v for name, (_, info) in terms for k, v in info.items()}


def segment_loss(agent, method, batch, params):
    import jax.numpy as jnp
    s, g = batch['observations'], batch['value_goals']
    r, d = batch['segment_rewards'], batch['segment_discount']
    if method == 'gciql':
        nv = agent.network.select('value')(batch['segment_next'], g)
        target = r + d * nv
        q1, q2 = agent.network.select('critic')(s, g, batch['actions'], params=params)
        loss = ((q1 - target) ** 2 + (q2 - target) ** 2).mean()
        return loss, {'target_mean': target.mean(), 'segment_length': batch['segment_lengths'].mean()}
    n1, n2 = agent.network.select('target_value')(batch['segment_next'], g)
    q1, q2 = r + d * n1, r + d * n2
    t1, t2 = agent.network.select('target_value')(s, g)
    adv = jnp.minimum(q1, q2) - (t1 + t2) / 2
    v1, v2 = agent.network.select('value')(s, g, params=params)
    loss = agent.expectile_loss(adv, q1-v1, agent.config['expectile']).mean()
    loss += agent.expectile_loss(adv, q2-v2, agent.config['expectile']).mean()
    return loss, {'target_mean': ((q1+q2)/2).mean(), 'segment_length': batch['segment_lengths'].mean()}


def make_update(method, phase='joint', multistep=False):
    import jax
    @jax.jit
    def update(agent, batch):
        if phase == 'joint' and not multistep:
            return agent.update(batch)
        new_rng, rng = jax.random.split(agent.rng)
        def loss_fn(params):
            if phase == 'value_only':
                loss, info = critic_loss(agent, method, batch, params, rng)
            else:
                # Unselected modules are restored below. For all registered
                # architectures critic terms have no actor-parameter gradients.
                loss, info = agent.total_loss(batch, params, rng=rng)
            if multistep:
                if method not in TD_METHODS:
                    raise ValueError('No registered n-step intervention for this method')
                old, _ = (agent.critic_loss(batch, params) if method == 'gciql'
                          else agent.value_loss(batch, params))
                extra, ei = segment_loss(agent, method, batch, params)
                loss += .5 * (extra - old)
                info = {**info, **{'segment/'+k: v for k, v in ei.items()}, 'segment/loss': extra}
            return loss, info
        network, info = agent.network.apply_loss_fn(loss_fn=loss_fn)
        if method == 'ota':
            agent.target_update(network, 'low_value')
            agent.target_update(network, 'high_value')
        elif method == 'gciql':
            agent.target_update(network, 'critic')
        elif method in ('gcivl', 'hiql', 'coghp'):
            agent.target_update(network, 'value')
        network = restore_frozen(agent.network, network, mutable_modules(agent.network.params, phase))
        return agent.replace(network=network, rng=new_rng), info
    return update


def module_differences(jax, before, after):
    return {k: max(float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
                   for a, b in zip(jax.tree_util.tree_leaves(before[k]), jax.tree_util.tree_leaves(after[k])))
            for k in before}


def signal_diagnostics(agent, method, batch):
    """Describe the actual actor-training signal, not a graph-oracle label."""
    import jax
    import jax.numpy as jnp
    result = {}
    if method in AWR_METHODS:
        if method == 'gcivl':
            pairs = [('actor', batch['next_observations'], batch['actor_goals'], 'value', agent.config['alpha'])]
        elif method == 'coghp':
            pairs = [(f'high_{i}', batch['high_actor_targets'][:, i], batch['high_actor_goals'], 'value', agent.config['high_alpha'])
                     for i in range(agent.config['num_subgoals'])]
        else:
            pairs = [('high', batch['high_actor_targets'], batch['high_actor_goals'],
                      'high_value' if method == 'ota' else 'value', agent.config['high_alpha'])]
        for label, end, goal, module, alpha in pairs:
            v = jnp.mean(jnp.asarray(agent.network.select(module)(batch['observations'], goal)), axis=0)
            nv = jnp.mean(jnp.asarray(agent.network.select(module)(end, goal)), axis=0)
            adv = np.asarray(nv-v)
            w = np.exp(np.minimum(adv * alpha, np.log(100.)))
            result[label] = {'value_min': float(v.min()), 'value_max': float(v.max()),
                'advantage_mean': float(adv.mean()), 'advantage_std': float(adv.std()),
                'positive_fraction': float(np.mean(adv > 0)), 'weight_mean': float(w.mean()),
                'clipped_fraction': float(np.mean(adv * alpha >= np.log(100.))),
                'effective_weight_fraction': float(w.sum()**2/(len(w)*np.square(w).sum()+1e-30))}
    if method in DDPG_METHODS:
        def term(params, key):
            return agent.actor_loss(batch, params, jax.random.PRNGKey(17))[1][key]
        grad_q = jax.grad(lambda p: term(p, 'q_loss'))(agent.network.params)['modules_actor']
        grad_bc = jax.grad(lambda p: term(p, 'bc_loss'))(agent.network.params)['modules_actor']
        qa, ba = [jnp.concatenate([x.ravel() for x in jax.tree_util.tree_leaves(t)]) for t in (grad_q, grad_bc)]
        nq, nb = jnp.linalg.norm(qa), jnp.linalg.norm(ba)
        result['actor'] = {'q_gradient_norm': float(nq), 'bc_gradient_norm': float(nb),
            'q_to_bc_gradient_ratio': float(nq/(nb+1e-30)),
            'q_bc_gradient_cosine': float(jnp.dot(qa,ba)/(nq*nb+1e-30))}
    return result
