"""Factor the original hierarchical AWR losses for read-only mechanism audits.

These functions are not used by the registered Round5 training workers. The
native mode is checked against each original agent before interpreting variants.
"""

MODES = ('native', 'unit', 'normalized', 'matched_mean')


def transform_weights(weights, mode):
    import jax.numpy as jnp
    if mode == 'native': return weights
    if mode == 'unit': return jnp.ones_like(weights)
    if mode == 'normalized': return weights/jnp.maximum(weights.mean(), 1e-8)
    if mode == 'matched_mean': return jnp.ones_like(weights)*weights.mean()
    raise ValueError(mode)


def actor_components(agent, method, batch, params, rng):
    import jax
    import jax.numpy as jnp
    s = batch['observations']; g = batch['high_actor_goals']
    def weights(start, end, goal, module, alpha):
        v1, v2 = agent.network.select(module)(start, goal)
        n1, n2 = agent.network.select(module)(end, goal)
        # Keep the exact native arithmetic for the parity check below.
        adv = (n1+n2)/2 - (v1+v2)/2
        return adv, jnp.minimum(jnp.exp(alpha*adv), 100.)
    pieces = []
    if method in ('hiql', 'ota'):
        high_module = 'high_value' if method == 'ota' else 'value'
        low_module = 'low_value' if method == 'ota' else 'value'
        adv, w = weights(s, batch['high_actor_targets'], g, high_module, agent.config['high_alpha'])
        dist = agent.network.select('high_actor')(s, g, params=params)
        target = agent.network.select('goal_rep')(jnp.concatenate([s, batch['high_actor_targets']], axis=-1))
        pieces.append({'name': 'high', 'advantage': adv, 'weights': w, 'log_prob': dist.log_prob(target)})
        low_goal = batch['low_actor_goals']
        reps = agent.network.select('goal_rep')(jnp.concatenate([s, low_goal], axis=-1), params=params)
        if not agent.config['low_actor_rep_grad']: reps = jax.lax.stop_gradient(reps)
        low = agent.network.select('low_actor')(s, reps, goal_encoded=True, params=params)
    elif method == 'coghp':
        m = agent.config['num_subgoals']
        if m <= 0: raise ValueError('This audit expects the registered hierarchical CoGHP')
        expanded = jnp.repeat(s[:, None], m, axis=1)
        reps = agent.network.select('goal_rep')(jnp.concatenate([expanded, batch['high_actor_targets']], axis=-1), params=params)
        highs, low, _ = agent.network.select('actor_mixer')(s, g, rng, subgoal_reps=reps,
            action_seq=batch['actions'], params=params)
        targets = agent.network.select('goal_rep')(jnp.concatenate([expanded, batch['high_actor_targets']], axis=-1))
        for i in range(m):
            adv, w = weights(s, batch['high_actor_targets'][:, i], g, 'value', agent.config['high_alpha'])
            pieces.append({'name': f'high_{i}', 'advantage': adv, 'weights': w,
                           'log_prob': highs[i].log_prob(targets[:, i])})
        low_goal = batch['high_actor_targets'][:, -1]
        low_module = 'value'
    else:
        raise ValueError('Hierarchical AWR audit only: '+method)
    adv, w = weights(s, batch['next_observations'], low_goal, low_module, agent.config['low_alpha'])
    pieces.append({'name': 'low', 'advantage': adv, 'weights': w, 'log_prob': low.log_prob(batch['actions'])})
    return pieces


def actor_weight_loss(agent, method, batch, params, rng, mode='native'):
    pieces = actor_components(agent, method, batch, params, rng)
    means = [-(transform_weights(p['weights'], mode)*p['log_prob']).mean() for p in pieces]
    if method == 'coghp':
        m = agent.config['num_subgoals']; high = 0.
        for i in range(m):
            high += (means[i]/agent.config['subgoal_steps'])*(agent.config['high_discount']**(m-i-1))
        return high/m + means[-1]
    return means[0]+means[1]
