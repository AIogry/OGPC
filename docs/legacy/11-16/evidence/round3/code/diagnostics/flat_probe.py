"""Frozen flat-policy probes; no optimizer or environment transition is used.

The reported gradients are in action/actor-output space, not parameter space.
Each JIT takes the complete agent as a dynamic PyTree argument.  Scalar network
calls inside lax.map retain the reference actor's arithmetic shapes, while the
host processes a configurable, bounded number of queries at a time.
"""
from pathlib import Path

import numpy as np

from .common import sha256, status, write


def _stats(values):
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    good = np.isfinite(x)
    result = {"count": int(x.size), "finite_count": int(good.sum())}
    if not good.any():
        return result
    x = x[good]
    result.update(mean=float(x.mean()), min=float(x.min()), max=float(x.max()))
    for name, level in (("p01", .01), ("p05", .05), ("p25", .25),
                        ("p50", .5), ("p75", .75), ("p95", .95), ("p99", .99)):
        result[name] = float(np.quantile(x, level))
    return result


def _cosine(left, right, epsilon=1e-12):
    left, right = np.asarray(left, np.float64), np.asarray(right, np.float64)
    denominator = np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)
    result = np.full(denominator.shape, np.nan, np.float64)
    valid = denominator > epsilon
    result[valid] = np.sum(left[valid] * right[valid], axis=-1) / denominator[valid]
    return np.clip(result, -1., 1.)


def _range_stats(values, lower, tolerance):
    x = np.asarray(values, np.float64)
    finite = np.isfinite(x)
    return {
        "all_heads": _stats(x),
        "per_head": [_stats(x[:, i]) for i in range(x.shape[1])],
        "fraction_below_return_lower_bound": float(np.mean(x < lower - tolerance)),
        "fraction_above_return_upper_bound": float(np.mean(x > tolerance)),
        "fraction_outside_return_range": float(np.mean((x < lower - tolerance) | (x > tolerance))),
        "fraction_nonfinite": float(np.mean(~finite)),
    }


def _kernel(policy):
    """Construct a bounded scalar-map kernel, without capturing parameters."""
    jax, jnp, method = policy.jax, policy.jnp, policy.method

    def q_min(agent, state, goal, action):
        return jnp.min(agent.network.select('critic')(state, goal, action))

    action_gradient = jax.grad(q_min, argnums=3)
    clip_derivative = jax.vmap(jax.grad(lambda x: jnp.clip(x, -1., 1.)))

    def one(agent, state, next_state, goal, data_action):
        distribution = agent.network.select('actor')(state, goal, temperature=1.)
        mean = distribution.mode()
        native = jnp.clip(mean, -1., 1.)
        result = {'actor_mean': mean, 'actor_native': native,
                  'actor_std': distribution.scale_diag}
        if method in ('crl', 'gciql'):
            q_data = agent.network.select('critic')(state, goal, data_action)
            q_actor = agent.network.select('critic')(state, goal, native)
            gradient = action_gradient(agent, state, goal, native)
            result.update(critic_data_heads=jnp.atleast_1d(q_data),
                          critic_actor_heads=jnp.atleast_1d(q_actor),
                          q_action_gradient=gradient,
                          clip_derivative=clip_derivative(mean),
                          q_mean_gradient=gradient * clip_derivative(mean))
        if method == 'gciql':
            result.update(
                value_heads=jnp.atleast_1d(agent.network.select('value')(state, goal)),
                next_value_heads=jnp.atleast_1d(agent.network.select('value')(next_state, goal)),
                target_critic_data_heads=jnp.atleast_1d(agent.network.select('target_critic')(state, goal, data_action)),
                target_critic_actor_heads=jnp.atleast_1d(agent.network.select('target_critic')(state, goal, native)),
            )
        if method == 'gcivl':
            for name in ('value', 'target_value'):
                result[name + '_heads'] = jnp.atleast_1d(agent.network.select(name)(state, goal))
                result['next_' + name + '_heads'] = jnp.atleast_1d(agent.network.select(name)(next_state, goal))
        return result

    def mapped(agent, states, next_states, goals, actions):
        return jax.lax.map(lambda row: one(agent, *row), (states, next_states, goals, actions))

    return jax.jit(mapped)


def run(policy, output, config):
    """Audit fixed validation queries and write arrays.npz/summary.json/status.

    Config keys: probe_seed (default 20261115), flat_probe_queries (512),
    flat_probe_batch_size (32), flat_probe_range_tolerance (1e-3),
    flat_probe_awr_near_zero (1e-3). Future strata are fixed at 1/25/100/500.
    End-of-trajectory clipping is explicitly recorded, never silently treated
    as the requested offset. Random-goal signed offsets are recorded only for
    same-episode pairs; -1 in actual_offset otherwise means not applicable.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'arrays.npz').exists() or (output / 'summary.json').exists():
        raise FileExistsError('Refusing to overwrite a completed or partial flat probe.')
    method = policy.method
    if method not in ('crl', 'gciql', 'gcivl'):
        raise ValueError(f'Unsupported flat method: {method}')
    if not policy.config.get('const_std', False):
        raise ValueError('BC derivative formula requires the frozen constant-unit-std actor.')
    if method in ('crl', 'gciql') and policy.config.get('actor_loss') != 'ddpgbc':
        raise ValueError('This gradient probe requires the DDPG+BC actor objective.')

    count = int(config.get('flat_probe_queries', 512))
    chunk = int(config.get('flat_probe_batch_size', 32))
    if count < 1 or chunk < 1:
        raise ValueError('Query count and chunk size must be positive.')
    probe_seed = int(config.get('probe_seed', 20261115))
    tolerance = float(config.get('flat_probe_range_tolerance', 1e-3))
    near_zero = float(config.get('flat_probe_awr_near_zero', 1e-3))
    if tolerance < 0 or not 0 < near_zero < 100:
        raise ValueError('Invalid range tolerance or AWR near-zero threshold.')
    alpha = float(policy.config['alpha'])
    discount = float(policy.config['discount'])
    if not 0 <= discount < 1:
        raise ValueError('Return bounds require discount in [0, 1).')
    lower = -1. / (1. - discount)
    status(output, 'running', stage='flat_probe_validation', job=policy.record['id'])
    data = policy.load_validation()
    obs = data['observations']
    valid = np.flatnonzero(~np.asarray(data['terminals'], dtype=bool))
    if count > len(valid):
        raise ValueError('Not enough distinct nonterminal validation starts.')
    rng = np.random.default_rng(probe_seed)
    starts = rng.choice(valid, count, replace=False)
    random_goals = rng.choice(valid, count, replace=False)
    episode = np.asarray(data['episode'])
    ends = np.asarray(data['ends'])[episode[starts]]
    query_goals = [np.minimum(starts + h, ends) for h in (1, 25, 100, 500)] + [random_goals]
    names = ['future_1', 'future_25', 'future_100', 'future_500', 'random']
    if np.any(starts + 1 > ends):
        raise AssertionError('A sampled state has no within-episode successor.')
    kernel = _kernel(policy)
    records = []
    strata = {}
    actor_scalar_error = []
    native_exact = []
    nonfinite = {}

    for stratum_id, (name, goal_ids) in enumerate(zip(names, query_goals)):
        status(output, 'running', stage='flat_probe_' + name, job=policy.record['id'])
        state = np.asarray(obs[starts], np.float32)
        next_state = np.asarray(obs[starts + 1], np.float32)
        goals = np.asarray(obs[goal_ids], np.float32)
        actions = np.asarray(data['actions'][starts], np.float32)
        pieces = []
        for begin in range(0, count, chunk):
            stop = min(begin + chunk, count)
            result = kernel(policy.agent, state[begin:stop], next_state[begin:stop],
                            goals[begin:stop], actions[begin:stop])
            pieces.append({key: np.asarray(value) for key, value in result.items()})
        arrays = {key: np.concatenate([part[key] for part in pieces], axis=0) for key in pieces[0]}
        for key, value in arrays.items():
            bad = int(np.sum(~np.isfinite(value)))
            nonfinite[name + '/' + key] = bad
            if bad:
                raise FloatingPointError(f'Nonfinite frozen-model output: {name}/{key}: {bad}')
        if not np.allclose(arrays['actor_std'], 1., rtol=0., atol=1e-7):
            raise AssertionError('Observed actor scale differs from fixed unit standard deviation.')
        # Compare the original frozen sample_actions implementation at T=0.
        # These are identity checks, not changes to official CPU evaluation.
        for index in range(min(2, count)):
            key = policy.jax.random.PRNGKey(probe_seed + index)
            reference = np.asarray(policy.agent.sample_actions(
                state[index], goals[index], seed=key, temperature=0.))
            error = float(np.max(np.abs(reference - arrays['actor_native'][index])))
            actor_scalar_error.append(error)
            native_exact.append(bool(np.array_equal(reference, arrays['actor_native'][index])))
            if error > 1e-6:
                raise AssertionError(f'Native actor identity check failed: {error}')

        same_episode = episode[starts] == episode[goal_ids]
        actual_offset = np.where(same_episode, goal_ids - starts, -1)
        arrays.update(
            stratum_id=np.full(count, stratum_id, np.int32),
            start_index=starts.astype(np.int64), goal_index=goal_ids.astype(np.int64),
            requested_offset=np.full(count, (1, 25, 100, 500, -1)[stratum_id], np.int32),
            actual_offset=actual_offset.astype(np.int64),
            same_episode=same_episode,
            data_action=actions,
            future_xy_displacement=goals[:, :2] - state[:, :2],
        )
        native = arrays['actor_native']
        arrays['actor_data_cosine'] = _cosine(native, actions)
        arrays['actor_native_norm'] = np.linalg.norm(native, axis=-1)
        arrays['actor_data_l2'] = np.linalg.norm(native - actions, axis=-1)
        arrays['xy_displacement_norm'] = np.linalg.norm(arrays['future_xy_displacement'], axis=-1)
        summary = {
            'queries': count,
            'same_episode_fraction': float(same_episode.mean()),
            'actual_offset_same_episode': _stats(actual_offset[same_episode]),
            'xy_displacement_norm': _stats(arrays['xy_displacement_norm']),
            'actor_mean_norm': _stats(np.linalg.norm(arrays['actor_mean'], axis=-1)),
            'actor_native_norm': _stats(arrays['actor_native_norm']),
            'actor_data_l2': _stats(arrays['actor_data_l2']),
            'actor_data_cosine': _stats(arrays['actor_data_cosine']),
            'actor_mean_outside_action_bounds_fraction': float(np.mean(np.abs(arrays['actor_mean']) > 1.)),
            'native_action_saturation_fraction': float(np.mean(np.abs(native) >= 1. - 1e-6)),
        }
        if stratum_id < 4:
            summary['requested_offset'] = (1, 25, 100, 500)[stratum_id]
            summary['clipped_future_fraction'] = float(np.mean(actual_offset < summary['requested_offset']))
        if policy.record['env'].startswith('pointmaze') and native.shape[-1] == 2:
            arrays['point_action_goal_xy_cosine'] = _cosine(native, arrays['future_xy_displacement'])
            summary['point_action_goal_xy_cosine'] = _stats(arrays['point_action_goal_xy_cosine'])

        for key, value in arrays.items():
            if key.endswith('_heads'):
                if method in ('gciql', 'gcivl'):
                    summary[key] = _range_stats(value, lower, tolerance)
                else:
                    summary[key] = {'all_heads': _stats(value),
                                    'per_head': [_stats(value[:, i]) for i in range(value.shape[1])]}
        if method in ('crl', 'gciql'):
            actor_q = np.min(arrays['critic_actor_heads'], axis=-1).astype(np.float64)
            data_q = np.min(arrays['critic_data_heads'], axis=-1).astype(np.float64)
            # The actual training denominator is a minibatch mean. This probe
            # uses all queries in the named stratum, not a singleton abs(Q).
            denominator = float(np.mean(np.abs(actor_q)) + 1e-6)
            q_loss_gradient = -arrays['q_mean_gradient'].astype(np.float64) / denominator
            bc_loss_gradient = alpha * (arrays['actor_mean'].astype(np.float64) - actions)
            q_norm = np.linalg.norm(q_loss_gradient, axis=-1)
            bc_norm = np.linalg.norm(bc_loss_gradient, axis=-1)
            ratio = np.full(count, np.nan)
            ratio[bc_norm > 1e-12] = q_norm[bc_norm > 1e-12] / bc_norm[bc_norm > 1e-12]
            arrays.update(
                actor_min_q=actor_q, data_min_q=data_q, actor_minus_data_min_q=actor_q - data_q,
                q_normalization_denominator=np.full(count, denominator),
                q_loss_mean_gradient=q_loss_gradient, bc_loss_mean_gradient=bc_loss_gradient,
                q_to_bc_gradient_norm_ratio=ratio,
                q_bc_loss_gradient_cosine=_cosine(q_loss_gradient, bc_loss_gradient),
            )
            summary['action_space_objective_diagnostics'] = {
                'alpha': alpha, 'absolute_q_normalization_denominator': denominator,
                'raw_q_action_gradient_norm': _stats(np.linalg.norm(arrays['q_action_gradient'], axis=-1)),
                'q_mean_gradient_after_action_clipping_norm': _stats(np.linalg.norm(arrays['q_mean_gradient'], axis=-1)),
                'normalized_q_loss_mean_gradient_norm': _stats(q_norm),
                'bc_loss_mean_gradient_norm': _stats(bc_norm),
                'q_to_bc_gradient_norm_ratio': _stats(ratio),
                'q_bc_loss_gradient_cosine': _stats(arrays['q_bc_loss_gradient_cosine']),
                'fraction_defined_cosines_negative': float(np.mean(arrays['q_bc_loss_gradient_cosine'][
                    np.isfinite(arrays['q_bc_loss_gradient_cosine'])] < 0)) if np.isfinite(arrays['q_bc_loss_gradient_cosine']).any() else None,
                'actor_minus_data_min_q': _stats(actor_q - data_q),
                'fraction_actor_q_exceeds_data_q': float(np.mean(actor_q > data_q)),
                'critic_data_head_disagreement': _stats(np.abs(np.diff(arrays['critic_data_heads'], axis=-1))),
                'critic_actor_head_disagreement': _stats(np.abs(np.diff(arrays['critic_actor_heads'], axis=-1))),
            }
        if method == 'gcivl':
            advantage = arrays['next_value_heads'].astype(np.float64).mean(-1) - arrays['value_heads'].astype(np.float64).mean(-1)
            log_weight = alpha * advantage
            weights = np.exp(np.minimum(log_weight, np.log(100.)))
            weight_sum, squared_sum = float(weights.sum()), float(np.square(weights).sum())
            ess = weight_sum ** 2 / squared_sum if squared_sum > 0 else 0.
            arrays.update(awr_advantage=advantage, awr_log_unclipped_weight=log_weight,
                          awr_clipped_weight=weights)
            summary['awr'] = {
                'alpha': alpha, 'advantage_next_v_minus_v': _stats(advantage),
                'unclipped_log_weight': _stats(log_weight), 'clipped_weight': _stats(weights),
                'near_zero_threshold': near_zero, 'near_zero_fraction': float(np.mean(weights < near_zero)),
                'cap_100_fraction': float(np.mean(log_weight >= np.log(100.))),
                'effective_sample_size': ess, 'effective_sample_fraction': ess / count,
                'zero_underflow_fraction_float64': float(np.mean(weights == 0.)),
                'unclipped_exp_exceeds_float32_max_fraction': float(np.mean(log_weight > np.log(np.finfo(np.float32).max))),
                'unclipped_exp_below_float32_tiny_fraction': float(np.mean(log_weight < np.log(np.finfo(np.float32).tiny))),
                'note': 'Uses online twin-mean V(next,g)-V(s,g), exactly the GCIVL actor advantage form; no reward or discount is inserted. Stable float64 diagnostic exponentiation, not a replay of float32 optimizer arithmetic.',
            }
        records.append(arrays)
        strata[name] = summary

    combined = {key: np.concatenate([record[key] for record in records], axis=0) for key in records[0]}
    # Goal sensitivity uses the same fixed start/action across all strata.
    reference = records[0]['actor_native']
    for name, arrays in zip(names, records):
        strata[name]['native_action_l2_difference_from_future_1'] = _stats(
            np.linalg.norm(arrays['actor_native'] - reference, axis=-1))
    result = {
        'job': policy.record['id'], 'method': method, 'env': policy.record['env'],
        'checkpoint_sha256': policy.record.get('checkpoint_sha256'),
        'validation_sha256': sha256(data['path']),
        'platform': policy.jax.default_backend(), 'probe_seed': probe_seed,
        'queries_per_stratum': count, 'total_queries': count * len(names),
        'stratum_order': names, 'batch_size': chunk,
        'config': {'discount': discount, 'alpha': alpha, 'const_std': True,
                   'actor_loss': policy.config.get('actor_loss', 'awr'),
                   'range_tolerance': tolerance},
        'return_range_reference': {'lower': lower, 'upper': 0.,
            'applies_to': ['gciql', 'gcivl'],
            'interpretation': 'Range of discounted returns for rewards in {-1,0}. Learned networks are not architecturally constrained to this interval. Exceedance is an estimation diagnostic, not proof of a coding defect; CRL contrastive logits have no such bound.'},
        'gradient_interpretation': 'CRL/GCIQL report gradients with respect to actions and raw actor mean outputs. Q-loss includes the clip derivative and a stop-gradient absolute-Q mean over this diagnostic stratum. BC gradient is alpha*(mean-data_action), valid for fixed unit std. Common 1/N factors are omitted from both. Neither the norms nor their cosine equal parameter-space gradients after the actor Jacobian and batch aggregation.',
        'scope': [
            'No parameters, optimizer states, environment states, or checkpoint files are updated.',
            'Future offsets follow the recorded validation trajectory and are clipped to its endpoint; they are not shortest-path distances or witnesses of current-policy reachability.',
            'Random goals use the same validation set and may belong to the same trajectory.',
            'Point action/goal XY cosine is descriptive acceleration alignment, not a correctness label; locomotion joint actions are never compared to XY direction.',
            'Negative cosine between Q-loss and BC-loss gradients means local output-space conflict, not necessarily harmful learning.',
            'GPU diagnostic identity checks do not establish reproduction of CPU benchmark trajectories.',
        ],
        'self_checks': {'fixed_start_indices_across_strata': True,
                        'all_starts_have_successor_in_same_episode': True,
                        'network_outputs_and_gradients_finite': not any(nonfinite.values()),
                        'actor_scale_is_unit': True,
                        'native_scalar_identity_checks': len(native_exact),
                        'native_scalar_all_exact': all(native_exact),
                        'native_scalar_max_absolute_error': max(actor_scalar_error),
                        'parameters_are_dynamic_kernel_arguments': True},
        'strata': strata,
    }
    np.savez_compressed(output / 'arrays.npz', **combined)
    write(output / 'summary.json', result)
    status(output, 'completed', stage='flat_probe', job=policy.record['id'])
    return result
