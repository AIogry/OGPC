"""Action-conditioned residual dynamics helpers for recorded locomotion transitions.

The Point supervision study keeps its original implementation and checkpoints.
This module provides the same residual-MLP numerical role for arbitrary state and
action widths, including Ant's quaternion-valued observation.
"""
import numpy as np


def episode_layout(terminals):
    from impls.utils.supervision_decomposition import episode_layout as layout
    return layout(terminals)


def align_next_quaternion(current, target):
    """Represent target quaternion on the same hemisphere as current."""
    target = np.array(target, copy=True)
    sign = np.where(np.sum(current[..., 3:7] * target[..., 3:7], axis=-1) < 0, -1., 1.)
    target[..., 3:7] *= sign[..., None]
    return target


def fixed_windows(starts, ends, episodes, per_episode, seed, horizon=10):
    """Uniform distinct starts per episode, with a previous and H future rows."""
    rng = np.random.default_rng(seed)
    result = []
    for ep in episodes:
        eligible = np.arange(starts[ep] + 1, ends[ep] - horizon + 1)
        if len(eligible) < per_episode:
            raise ValueError(f'Episode {ep} has only {len(eligible)} eligible windows')
        result.extend(rng.choice(eligible, per_episode, replace=False))
    return np.asarray(result, dtype=np.int64)


def fit_normalization(observations, actions, indices):
    """Fit population statistics on training transitions only."""
    states = observations[indices]
    target = align_next_quaternion(states, observations[indices + 1])
    x = np.concatenate([states, actions[indices]], axis=1)
    delta = target - states
    return dict(input_mean=x.mean(0, dtype=np.float64).astype(np.float32),
                input_scale=np.maximum(x.std(0, dtype=np.float64), 1e-6).astype(np.float32),
                delta_mean=delta.mean(0, dtype=np.float64).astype(np.float32),
                delta_scale=np.maximum(delta.std(0, dtype=np.float64), 1e-6).astype(np.float32))


def early_stop_step(history, min_steps=20000, patience=4, relative=0.01):
    """Four consecutive validation checks without 1% gain over meaningful best."""
    meaningful = float('inf')
    stale = 0
    for row in history:
        metric = float(row['validation']['1']['normalized_mse'])
        if not np.isfinite(metric):
            raise FloatingPointError('Nonfinite validation metric')
        if metric <= meaningful * (1 - relative):
            meaningful, stale = metric, 0
        else:
            stale += 1
        if row['step'] >= min_steps and stale >= patience:
            return int(row['step'])
    return None


def model_functions(normalization, seed, hidden=(256, 256, 256), learning_rate=3e-4):
    import jax
    import jax.numpy as jnp
    import optax
    from flax.training.train_state import TrainState
    from impls.networks.baseline_planner import model_class

    model = model_class()(tuple(hidden), 29)
    initial = model.init(jax.random.PRNGKey(seed), jnp.zeros((1, 37)))['params']
    state = TrainState.create(apply_fn=model.apply, params=initial, tx=optax.adam(learning_rate))
    xm, xs = jnp.asarray(normalization['input_mean']), jnp.asarray(normalization['input_scale'])
    dm, ds = jnp.asarray(normalization['delta_mean']), jnp.asarray(normalization['delta_scale'])

    @jax.jit
    def update(train_state, x, y):
        def loss(p):
            result = model.apply({'params': p}, x)
            return jnp.mean((result - y) ** 2)
        value, grad = jax.value_and_grad(loss)(train_state.params)
        return train_state.apply_gradients(grads=grad), value

    @jax.jit
    def predict(params, s, a):
        x = (jnp.concatenate([s, a], axis=-1) - xm) / xs
        out = s + model.apply({'params': params}, x) * ds + dm
        q = out[..., 3:7]
        norm = jnp.linalg.norm(q, axis=-1, keepdims=True)
        normalized = q / jnp.maximum(norm, 1e-6)
        sign = jnp.where(jnp.sum(normalized * s[..., 3:7], axis=-1, keepdims=True) < 0, -1., 1.)
        normalized = jnp.where(norm < 1e-6, jnp.nan, sign * normalized)
        return out.at[..., 3:7].set(normalized)

    @jax.jit
    def rollout(params, states, actions):
        def body(s, a):
            nxt = predict(params, s, a)
            return nxt, nxt
        _, seq = jax.lax.scan(body, states, jnp.swapaxes(actions, 0, 1))
        return jnp.swapaxes(seq, 0, 1)
    return state, update, predict, rollout
