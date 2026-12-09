"""Train and restore an IQE state metric using the AQM distance objective."""
import math

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax

from impls.networks.iqe import SimpleIQE, directed
from impls.runtime.artifacts import read, sha, status, write


def train(observations, ends, heldout, heldout_ends, config, identity, output):
    """Keep the optimizer, sampler and architecture together at each checkpoint."""
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / 'identity.json'
    if manifest.exists() and read(manifest) != identity:
        raise ValueError('Existing IQE run has a different configuration, input or source identity')
    write(manifest, identity)
    model = SimpleIQE(config['width'])
    seed = config['seed']
    updates = config['updates']
    sample = jnp.zeros((1, observations.shape[1]), dtype=jnp.float32)
    params = model.init(jax.random.PRNGKey(seed), sample)['params']
    primal = optax.adam(optax.cosine_decay_schedule(1.e-4, updates))
    dual = optax.adam(1.e-2)
    multiplier = jnp.asarray(math.log(math.expm1(1.0)), dtype=jnp.float32)
    state = (params, multiplier, primal.init(params), dual.init(multiplier))

    def objective(parameters, log_multiplier, batch):
        features, alpha = model.apply({'params': parameters}, batch)
        close = directed(features[0], features[1], alpha)
        far = directed(features[0], features[2], alpha)
        squared = jax.nn.relu(close - 1) ** 2
        push = 100 * jax.nn.softplus((config['far_push'] - far) / 100)
        residual = squared.max(axis=-1).mean() - .01
        loss = (push + jax.nn.softplus(log_multiplier) * (squared - .01)).mean(axis=0).sum()
        return loss, residual

    def step(carry, batch):
        params, log_multiplier, primal_state, dual_state = carry
        (loss, residual), gradient = jax.value_and_grad(objective, has_aux=True)(params, log_multiplier, batch)
        delta, primal_state = primal.update(gradient, primal_state, params)
        dual_gradient = -residual * jax.nn.sigmoid(log_multiplier)
        dual_delta, dual_state = dual.update(dual_gradient, dual_state, log_multiplier)
        return (optax.apply_updates(params, delta), log_multiplier + dual_delta,
                primal_state, dual_state), jnp.stack((loss, residual + .01))

    scan = jax.jit(lambda carry, batches: jax.lax.scan(step, carry, batches))
    encode = jax.jit(lambda p, x: model.apply({'params': p}, x))
    rng = np.random.default_rng(seed)
    sources = transition_rows(len(observations), ends)
    val_sources = transition_rows(len(heldout), heldout_ends)
    val_rng = np.random.default_rng(seed)
    val_start = val_rng.choice(val_sources, size=1024)
    val_goal = val_rng.integers(len(heldout), size=len(val_start))
    val_end = heldout_ends[np.searchsorted(heldout_ends, val_start)]
    val_steps = np.minimum(val_end - val_start, 8)
    checkpoints = config['checkpoints']
    start = 0
    for point in reversed(checkpoints):
        checkpoint = output / f'iqe-{point}.msgpack'
        if checkpoint.with_suffix('.json').exists():
            receipt = read(checkpoint.with_suffix('.json'))
            if sha(checkpoint) != receipt['sha256']:
                raise ValueError(f'Damaged checkpoint: {checkpoint}')
            state = serialization.from_bytes(state, checkpoint.read_bytes())
            rng.bit_generator.state = receipt['sampler']
            start = point
            break
    for point in (value for value in checkpoints if value > start):
        while start < point:
            count = min(10, point - start)
            src = rng.choice(sources, size=(count, config['batch_size']))
            goal = rng.integers(len(observations), size=src.shape)
            batch = np.stack((observations[src], observations[src + 1], observations[goal]), axis=1)
            state, stats = scan(state, batch)
            start += count
            if start % 1000 == 0 or start == point:
                stats = np.asarray(stats)
                if not np.isfinite(stats).all():
                    raise ValueError(f'Nonfinite IQE loss at update {start}')
                status(output, 'training', step=start, total=updates,
                       loss=stats[:, 0].mean(), one_step_violation_squared=stats[:, 1].mean())
        features, alpha = encode(state[0], heldout[np.stack((val_start, val_start + 1, val_goal,
                                                            val_start + val_steps))])
        forward = np.asarray(directed(features[0], features[1], alpha))
        backward = np.asarray(directed(features[1], features[0], alpha))
        random = np.asarray(directed(features[0], features[2], alpha)).mean(axis=-1)
        short = np.asarray(directed(features[0], features[3], alpha)).mean(axis=-1)
        if not all(np.isfinite(x).all() for x in (forward, backward, random, short)) or random.std() <= 1.e-7:
            raise ValueError('Held-out IQE is nonfinite or collapsed')
        checkpoint = output / f'iqe-{point}.msgpack'
        temporary = checkpoint.with_suffix('.tmp')
        temporary.write_bytes(serialization.to_bytes(state))
        temporary.replace(checkpoint)
        write(checkpoint.with_suffix('.json'), dict(step=point, sha256=sha(checkpoint),
            sampler=rng.bit_generator.state, heldout_pairs=len(val_start),
            one_step_violation_squared=np.mean(np.maximum(forward.max(axis=-1) - 1, 0) ** 2),
            forward_one_step_mean=forward.mean(), reverse_one_step_mean=backward.mean(),
            random_goal_quantiles=np.quantile(random, [.1, .5, .9]),
            short_span_quantiles={int(gap):np.quantile(short[val_steps == gap], [.1, .5, .9])
                                  for gap in np.unique(val_steps)}))
    return output / f'iqe-{updates}.msgpack'


def transition_rows(rows, ends):
    mask = np.ones(rows, dtype=bool)
    mask[ends] = False
    sources = np.flatnonzero(mask)
    if not len(sources):
        raise ValueError('IQE requires at least one observed within-episode transition')
    return sources


def encoder(checkpoint, width):
    receipt = read(checkpoint.with_suffix('.json'))
    payload = checkpoint.read_bytes()
    if sha(checkpoint) != receipt['sha256']:
        raise ValueError(f'Damaged checkpoint: {checkpoint}')
    params = serialization.msgpack_restore(payload)['0']
    model = SimpleIQE(width)
    return jax.jit(lambda rows: model.apply({'params': params}, rows))
