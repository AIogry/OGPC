"""Fit offline DDL and IQE using equally budgeted, actor-independent updates."""
import time

from flax import linen as nn, serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax

from impls.data.episodes import episode_layout
from impls.metrics import xy
from impls.networks.baseline import GCIQEValue
from impls.runtime.artifacts import read, sha, status, write


class DDL(nn.Module):
    hidden: tuple

    @nn.compact
    def __call__(self, state, goal):
        x = jnp.concatenate((state, goal), axis=-1)
        for width in self.hidden:
            x = nn.gelu(nn.Dense(width)(x))
        return jax.nn.softplus(nn.Dense(1)(x)[..., 0])


def models(cfg):
    hidden = tuple(cfg['metric_hidden'])
    iqe = GCIQEValue(hidden_dims=hidden, latent_dim=cfg['metric_latent'],
                     dim_per_component=cfg['iqe_group'])
    return {'ddl': DDL(hidden), 'qrl_iqe': iqe}


def read_data(path):
    with np.load(path, allow_pickle=False) as archive:
        x = archive['observations']
        _, ends, episode = episode_layout(archive['terminals'])
    return x, ends[episode] - np.arange(len(x))


def draw(rng, remaining, count, max_gap, qrl):
    source = rng.integers(len(remaining), size=count)
    if qrl:
        terminal = remaining[source] == 0
        while terminal.any():
            source[terminal] = rng.integers(len(remaining), size=terminal.sum())
            terminal = remaining[source] == 0
    upper = np.minimum(remaining[source], max_gap)
    gap = rng.integers(0, upper + 1)
    target = source + gap
    if qrl:
        # Mix short observed futures with dataset-wide goals for the push term.
        target[::2] = rng.integers(len(remaining), size=len(target[::2]))
    return source, target, gap


def make_update(model, optimizer, name, epsilon):
    if name == 'ddl':
        def objective(parameters, state, goal, successor, gap):
            d = model.apply({'params': parameters['network']}, state, goal)
            return jnp.mean((d - gap) ** 2), (d.mean(), jnp.std(d))
    else:
        def objective(parameters, state, goal, successor, gap):
            variables = {'params': parameters['network']}
            negative = model.apply(variables, state, goal)
            one = model.apply(variables, state, successor)
            dual = jax.nn.softplus(parameters['dual'])
            violation = jnp.mean(jax.nn.relu(one - 1) ** 2)
            push = jnp.mean(100 * jax.nn.softplus(5 - negative / 100))
            primal = push + jax.lax.stop_gradient(dual) * violation
            dual_loss = dual * (epsilon - jax.lax.stop_gradient(violation))
            return primal + dual_loss, (negative.mean(), violation)

    @jax.jit
    def step(parameters, opt_state, state, goal, successor, gap):
        (loss, auxiliary), grad = jax.value_and_grad(objective, has_aux=True)(
            parameters, state, goal, successor, gap)
        delta, opt_state = optimizer.update(grad, opt_state, parameters)
        return optax.apply_updates(parameters, delta), opt_state, (loss, *auxiliary)

    return step


def fit(cfg, train, validation, output, identity):
    output.mkdir(parents=True, exist_ok=True)
    final_step = cfg['metric_updates']
    if (output / 'completion.json').exists():
        previous = read(output / 'completion.json')
        if previous['data'] != identity or previous['configuration'] != cfg:
            raise ValueError('Existing metric training does not match this registered run')
        for name, digest in previous['models'].items():
            if sha(output / f'{name}-{final_step}.msgpack') != digest:
                raise ValueError('Finished metric checkpoint failed integrity verification')
        return
    observations, remaining = read_data(train)
    val, val_remaining = read_data(validation)
    subset = observations[::max(1, len(observations) // 50000)]
    mean = subset.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(subset.std(axis=0, dtype=np.float64), .01).astype(np.float32)
    if not np.isfinite(scale).all() or not np.isfinite(mean).all():
        raise ValueError('Invalid observation normalization')
    write(output / 'normalization.json', dict(mean=mean, scale=scale))
    eval_rng = np.random.default_rng(cfg['sampling_seed'])
    left, right, gap = draw(eval_rng, val_remaining, 4096, cfg['ddl_max_gap'], False)
    heldout_state = (val[left] - mean) / scale
    heldout_goal = (val[right] - mean) / scale
    optimizer = optax.adam(cfg['metric_learning_rate'])
    completed = {}
    for name, model in models(cfg).items():
        started = time.monotonic()
        random = np.random.default_rng(cfg['metric_seed'])
        sample = jnp.zeros((1, observations.shape[1]), dtype=jnp.float32)
        network = model.init(jax.random.PRNGKey(cfg['metric_seed']), sample, sample)['params']
        parameters = {'network': network, 'dual': jnp.array(0., dtype=jnp.float32)}
        opt_state = optimizer.init(parameters)
        update = make_update(model, optimizer, name, cfg['qrl_epsilon'])
        checkpoints = sorted(set(cfg['metric_checkpoints'] + [final_step]))
        audit_path = output / f'{name}-training.json'
        logs = read(audit_path) if audit_path.is_file() else []
        initial = 0
        for step in checkpoints:
            path = output / f'{name}-{step}.msgpack'
            side = path.with_suffix('.json')
            if not side.is_file():
                continue
            recorded = read(side)
            if recorded['data'] != identity or recorded['config'] != cfg or sha(path) != recorded['sha256']:
                raise ValueError(f'Metric resume identity changed: {path}')
            parameters, opt_state = serialization.from_bytes((parameters, opt_state), path.read_bytes())
            random.bit_generator.state = recorded['sampler']
            initial = step
        for step in range(initial + 1, final_step + 1):
            src, dst, delta = draw(random, remaining, cfg['metric_batch'], cfg['ddl_max_gap'], name == 'qrl_iqe')
            successor = src + (remaining[src] > 0)
            parameters, opt_state, auxiliary = update(
                parameters, opt_state, (observations[src] - mean) / scale,
                (observations[dst] - mean) / scale, (observations[successor] - mean) / scale,
                delta.astype(np.float32))
            if step == 1 or step % 1000 == 0:
                stats = np.asarray(auxiliary)
                if not np.isfinite(stats).all():
                    raise ValueError(f'{name} training became nonfinite at step {step}')
                status(output, 'training', metric=name, step=step, total=final_step,
                       values=stats, seconds=time.monotonic() - started)
            if step in checkpoints:
                predict = jax.jit(lambda p, x, y: model.apply({'params': p}, x, y))
                pred = np.asarray(predict(parameters['network'], heldout_state, heldout_goal))
                val_log = []
                for bottom, top in ((0, 0), (1, 8), (9, 16), (17, 32), (33, cfg['ddl_max_gap'])):
                    selected = (gap >= bottom) & (gap <= top)
                    if selected.any():
                        val_log.append(dict(min_gap=bottom, max_gap=top, n=int(selected.sum()),
                                            mae=float(np.abs(pred[selected] - gap[selected]).mean())))
                record = dict(step=step, heldout_mae=float(np.abs(pred - gap).mean()), by_gap=val_log,
                              pred_std=float(np.std(pred)), loss=np.asarray(auxiliary),
                              seconds=time.monotonic() - started)
                if not np.isfinite(pred).all() or record['pred_std'] <= 1.e-7:
                    raise ValueError(f'{name} is nonfinite or collapsed')
                logs = [v for v in logs if v['step'] < step] + [record]
                write(audit_path, logs)
                path = output / f'{name}-{step}.msgpack'
                temporary = path.with_suffix('.tmp')
                temporary.write_bytes(serialization.to_bytes((parameters, opt_state)))
                temporary.replace(path)
                write(path.with_suffix('.json'), dict(step=step, data=identity, config=cfg,
                                                      sampler=random.bit_generator.state, sha256=sha(path)))
        completed[name] = sha(output / f'{name}-{final_step}.msgpack')
    write(output / 'completion.json', dict(data=identity, models=completed, configuration=cfg))


def scores(cfg, output, state, goal):
    completed = read(output / 'completion.json')
    if completed['configuration'] != cfg:
        raise ValueError('The fitted metric configuration differs from evaluation')
    stats = read(output / 'normalization.json')
    mean = np.array(stats['mean'], dtype=np.float32)
    scale = np.array(stats['scale'], dtype=np.float32)
    x, y = (state - mean) / scale, (goal - mean) / scale
    result = {'xy': xy.distance(state, goal)}
    for name, model in models(cfg).items():
        path = output / f"{name}-{cfg['metric_updates']}.msgpack"
        if sha(path) != completed['models'][name]:
            raise ValueError('Invalid metric checkpoint')
        parameters = serialization.msgpack_restore(path.read_bytes())['0']
        compute = jax.jit(lambda a, b: model.apply({'params': parameters['network']}, a, b))
        result[name] = np.concatenate([np.asarray(compute(x[i:i + 256], y[i:i + 256]))
                                       for i in range(0, len(x), 256)])
    return result
