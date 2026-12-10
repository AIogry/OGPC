"""Run the pinned AQM sampler and IQE updates on a locally supplied archive."""
import functools
import subprocess
import sys
import warnings
from unittest.mock import patch

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from impls.runtime.artifacts import read, sha, status, write


def upstream(root, commit):
    revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    changes = subprocess.check_output(
        ['git', '-C', str(root), 'status', '--porcelain', '--untracked-files=no'], text=True)
    if revision != commit or changes:
        raise ValueError('Use a clean checkout of the registered AQM commit')
    sys.path.insert(0, str(root / 'python'))
    original_warn = warnings.warn
    try:
        from aqm.algos import aqm
        from aqm.data import datasets
    finally:
        warnings.warn = original_warn
    return aqm, datasets


def setup(root, commit, env, seed, archive):
    aqm, datasets = upstream(root, commit)
    recipe = OmegaConf.load(root / 'experiments/1_run/linux/aqm/antmaze.yaml')
    recipe.algo_cfg.update(dict(env_name=env, eval_tasks=[env], algo_name='aqm',
                                seed=seed, iqe_far_push_coef=250.))
    gc = datasets.GC_Config(**OmegaConf.to_container(recipe.data_cfg, resolve=True))
    config = aqm.AQM_Config(**OmegaConf.to_container(recipe.algo_cfg, resolve=True), gc_config=gc)
    from aqm.data.datasets.utils import format_ogbench

    if archive.name != f'{env}-v0.npz':
        raise ValueError(f'Unexpected archive for {env}: {archive}')
    with patch.object(format_ogbench, 'OGBENCH_DATA_DIR', str(archive.parent)):
        dataset = datasets.GC_Dataset.create(env, gc)
    rng, initial = jax.random.split(jax.random.PRNGKey(seed))
    example = dataset.sample(1, initial)
    state = aqm.create_aqm_train_state(initial, example.observations, example.actions, config)
    return aqm.AQM, config, dataset, rng, state


def update_batch(aqm, config, dataset, state, batch_key):
    def step(carry, key):
        sample_key, _, _, iqe_key = jax.random.split(key, 4)
        batch = dataset.sample(config.train_batch_size, sample_key)
        carry, metrics = aqm.update_iqe(iqe_key, carry, batch, config)
        carry, _ = aqm.update_iqe_lambda(metrics['IQE_close_0_loss'], carry)
        return carry, metrics['IQE_close_0_loss']

    keys = jax.random.split(batch_key, config.train_n_jitted_steps)
    return jax.lax.scan(step, state, keys)


def verify_update(aqm, config, dataset, rng, train_state):
    _, key = jax.random.split(rng)
    # The official scan additionally updates its two actors. Compare the resulting metric states.
    full_step = jax.jit(lambda state, data, key: aqm.update_n_times(state, data, key, config))
    metric_step = jax.jit(functools.partial(update_batch, aqm, config))
    expected, metrics = full_step(train_state, dataset, key)
    actual, loss = metric_step(dataset, train_state, key)
    for left, right in ((expected.iqe, actual.iqe), (expected.iqe_lbd, actual.iqe_lbd)):
        for a, b in zip(jax.tree_util.tree_leaves(left), jax.tree_util.tree_leaves(right), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(metrics['IQE_close_0_loss'], loss.mean(), atol=1e-6, rtol=1e-5)


def train(root, commit, env, seed, archive, output, smoke=False):
    aqm, config, data, rng, state = setup(root, commit, env, seed, archive)
    if smoke:
        verify_update(aqm, config, data, rng, state)
    state = state._replace(high_actor=None, low_actor=None, keypoints=None)
    iterate = jax.jit(functools.partial(update_batch, aqm, config))
    checkpoints = [config.train_n_jitted_steps] if smoke else list(config.train_save_epochs)
    start = 0
    output.mkdir(parents=True, exist_ok=True)
    for step in reversed(checkpoints):
        receipt = output / f'iqe-{step}.json'
        if receipt.exists():
            path = receipt.with_suffix('.msgpack')
            if sha(path) != read(receipt)['sha256']:
                raise ValueError(f'Checkpoint digest differs at {path}')
            state, rng = serialization.from_bytes((state, rng), path.read_bytes())
            start = step
            break
    for step in (step for step in checkpoints if step > start):
        for update in range(start + config.train_n_jitted_steps, step + 1, config.train_n_jitted_steps):
            rng, key = jax.random.split(rng)
            state, loss = iterate(data, state, key)
            if update % config.train_logs_frequency == 0 or update == step:
                value = float(jnp.mean(loss))
                if not np.isfinite(value):
                    raise ValueError(f'Nonfinite IQE constraint loss at update {update}')
                status(output, 'training', step=update, total=checkpoints[-1], constraint_loss=value)
                print(f'{env}: IQE {update}/{checkpoints[-1]}, constraint loss {value:.5g}', flush=True)
        path = output / f'iqe-{step}.msgpack'
        temporary = path.with_suffix('.tmp')
        temporary.write_bytes(serialization.to_bytes((state, rng)))
        temporary.replace(path)
        write(path.with_suffix('.json'), dict(step=step, sha256=sha(path), aqm_commit=commit))
        start = step
    return state.iqe, config.model_dump() if hasattr(config, 'model_dump') else config.dict()


def distances(iqe, starts, goals):
    @jax.jit
    def evaluate(left, right):
        scores, _, _ = iqe.apply_fn(iqe.params, left, right, True, True, True)
        return scores.mean(axis=0)

    result = np.concatenate([np.asarray(evaluate(starts[i:i + 1024], goals[i:i + 1024]))
                             for i in range(0, len(starts), 1024)])
    if not np.isfinite(result).all() or (result < 0).any():
        raise ValueError('Invalid IQE scores')
    return result
