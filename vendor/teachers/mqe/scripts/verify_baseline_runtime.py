#!/usr/bin/env python3
"""CPU agent integration checks; synthetic settings are never study recipes.

Examples:
  python scripts/verify_baseline_runtime.py --families pointmaze,antmaze,humanoidmaze
  python scripts/verify_baseline_runtime.py --skip-agents --check-environments \
    --dataset-dir /path/to/raw_ogbench --output /tmp/baseline-audit.json

Data inspection reads only NPY headers and the small terminal mask from each
compressed NPZ. It neither downloads data nor hashes/full-loads observations.
"""

import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import zipfile

# JAX uses CPU. Optional environment construction uses EGL because MazeEnv
# initializes a renderer even for state observations; pin that renderer to GPU 0.
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
os.environ.setdefault('MUJOCO_EGL_DEVICE_ID', '0')

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'impls'))

import jax
import numpy as np

METHODS = ('gcbc', 'gcivl', 'gciql', 'qrl', 'crl', 'hiql', 'ota', 'coghp', 'mqe')
FAMILIES = {'pointmaze': (2, 2), 'antmaze': (29, 8), 'humanoidmaze': (69, 21)}
DIFFICULTIES = ('medium', 'large', 'giant')


def synthetic_data(observation_dim=2, action_dim=2, indexed=False):
    """Four compact trajectories, including their invalid terminal observations."""
    rng = np.random.default_rng(91)
    size, trajectory_length = 164, 41
    observations = rng.uniform(-0.5, 0.5, (size, observation_dim)).astype(np.float32)
    if indexed:
        observations[:, 0] = np.arange(size)
    terminals = np.zeros(size, dtype=np.float32)
    terminals[trajectory_length - 1::trajectory_length] = 1
    return dict(
        observations=observations,
        actions=rng.uniform(-0.5, 0.5, (size, action_dim)).astype(np.float32),
        valids=1 - terminals,
        terminals=np.minimum(terminals + np.r_[terminals[1:], 1], 1).astype(np.float32),
    )


def small_config(method):
    """Reduce computation, retaining each algorithm's objective and data path."""
    config = importlib.import_module(f'agents.{method}').get_config()
    for field in ('actor_hidden_dims', 'value_hidden_dims', 'enc_hidden_dims'):
        if field in config:
            config[field] = (16, 16)
    for field, value in dict(batch_size=8, latent_dim=16, rep_dim=8,
                             feature_dim=8, mixer_hidden=8, num_mixer_blocks=1,
                             subgoal_steps=4, num_subgoals=3).items():
        if field in config:
            config[field] = value
    config['encoder'] = None
    config['frame_stack'] = None
    return config


def make_sampler(config, seed, observation_dim=2, action_dim=2, indexed=False):
    from utils import datasets
    from utils.ota_datasets import OTAHGCDataset
    from utils.coghp_datasets import MultiHGCDataset
    from utils.mqe_datasets import MQEGCDataset
    registry = dict(GCDataset=datasets.GCDataset, HGCDataset=datasets.HGCDataset,
                    OTAHGCDataset=OTAHGCDataset, MultiHGCDataset=MultiHGCDataset,
                    MQEGCDataset=MQEGCDataset)
    data = datasets.Dataset.create(seed=seed, **synthetic_data(observation_dim, action_dim, indexed))
    return registry[config['dataset_class']](data, config, rng=seed)


def assert_same_tree(left, right):
    left_leaves, left_structure = jax.tree_util.tree_flatten(left)
    right_leaves, right_structure = jax.tree_util.tree_flatten(right)
    assert left_structure == right_structure, 'Tree structures differ'
    for lhs, rhs in zip(left_leaves, right_leaves):
        np.testing.assert_array_equal(np.asarray(lhs), np.asarray(rhs))


def assert_finite_tree(tree):
    for value in jax.tree_util.tree_leaves(tree):
        assert np.isfinite(np.asarray(value)).all(), 'Nonfinite loss, gradient, parameter, or optimizer state'


def verify_agent(method, family, config=None):
    from agents import agents
    from utils.flax_utils import restore_agent, save_agent
    from utils.experiment_utils import build_metadata, restore_checkpoint, save_checkpoint

    started = time.monotonic()
    config = small_config(method) if config is None else config
    observation_dim, action_dim = FAMILIES[family]
    sampler = make_sampler(config, 17, observation_dim, action_dim)
    batch = sampler.sample(config['batch_size'])
    agent = agents[method].create(7, batch['observations'][:1], batch['actions'][:1], config)
    original_rng = np.asarray(agent.rng).copy()
    validation_key = jax.random.PRNGKey(78)
    loss, loss_info = agent.total_loss(batch, grad_params=None, rng=validation_key)
    repeated_loss = agent.total_loss(batch, grad_params=None, rng=validation_key)
    assert_same_tree((loss, loss_info), repeated_loss)
    np.testing.assert_array_equal(original_rng, np.asarray(agent.rng))

    updated, info = agent.update(batch)
    repeated_update = agent.update(batch)
    assert_same_tree((updated, info), repeated_update)
    assert_finite_tree((loss, loss_info, updated, info))
    assert int(updated.network.step) == int(agent.network.step) + 1
    assert any(not np.array_equal(np.asarray(a), np.asarray(b))
               for a, b in zip(jax.tree_util.tree_leaves(agent.network.params),
                               jax.tree_util.tree_leaves(updated.network.params))), 'No parameter updated'

    action_args = dict(observations=batch['observations'][0], goals=batch['value_goals'][0],
                       seed=jax.random.PRNGKey(88), temperature=0)
    actions = updated.sample_actions(**action_args)
    assert np.asarray(actions).shape == (action_dim,), f'Unexpected action shape {actions.shape}'
    assert_finite_tree(actions)
    assert np.max(np.abs(np.asarray(actions))) <= 1
    assert_same_tree(actions, updated.sample_actions(**action_args))

    with tempfile.TemporaryDirectory(prefix=f'verify-{method}-') as folder:
        save_agent(updated, folder, 1)
        restored = restore_agent(agent, folder, 1)
        assert_same_tree(updated, restored)
        assert_same_tree(actions, restored.sample_actions(**action_args))
        assert_same_tree(updated.update(batch), restored.update(batch))

    with tempfile.TemporaryDirectory(prefix=f'verify-full-state-{method}-') as folder:
        validation = make_sampler(config, 19, observation_dim, action_dim)
        metadata = build_metadata(updated.config, f'{family}-medium-navigate-v0', 7,
                                  'integration-test-commit', 'integration-test-source')
        save_checkpoint(updated, folder, 1, metadata, sampler, validation)
        next_batch = sampler.sample(config['batch_size'])
        next_validation = validation.sample(config['batch_size'], evaluation=True)
        restored_sampler = make_sampler(config, 999, observation_dim, action_dim)
        restored_validation = make_sampler(config, 998, observation_dim, action_dim)
        restored = restore_checkpoint(agent, folder, 1, metadata, restored_sampler,
                                      restored_validation, required=True)
        assert_same_tree(updated, restored)
        next_restored_batch = restored_sampler.sample(config['batch_size'])
        assert_same_tree(next_batch, next_restored_batch)
        assert_same_tree(next_validation, restored_validation.sample(config['batch_size'], evaluation=True))
        assert_same_tree(updated.update(next_batch), restored.update(next_restored_batch))

    result = dict(method=method, family=family, passed=True, loss=float(loss),
                  batch_size=config['batch_size'],
                  batch_keys=sorted(batch), elapsed_seconds=round(time.monotonic() - started, 3))
    jax.clear_caches()
    return result


def inspect_datasets(directory):
    reports = []
    for family, expected_dimensions in FAMILIES.items():
        for difficulty in DIFFICULTIES:
            for validation in (False, True):
                suffix = '-val' if validation else ''
                path = directory / f'{family}-{difficulty}-navigate-v0{suffix}.npz'
                arrays = {}
                with zipfile.ZipFile(path) as archive:
                    for name in ('observations', 'actions', 'terminals'):
                        with archive.open(f'{name}.npy') as stream:
                            version = np.lib.format.read_magic(stream)
                            reader = {(1, 0): np.lib.format.read_array_header_1_0,
                                      (2, 0): np.lib.format.read_array_header_2_0}[version]
                            shape, fortran_order, dtype = reader(stream)
                        arrays[name] = dict(shape=list(shape), dtype=str(dtype), fortran_order=fortran_order)
                    with archive.open('terminals.npy') as stream:
                        terminals = np.lib.format.read_array(stream, allow_pickle=False)
                    compressions = sorted({item.compress_type for item in archive.infolist()})
                row_count = arrays['observations']['shape'][0]
                assert row_count == arrays['actions']['shape'][0] == len(terminals)
                assert tuple(arrays[key]['shape'][1] for key in ('observations', 'actions')) == expected_dimensions
                assert terminals[-1] == 1 and np.all((terminals == 0) | (terminals == 1))
                terminal_count = int(np.count_nonzero(terminals))
                expected_transitions = (4_000_000 if difficulty == 'giant' else 2_000_000) if family == 'humanoidmaze' else 1_000_000
                if validation:
                    expected_transitions //= 10
                assert row_count - terminal_count == expected_transitions
                reports.append(dict(path=str(path), arrays=arrays, terminal_observations=terminal_count,
                                    valid_transitions=row_count - terminal_count,
                                    file_bytes=path.stat().st_size, zip_compressions=compressions))
    return reports


def verify_environments():
    import ogbench

    assert Path(ogbench.__file__).resolve().parent == ROOT / 'ogbench', 'Wrong OGBench import path'
    reports = []
    for family, (observation_dim, action_dim) in FAMILIES.items():
        for difficulty in DIFFICULTIES:
            name = f'{family}-{difficulty}-navigate-v0'
            env = ogbench.make_env_and_datasets(name, env_only=True)
            try:
                obs, info = env.reset(seed=999, options=dict(task_id=1, render_goal=False))
                replay_obs, replay_info = env.reset(seed=999, options=dict(task_id=1, render_goal=False))
                np.testing.assert_array_equal(obs, replay_obs)
                np.testing.assert_array_equal(info['goal'], replay_info['goal'])
                assert obs.shape == (observation_dim,) and env.action_space.shape == (action_dim,)
                transition = env.step(np.zeros(action_dim, dtype=np.float32))
                assert_finite_tree(transition[:2])
                reports.append(dict(environment=name, observations=observation_dim, actions=action_dim,
                                    tasks=len(env.unwrapped.task_infos), seeded_reset=True))
            finally:
                env.close()
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods', default=','.join(METHODS))
    parser.add_argument('--families', default='pointmaze')
    parser.add_argument('--skip-agents', action='store_true')
    parser.add_argument('--check-environments', action='store_true')
    parser.add_argument('--dataset-dir', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    methods, families = args.methods.split(','), args.families.split(',')
    assert set(methods) <= set(METHODS) and set(families) <= set(FAMILIES)
    report = dict(backend=jax.default_backend(), source=str(ROOT), agents=[])
    assert report['backend'] == 'cpu'
    if not args.skip_agents:
        for method in methods:
            for family in families:
                result = verify_agent(method, family)
                report['agents'].append(result)
                print(json.dumps(result), flush=True)
    if args.dataset_dir:
        report['datasets'] = inspect_datasets(args.dataset_dir)
    if args.check_environments:
        report['environments'] = verify_environments()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(passed=True, agent_checks=len(report['agents']),
                         datasets=len(report.get('datasets', [])),
                         environments=len(report.get('environments', [])))), flush=True)


if __name__ == '__main__':
    main()
