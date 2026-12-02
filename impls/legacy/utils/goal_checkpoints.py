"""Validated exact continuation of trusted, locally produced pilot checkpoints.

Checkpoint files are Python pickle and must not be loaded from untrusted sources.
Run directories are immutable: continuation writes into a new run directory.
"""
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import pickle

import flax.serialization
import jax
import numpy as np

from impls.legacy.utils.trajectory_data import sha256
from impls.legacy.utils.source_layout import SOURCE_FOLDERS, training_file as _training_file, verify_files


CONFIG_KEYS = (
    'scientific_main_run', 'seed', 'batch_size', 'feature_dim', 'mixer_width',
    'h_cycles', 'l_cycles', 'hidden_dims', 'mqe_latent', 'mqe_components',
    'learning_rate', 'high_objective', 'gaussian_std', 'low_action_temperature',
    'no_retry', 'proposal_quaternion_projection', 'physical_gpu',
    'cuda_visible_devices', 'runtime_environment', 'goal_spec', 'normalization',
    'versions',
)
SAMPLER_KEYS = {'value', 'low_actor', 'mqe', 'proposal'}
MODEL_KEYS = {'low', 'mqe', 'proposal'}


def _canonical(value):
    """Treat JSON list/tuple representations identically, without numeric casts."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _verify_source(run_root, current_root):
    manifest_path = run_root / 'source_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    expected = {name: digest for name, digest in manifest['files'].items()
                if _training_file(name)}
    required = {'impls/legacy/utils/trajectory_data.py', 'impls/legacy/utils/goal_spec.py',
                'impls/legacy/agents/goal_planning.py', 'impls/legacy/networks/goal_planning.py',
                'impls/legacy/utils/flax_utils.py', 'impls/legacy/networks/backbones.py'}
    legacy = {'impls/round1/data.py', 'impls/round1/goals.py',
              'impls/round1/learning.py', 'impls/round1/models.py',
              'impls/legacy/utils/flax_utils.py', 'impls/legacy/networks/backbones.py'}
    if not required.issubset(expected) and not legacy.issubset(expected):
        raise ValueError('Resume source manifest lacks required training files.')
    migration = verify_files(current_root, expected, exact_training=True)
    return {'source_manifest': str(manifest_path),
            'source_manifest_sha256': sha256(manifest_path),
            'verified_training_files': len(expected), **migration}


def _verify_config(saved, current):
    for name in CONFIG_KEYS:
        if name not in saved or name not in current:
            raise ValueError(f'Resume config lacks required field: {name}')
        if _canonical(saved[name]) != _canonical(current[name]):
            raise ValueError(f'Resume config mismatch: {name}')
    # Creation timestamps may differ for an independently verified identical pool.
    for name in ('contract', 'pool_sha256', 'unique_labels', 'pool_summary'):
        if name not in saved.get('pool_manifest', {}) or name not in current.get('pool_manifest', {}):
            raise ValueError(f'Resume pool manifest lacks required field: {name}')
        if _canonical(saved['pool_manifest'][name]) != _canonical(current['pool_manifest'][name]):
            raise ValueError(f'Resume pool mismatch: {name}')


def _verify_tree(template, restored, name):
    template_dict = flax.serialization.to_state_dict(template)
    restored_dict = flax.serialization.to_state_dict(restored)
    # The initial counter is a Python int; JIT materializes it as int32.
    # Validate its scalar/integer value separately from array dtype identity.
    template_dict.pop('step')
    counter = np.asarray(restored_dict.pop('step'))
    if counter.shape != () or counter.dtype.kind not in 'iu':
        raise ValueError(f'Resume model counter must be a scalar integer: {name}')
    before, structure = jax.tree_util.tree_flatten(template_dict)
    after, restored_structure = jax.tree_util.tree_flatten(restored_dict)
    if structure != restored_structure:
        raise ValueError(f'Resume state structure mismatch: {name}')
    for index, (a, b) in enumerate(zip(before, after)):
        if np.shape(a) != np.shape(b) or np.asarray(a).dtype != np.asarray(b).dtype:
            raise ValueError(f'Resume state shape/dtype mismatch: {name} leaf {index}')


def load_resume(path, config, states, samplers, current_root):
    """Return ``(restored_states, completed_step, lineage)`` after validation.

    ``config['steps']`` is the desired total step count, not additional updates.
    Only mutate sampler RNGs after every model and provenance check has passed.
    The caller must begin at ``completed_step + 1`` and save into a new run root.
    """
    path = Path(path).resolve()
    current_root = Path(current_root).resolve()
    sidecar = json.loads(path.with_suffix('.json').read_text())
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if sidecar.get('sha256') != digest:
        raise ValueError('Resume checkpoint SHA256 mismatch.')
    saved = pickle.loads(payload)
    step = saved.get('step')
    if isinstance(step, bool) or not isinstance(step, int) or step < 1 or sidecar.get('step') != step:
        raise ValueError('Resume checkpoint step/sidecar mismatch.')
    target = config.get('steps')
    if isinstance(target, bool) or not isinstance(target, int) or target <= step:
        raise ValueError('Resume target total steps must exceed checkpoint step.')
    _verify_config(saved['config'], config)
    source = _verify_source(path.parent, current_root)
    if set(states) != MODEL_KEYS or set(saved.get('models', {})) != MODEL_KEYS:
        raise ValueError('Resume requires exactly the low, mqe and proposal states.')
    if set(samplers.rngs) != SAMPLER_KEYS or set(saved.get('samplers', {})) != SAMPLER_KEYS:
        raise ValueError('Resume requires all four exact sampler RNG streams.')
    restored = {}
    for name, template in states.items():
        restored[name] = flax.serialization.from_state_dict(template, saved['models'][name])
        _verify_tree(template, restored[name], name)
        if int(restored[name].step) != step + 1:
            raise ValueError(f'Resume model counter mismatch: {name}; expected outer step + 1.')
    # Validate RNG representations on independent generators before touching caller state.
    sampler_states = copy.deepcopy(saved['samplers'])
    for name, rng in samplers.rngs.items():
        candidate = copy.deepcopy(rng)
        candidate.bit_generator.state = sampler_states[name]
    samplers.set_state(sampler_states)
    lineage = {
        'checkpoint': str(path), 'checkpoint_sha256': digest,
        'checkpoint_sidecar': str(path.with_suffix('.json')),
        'resumed_from_step': step, 'next_step': step + 1,
        'target_total_steps': target,
        'config_source': f'{path}::config',
        'config_sha256': hashlib.sha256(_canonical(saved['config']).encode()).hexdigest(),
        'sampler_streams': sorted(SAMPLER_KEYS),
        'model_state_counters': {name: int(state.step) for name, state in restored.items()},
        **source,
    }
    return restored, step, lineage
