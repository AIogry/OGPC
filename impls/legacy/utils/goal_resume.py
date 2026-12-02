"""Join trusted full-state and later independent MQE continuations.

The result deliberately carries separate module update counts.  It is not a
synchronized checkpoint until the low and proposal learners catch up with MQE.
Only locally produced, trusted pickle files may be passed to this module.
"""
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import pickle
import zipfile

import flax.serialization

from impls.legacy.utils.goal_checkpoints import (
    SOURCE_FOLDERS, _canonical, _training_file, _verify_tree, load_resume,
)
from impls.legacy.utils.trajectory_data import sha256
from impls.legacy.utils.source_layout import verify_files, training_inventory


# Evaluation-only additions do not change a stored training update.
ALLOWED_ADDITIONS = frozenset({
    'impls/legacy/evaluation/goal_protocol.py',
    'impls/legacy/evaluation/goal_planning.py',
    'impls/legacy/evaluation/value_validation.py',
})


def _source_path(root, name):
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Unsafe source manifest path: {name}')
    result = root / name
    if not result.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Source path escapes its root: {name}')
    return result


def _read_checkpoint(path, label):
    sidecar = json.loads(path.with_suffix('.json').read_text())
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if sidecar.get('sha256') != digest:
        raise ValueError(f'{label} checkpoint SHA256 mismatch.')
    saved = pickle.loads(payload)
    step = saved.get('step')
    if isinstance(step, bool) or not isinstance(step, int) or step < 1 or sidecar.get('step') != step:
        raise ValueError(f'{label} checkpoint step/sidecar mismatch.')
    return saved, digest


def _verify_sources(base_checkpoint, current_root):
    manifest_path = base_checkpoint.parent / 'source_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    frozen_root = base_checkpoint.parent / 'source'
    files = manifest['files']
    for name, digest in files.items():
        path = _source_path(frozen_root, name)
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'Original frozen source hash differs: {name}')
    training = {name: digest for name, digest in files.items() if _training_file(name)}
    current = training_inventory(current_root)
    migration = verify_files(current_root, training, exact_training=True,
                             allowed_additions=ALLOWED_ADDITIONS)
    return frozen_root, training, {
        'original_frozen_source': str(frozen_root), **migration,
        'verified_frozen_files': len(files),
        'verified_current_training_files': len(training),
        'allowed_evaluation_additions': sorted(current.keys() - training.keys()),
    }


def _verify_critic_protocol(critic_checkpoint, base_checkpoint, base_sha, base, critic, training,
                            current_root):
    # The validation campaign stores workers one directory below protocol.json.
    campaign = critic_checkpoint.parent.parent
    protocol_path = campaign / 'protocol.json'
    protocol = json.loads(protocol_path.read_text())
    seed = str(base['config']['seed'])
    source_path = Path(critic.get('source_checkpoint', '')).resolve()
    registered_path = Path(protocol.get('checkpoints', {}).get(seed, '')).resolve()
    if source_path != base_checkpoint or registered_path != base_checkpoint:
        raise ValueError('MQE source checkpoint path mismatch.')
    if (critic.get('source_sha256') != base_sha or
            protocol.get('checkpoint_sha256', {}).get(seed) != base_sha):
        raise ValueError('MQE source checkpoint SHA256 mismatch.')
    if _canonical(critic.get('config')) != _canonical(base['config']):
        raise ValueError('MQE source configuration mismatch.')
    if protocol.get('train_only') != 'mqe':
        raise ValueError('MQE protocol is not an independent critic-only continuation.')
    if (critic['step'] <= base['step'] or
            critic['step'] not in protocol.get('new_steps', []) or
            critic['step'] > protocol.get('target_steps', -1)):
        raise ValueError('MQE checkpoint step is inconsistent with its continuation protocol.')
    if protocol.get('batch_size') != base['config']['batch_size']:
        raise ValueError('MQE protocol batch size mismatch.')
    data_sha = base['config']['pool_manifest']['contract'].get('dataset_sha256')
    if data_sha is None or protocol.get('data_sha256') != data_sha:
        raise ValueError('MQE protocol training dataset SHA256 mismatch.')
    source_files = protocol['source_files']
    if any(source_files.get(name) != digest for name, digest in training.items()):
        # A new critic continuation may use the registered canonical layout
        # while its base checkpoint still carries the original source paths.
        try:
            verify_files(current_root, training)
            verify_files(current_root, {name: digest for name, digest in source_files.items()
                                        if _training_file(name)}, exact_training=True,
                         allowed_additions=ALLOWED_ADDITIONS)
        except ValueError as error:
            raise ValueError(f'MQE protocol training source hash differs: {error}') from error
    archive_path = campaign / 'source.zip'
    with zipfile.ZipFile(archive_path) as archive:
        for name, digest in source_files.items():
            _source_path(campaign, name)  # Validate names without extracting.
            try:
                actual = hashlib.sha256(archive.read(name)).hexdigest()
            except KeyError as error:
                raise ValueError(f'MQE source archive is missing: {name}') from error
            if actual != digest:
                raise ValueError(f'MQE source archive hash differs: {name}')
    return {
        'mqe_protocol': str(protocol_path), 'mqe_protocol_sha256': sha256(protocol_path),
        'mqe_source_archive': str(archive_path), 'mqe_source_archive_sha256': sha256(archive_path),
        'mqe_verified_training_files': len(training),
    }


def load_sources(base_checkpoint, critic_checkpoint, config, states, samplers, current_root):
    """Restore independent learners atomically and return their actual update counts.

    ``config`` must be the original complete-checkpoint configuration with only
    ``steps`` increased.  Caller RNGs are changed only after every verification
    succeeds.  Template model states and the two source runs remain untouched.
    """
    base_checkpoint = Path(base_checkpoint).resolve()
    critic_checkpoint = Path(critic_checkpoint).resolve()
    current_root = Path(current_root).resolve()
    base, base_sha = _read_checkpoint(base_checkpoint, 'Base')
    critic, critic_sha = _read_checkpoint(critic_checkpoint, 'MQE')
    expected_config = copy.deepcopy(base['config'])
    expected_config['steps'] = config.get('steps')
    if _canonical(config) != _canonical(expected_config):
        raise ValueError('Continuation config may change only the total steps.')
    target = config.get('steps')
    if isinstance(target, bool) or not isinstance(target, int) or target <= critic['step']:
        raise ValueError('Continuation target must exceed the MQE completed step.')
    frozen_root, training, sources = _verify_sources(base_checkpoint, current_root)
    protocol = _verify_critic_protocol(
        critic_checkpoint, base_checkpoint, base_sha, base, critic, training, current_root)
    # Copy only the generators, not the million-row data and prepared label pool.
    pending_samplers = copy.copy(samplers)
    pending_samplers.rngs = copy.deepcopy(samplers.rngs)
    restored, base_step, lineage = load_resume(
        base_checkpoint, config, states, pending_samplers, frozen_root)
    mqe = flax.serialization.from_state_dict(states['mqe'], critic['critic'])
    _verify_tree(states['mqe'], mqe, 'mqe')
    if int(mqe.step) != critic['step'] + 1:
        raise ValueError('MQE model counter mismatch; expected completed step + 1.')
    pending_samplers.rngs['mqe'].bit_generator.state = copy.deepcopy(critic['sampler_mqe'])
    restored['mqe'] = mqe
    module_steps = {'low': base_step, 'proposal': base_step, 'mqe': critic['step']}
    provenance = {
        'base': lineage,
        'critic_checkpoint': str(critic_checkpoint), 'critic_sha256': critic_sha,
        'module_steps': module_steps.copy(), 'synchronized': False,
        'target_total_steps': target,
        'sampling_stream_steps': {'value': base_step, 'low_actor': base_step,
                                  'proposal': base_step, 'mqe': critic['step']},
        **sources, **protocol,
    }
    samplers.set_state(pending_samplers.get_state())
    return restored, module_steps, provenance
