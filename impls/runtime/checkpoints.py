"""Experiment identity and atomic full-state checkpoints for baseline runs."""
import hashlib
import json
import os
import pickle
from pathlib import Path

import flax
import jax


def plain_config(value):
    if hasattr(value, 'to_dict'):
        value = value.to_dict()
    return json.loads(json.dumps(value, default=lambda x: dict(x)))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def build_metadata(config, environment, seed, git_commit, code_signature):
    config = plain_config(config)
    identity = dict(config=config, environment=environment, seed=seed)
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return dict(schema_version=1, **identity, configuration_signature=signature,
                git_commit=git_commit, code_signature=code_signature)


def validate_metadata(actual, expected, required=True):
    if actual is None:
        if required:
            raise ValueError('Checkpoint has no experiment identity metadata.')
        return
    for key in ('configuration_signature', 'environment', 'seed'):
        if actual.get(key) != expected.get(key):
            raise ValueError(f'Checkpoint {key} differs from the requested experiment.')
    if required:
        for key in ('git_commit', 'code_signature'):
            if not expected.get(key) or actual.get(key) != expected[key]:
                raise ValueError(f'Checkpoint {key} differs from the frozen source.')


def save_checkpoint(agent, directory, step, metadata, train_dataset, validation_dataset):
    """Persist optimizer, targets, policy RNG and sampler RNGs in one atomic file."""
    directory = Path(directory)
    path = directory / f'params_{step}.pkl'
    if path.exists():
        raise FileExistsError(f'Refusing to replace checkpoint: {path}')
    payload = dict(agent=flax.serialization.to_state_dict(jax.device_get(agent)),
                   step=int(step), metadata=metadata,
                   train_sampler_rng=train_dataset.rng.bit_generator.state,
                   validation_sampler_rng=(validation_dataset.rng.bit_generator.state
                                           if validation_dataset is not None else None))
    temporary = path.with_suffix('.pkl.tmp')
    with temporary.open('xb') as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    with path.open('rb') as stream:
        checkpoint_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    write_json(directory / f'checkpoint_{step}.json', dict(
        step=int(step), file=path.name, bytes=path.stat().st_size,
        sha256=checkpoint_hash, metadata=metadata,
    ))
    print(f'Saved complete training state: {path}', flush=True)


def restore_checkpoint(agent, directory, step, metadata, train_dataset,
                       validation_dataset, required=True):
    path = Path(directory) / f'params_{step}.pkl'
    sidecar = path.with_name(f'checkpoint_{step}.json')
    if required and not sidecar.is_file():
        raise ValueError(f'Missing checkpoint integrity record: {sidecar}')
    if sidecar.is_file():
        record = json.loads(sidecar.read_text())
        with path.open('rb') as stream:
            actual_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual_hash != record['sha256']:
            raise ValueError(f'Checkpoint checksum mismatch: {path}')
    with path.open('rb') as stream:
        payload = pickle.load(stream)
    if payload.get('step') != step:
        raise ValueError('Checkpoint update count does not match the requested step.')
    validate_metadata(payload.get('metadata'), metadata, required)
    agent = flax.serialization.from_state_dict(agent, payload['agent'])
    train_dataset.rng.bit_generator.state = payload['train_sampler_rng']
    if validation_dataset is not None:
        validation_dataset.rng.bit_generator.state = payload['validation_sampler_rng']
    return agent
