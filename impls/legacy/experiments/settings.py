"""Resolve experiment inputs independently of launcher filenames and cwd.

The CLI selects a JSON configuration before importing any numerical modules.
Workers use the resolved copy in their frozen source tree.
"""
import copy
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / 'configs/legacy/goal_planning/goal_planning.json'


def load_config(path=None):
    path = Path(path or os.environ.get('COGHP_CONFIG', DEFAULT_CONFIG)).resolve()
    config = json.loads(path.read_text())
    if config.get('schema_version') != 1:
        raise ValueError('Unsupported navigation configuration schema.')
    for name in ('paths', 'inputs', 'training', 'comparison'):
        if not isinstance(config.get(name), dict):
            raise ValueError(f'Configuration requires a {name} object.')
    config = copy.deepcopy(config)
    for name, value in config['paths'].items():
        p = Path(value).expanduser()
        config['paths'][name] = str((ROOT / p).resolve() if not p.is_absolute() else p)
    if not all(type(config['comparison'][name]) is int and config['comparison'][name] > 0
               for name in ('base_steps', 'critic_steps', 'target_steps')):
        raise ValueError('Comparison budgets must be positive integers.')
    if not (config['comparison']['base_steps'] < config['comparison']['critic_steps']
            < config['comparison']['target_steps']):
        raise ValueError('Require base_steps < critic_steps < target_steps.')
    milestones = config['comparison'].get('milestones', [])
    if (not milestones or any(type(step) is not int for step in milestones)
            or milestones != sorted(set(milestones))
            or milestones[0] < config['comparison']['critic_steps']
            or milestones[-1] != config['comparison']['target_steps']):
        raise ValueError('Milestones must increase from the critic budget through the target budget.')
    return config


CONFIG = load_config()


def path(name):
    return Path(CONFIG['paths'][name])


def run(name):
    """Resolve a named input through the versioned historical run registry."""
    value = CONFIG['inputs'][name]
    if isinstance(value, dict) and set(value) == {'path'}:
        p = Path(value['path']).expanduser()
        return (ROOT / p).resolve() if not p.is_absolute() else p
    registry = json.loads(path('registry').read_text())
    entry = registry['runs'][value]
    return Path(entry['path'])


def resolved_config():
    config = copy.deepcopy(CONFIG)
    config['inputs'] = {name: {'path': str(run(name))} for name in CONFIG['inputs']}
    return config


DATA = path('data')
VALIDATION = path('validation')
CACHE = path('cache')
TRAIN_HASH = CONFIG['dataset_sha256']
TRAIN_RUN = run('base_training')
