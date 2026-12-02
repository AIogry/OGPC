"""Explicit, hash-checked compatibility for the source-layout integration.

Historical manifests remain immutable. A migration is accepted only for a
registered old digest and the exact reviewed replacement, including its complete
training dependency set. Unknown revisions still fail closed.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath

LAYOUT = 'experiment_records/source_layout.json'
LEGACY_FOLDERS = ('impls/round1', 'impls/round1_million')
SOURCE_FOLDERS = (*LEGACY_FOLDERS, 'impls/agents', 'impls/networks',
                  'impls/utils', 'impls/evaluation', 'impls/legacy/agents',
                  'impls/legacy/networks', 'impls/legacy/utils',
                  'impls/legacy/evaluation', 'ogbench')
SOURCE_EXCEPTIONS = {
    'impls/round1/checkpoints.py', 'impls/round1/runtime.py',
    'impls/round1_million/resume.py', 'impls/legacy/utils/goal_checkpoints.py',
    'impls/legacy/utils/goal_resume.py', 'impls/runtime/execution.py',
    'impls/legacy/utils/source_layout.py',
}


def source_path(root, name):
    p = PurePosixPath(name)
    root = Path(root).resolve()
    if p.is_absolute() or '..' in p.parts or not (root / p).resolve().is_relative_to(root):
        raise ValueError(f'Unsafe source manifest path: {name}')
    return root / p


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def training_file(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError(f'Unsafe source manifest path: {name}')
    return (any(name.startswith(folder + '/') for folder in SOURCE_FOLDERS)
            and name not in SOURCE_EXCEPTIONS and '__pycache__' not in p.parts
            and p.suffix not in ('.pyc', '.md'))


def training_inventory(root):
    root = Path(root)
    return {str(p.relative_to(root)): p for folder in SOURCE_FOLDERS
            for p in (root / folder).rglob('*')
            if p.is_file() and training_file(str(p.relative_to(root)))}


def verify_files(root, expected, *, exact_training=False, allowed_additions=(), require_migration=False):
    root = Path(root)
    layout = None
    migrated = []
    for name, sha in expected.items():
        p = source_path(root, name)
        if not require_migration and p.is_file() and digest(p) == sha:
            continue
        if layout is None:
            layout_path = root / LAYOUT
            layout = json.loads(layout_path.read_text()) if layout_path.is_file() else {}
        record = layout.get('mappings', {}).get(name, {})
        if sha not in record.get('previous_sha256', []):
            raise ValueError(f'Executing source mismatch (unregistered revision): {name}')
        target = record.get('path')
        if target is not None:
            replacement = source_path(root, target)
            if not replacement.is_file() or digest(replacement) != record.get('sha256'):
                raise ValueError(f'Executing source mismatch after migration: {name} -> {target}')
        elif record.get('reason') != 'empty package marker retired':
            raise ValueError(f'Unregistered source removal: {name}')
        migrated.append(name)
    actual = training_inventory(root)
    if migrated:
        locked = layout['training_files']
        if actual.keys() != locked.keys():
            raise ValueError('Migrated training source file set differs.')
        for name, sha in locked.items():
            if digest(actual[name]) != sha:
                raise ValueError(f'Migrated training source hash differs: {name}')
    elif exact_training:
        missing = expected.keys() - actual.keys()
        added = actual.keys() - expected.keys() - set(allowed_additions)
        if missing or added:
            raise ValueError(f'Training source file set differs: missing={sorted(missing)}, added={sorted(added)}')
    return {'source_layout_migrations': migrated,
            'source_layout_sha256': digest(root / LAYOUT) if migrated else None}


def equivalent_data_contract(previous, requested, root):
    """Reuse an old cache only when its data contract and source mapping match."""
    if previous == requested:
        return True
    old, new = dict(previous), dict(requested)
    old_code, new_code = old.pop('code', {}), new.pop('code', {})
    if old != new or set(old_code) != {'data.py', 'goals.py'}:
        return False
    names = {'data.py': 'trajectory_data.py', 'goals.py': 'goal_spec.py'}
    if set(new_code) != set(names.values()):
        return False
    try:
        verify_files(root, {'impls/round1/' + name: sha for name, sha in old_code.items()},require_migration=True)
        layout=json.loads((Path(root)/LAYOUT).read_text())
        for previous_name,current_name in names.items():
            target=layout['mappings']['impls/round1/'+previous_name]['path']
            if not target or digest(source_path(root,target))!=new_code[current_name]:
                return False
        return True
    except (ValueError,KeyError,OSError):
        return False
