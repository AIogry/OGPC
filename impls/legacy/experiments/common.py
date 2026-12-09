"""Shared metadata, source snapshots and worker configuration."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile
from zoneinfo import ZoneInfo

import numpy as np

from impls.legacy.experiments.settings import ROOT, resolved_config

SOURCE_FOLDERS = ('impls/agents', 'impls/networks', 'impls/utils',
                  'impls/evaluation', 'impls/experiments', 'impls/legacy',
                  'impls/runtime', 'impls/data', 'impls/graphs', 'impls/controllers',
                  'ogbench', 'tests', 'configs')


def stamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def serializable(value):
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    if isinstance(value, np.ndarray):
        return serializable(value.tolist())
    if isinstance(value, np.generic):
        return serializable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(serializable(value), ensure_ascii=False,
                                    indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def phase(root, stage, **extra):
    path = root / 'run.json'
    record = json.loads(path.read_text()) if path.exists() else {'started_at': stamp(), 'pid': os.getpid()}
    record.update(status='running', stage=stage, updated_at=stamp(), **serializable(extra))
    write(path, record)
    print(json.dumps({'time': stamp(), 'stage': stage, **serializable(extra)}), flush=True)


def source_files(root=ROOT):
    files = {p for folder in SOURCE_FOLDERS for p in (root / folder).rglob('*')
             if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    files.update(root / name for name in ('scripts/legacy/navigation/navigation.py', 'README.md',
                 'experiment_records/index.json', 'experiment_records/source_layout.json',
                 'experiment_records/dual_value_history.md'))
    return sorted(files)


def snapshot(destination, *, archive_name=None):
    """Freeze code plus resolved configuration; return hashes of exact bytes.

    A directory snapshot is executable. An archive contains the same relative
    layout, including configuration paths resolved before the source is moved.
    """
    destination = Path(destination)
    blobs = {str(p.relative_to(ROOT)): p.read_bytes() for p in source_files()}
    blobs['configs/resolved.json'] = (json.dumps(resolved_config(), indent=2) + '\n').encode()
    if archive_name:
        with zipfile.ZipFile(destination / archive_name, 'x', zipfile.ZIP_DEFLATED) as archive:
            for name, data in sorted(blobs.items()):
                archive.writestr(name, data)
    else:
        destination.mkdir(parents=True, exist_ok=False)
        for name, data in blobs.items():
            output = destination / name
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(data)
    return {name: hashlib.sha256(data).hexdigest() for name, data in blobs.items()}


def extract_snapshot(archive_path, destination):
    """Extract our registered source archive, rejecting escaping filenames."""
    destination = Path(destination)
    with zipfile.ZipFile(archive_path) as archive:
        for name in archive.namelist():
            if not (destination / name).resolve().is_relative_to(destination.resolve()):
                raise ValueError(f'Unsafe archive member: {name}')
        archive.extractall(destination)
    return destination
