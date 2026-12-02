"""Resolve historical teacher identities to the byte-verified sources shipped with OGPC."""

from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path


_MANIFEST = Path('vendor/teachers/manifest.json')


def ogpc_root():
    """Locate the checkout from installed source or a standalone frozen worker."""
    for parent in Path(__file__).resolve().parents:
        if (parent / _MANIFEST).is_file():
            return parent
    configured = os.environ.get('OGPC_ROOT')
    if configured and (Path(configured) / _MANIFEST).is_file():
        return Path(configured).resolve()
    raise FileNotFoundError(f'Cannot locate {_MANIFEST}. Set OGPC_ROOT to the OGPC checkout.')


def local_teacher_source(record_or_source, source_signature=None):
    """Map a campaign path or inventory record to its local frozen source tree.

    A source signature identifies relocated records. For historical campaign
    paths and local bundle paths, also check that the variant agrees with any
    supplied signature. Never read files from the path in the input record.
    """
    manifest_path = ogpc_root() / _MANIFEST
    variants = json.loads(manifest_path.read_text())
    if isinstance(record_or_source, Mapping):
        record_signature = record_or_source.get('source_signature')
        if source_signature and record_signature and source_signature != record_signature:
            raise ValueError('Conflicting teacher source signatures')
        source_signature = source_signature or record_signature
        source = Path(record_or_source['source'])
    else:
        source = Path(record_or_source)

    variant = next((name for name, spec in variants.items()
                    if source.parts[-3:] == ('vendor', 'teachers', name)
                    or source.parts[-2:] == (spec['campaign'], 'source')), None)
    if variant is None and source_signature:
        variant = next((name for name, spec in variants.items()
                        if spec['code_signature'] == source_signature), None)
    if variant is None:
        raise ValueError(f'Unrecognized teacher source {source} (signature {source_signature})')

    spec = variants[variant]
    if source_signature and source_signature != spec['code_signature']:
        raise ValueError(f'Teacher source signature mismatch for {variant}')
    files = spec['files']
    signature = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if signature != spec['code_signature']:
        raise ValueError(f'Teacher source manifest changed for {variant}')
    directory = manifest_path.parent / variant
    for relative, expected in files.items():
        path = directory / relative
        if not path.resolve().is_relative_to(directory) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Teacher source file changed: {variant}/{relative}')
    return directory


def local_teacher_record(record):
    """Return a record for the legacy loader while preserving the original inventory."""
    return {**record, 'source': str(local_teacher_source(record))}
