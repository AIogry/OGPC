"""OGPC code and source witnesses used by the Navigate supervision study."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

from impls.runtime.artifacts import read, sha, source_witness, write
from impls.runtime.sources import ogpc_root


def freeze_stage(directory, files):
    """Freeze checkout-relative files and register their hashes next to the snapshot."""
    project = ogpc_root()
    directory = Path(directory)
    files = set(files) | {'impls/legacy/utils/supervision_sources.py', 'impls/runtime/sources.py'}
    manifest = {}
    for relative in sorted(files):
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project / relative, target)
        manifest[relative] = sha(target)
    write(directory.with_name(directory.name + '_manifest.json'), manifest)


def verify_snapshot(directory, manifest_path):
    """Verify a local snapshot, or verify archived provenance using OGPC-owned bytes."""
    project = ogpc_root()
    directory = Path(directory).resolve()
    manifest = read(manifest_path)
    if directory.is_relative_to(project) and directory.is_dir():
        for relative, digest in manifest.items():
            path = (directory / relative).resolve()
            if not path.is_relative_to(directory) or sha(path) != digest:
                raise ValueError(f'Frozen Navigate source changed: {relative}')
        if 'impls/legacy/utils/supervision_sources.py' not in manifest:
            return 'OGPC run snapshot'

    # Historical jobs may retain only manifests, with their code directories
    # on an unavailable mount. Match the exact registered manifest, including
    # its filenames, against the original file bytes retained inside OGPC.
    archive = project / 'vendor/navigate/supervision_source_witnesses.zip'
    with ZipFile(archive) as witnesses:
        stages = json.loads(witnesses.read('index.json'))
        stage = stages.get(sha(manifest_path))
        if stage is not None:
            for relative, digest in manifest.items():
                if hashlib.sha256(witnesses.read(stage['files'][relative])).hexdigest() != digest:
                    raise ValueError(f'Historical Navigate source witness changed: {relative}')
            return 'OGPC historical source witness: ' + stage['stage']

    # New workers execute from the checkout. Also check those active files
    # against their registration, even when a local snapshot verified above.
    for relative, digest in manifest.items():
        if relative == 'docs/experiments/round4_supervision_decomposition_20261118.md':
            source_witness(directory, relative, digest)
            continue
        base = project / 'vendor/diagnostics/round3' if relative.startswith('diagnostics/') else project
        path = (base / relative).resolve()
        if not path.is_relative_to(base) or not path.is_file() or sha(path) != digest:
            raise ValueError(f'No matching OGPC source for registered Navigate file: {relative}')
    return 'OGPC checkout matching the registered source hashes'


def round4_planner(root):
    """Load the exact original planner identified by either generation of manifests."""
    project = ogpc_root()
    path = (project / 'vendor/navigate/round4_planner.py').resolve()
    manifest = read(Path(root) / 'label_source_manifest.json')
    expected = manifest.get('reference/baseline_planner.py') or manifest['vendor/navigate/round4_planner.py']
    if not path.is_relative_to(project) or sha(path) != expected:
        raise ValueError('Round4 reference planner differs from the registered implementation')
    spec = importlib.util.spec_from_file_location('ogpc_round4_planner', path)
    planner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(planner)
    return planner
