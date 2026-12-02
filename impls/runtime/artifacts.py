"""Identity, serialization and immutable dependencies for baseline studies."""
from functools import lru_cache
import hashlib
import json
import os
import shutil
from pathlib import Path
import pickle
import sys
from datetime import datetime
from zoneinfo import ZoneInfo


def stamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def sha(path):
    with Path(path).open('rb') as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            digest.update(block)
        return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def plain(value):
    if isinstance(value,dict): return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [plain(v) for v in value]
    if isinstance(value,Path): return str(value)
    if hasattr(value,'tolist'): return plain(value.tolist())
    if isinstance(value,float) and (value!=value or abs(value)==float('inf')): return None
    return value


def write(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(plain(data),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def status(output,state,**extra):
    d={'status':state,'updated_at':stamp(),'pid':os.getpid(),**extra}
    write(Path(output)/'status.json',d)
    print(json.dumps(plain(d),ensure_ascii=False),flush=True)


def worker_source():
    from impls.runtime.sources import ogpc_root
    return ogpc_root()


def baseline_artifact(path):
    """Locate an existing baseline result tree independently of its source code."""
    path = Path(path)
    layout = Path('impls/exp/baseline')
    historical = Path('/home/eai/Research/CoGHP') / layout
    if path.is_relative_to(historical):
        suffix = path.relative_to(historical)
    elif path.is_relative_to(layout):
        suffix = path.relative_to(layout)
    else:
        return path if path.is_absolute() else worker_source() / path
    local = worker_source() / layout / suffix
    if local.exists():
        return local
    return Path(os.environ.get('OGPC_BASELINE_ARTIFACTS', historical)).expanduser() / suffix


def diagnostics_source():
    return worker_source() / 'vendor/diagnostics/round3'


def worker_pythonpath():
    return os.pathsep.join(map(str, (worker_source(), diagnostics_source())))


def use_local_diagnostics():
    source = diagnostics_source()
    for name, module in tuple(sys.modules.items()):
        if name == 'diagnostics' or name.startswith('diagnostics.'):
            origin = getattr(module, '__file__', None)
            if origin is None or not Path(origin).resolve().is_relative_to(source):
                raise RuntimeError(f'{name} already loaded from {origin}; use a fresh OGPC worker')
    if str(source) in sys.path:
        sys.path.remove(str(source))
    sys.path.insert(0, str(source))
    return source


def freeze_diagnostics(source):
    shutil.copytree(diagnostics_source() / 'diagnostics', Path(source) / 'diagnostics',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))


@lru_cache(maxsize=1)
def _historical_files(project):
    return read(project / 'vendor/diagnostics/history/index.json')['files']


def source_witness(source, relative, digest):
    """Find the registered bytes inside OGPC, including pre-migration snapshots."""
    project = worker_source()
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Invalid source manifest entry: {relative}')
    source = Path(source).resolve()
    if source.is_relative_to(project) and source.is_dir():
        candidate = (source / relative).resolve()
        if not candidate.is_relative_to(source) or not candidate.is_file() or sha(candidate) != digest:
            raise ValueError(f'Frozen source changed: {relative}')
        return candidate
    index = _historical_files(project)
    candidates = [project / index[digest]] if digest in index else []
    candidates.append(project / relative)
    candidates.extend(project / 'vendor/diagnostics' / name / relative for name in ('round3', 'round2', 'round1'))
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate.is_relative_to(project) and candidate.is_file() and sha(candidate) == digest:
            return candidate
    raise ValueError(f'No matching project-local source for {relative} ({digest})')


def snapshot_file(root, relative):
    root = Path(root)
    return source_witness(root / 'source', relative, read(root / 'source_manifest.json')[relative])


def verify_study_sources(root):
    root = Path(root)
    manifest = root / 'source_manifest.json'
    campaign = root / 'campaign.json'
    if campaign.is_file():
        registered = read(campaign).get('source_manifest_sha256')
        if registered and sha(manifest) != registered:
            raise ValueError(f'Frozen study manifest changed: {manifest}')
    cfg = root / 'config.json'
    if cfg.is_file() and read(cfg).get('study_kind') == 'round4_supervision_decomposition':
        from impls.legacy.utils.supervision_sources import verify_snapshot
        verify_snapshot(root / 'source', manifest)
        return
    entries = read(manifest)
    migrated = 'impls/runtime/sources.py' in entries
    for relative, digest in entries.items():
        source_witness(root / 'source', relative, digest)
        if migrated:
            base = diagnostics_source() if relative.startswith('diagnostics/') else worker_source()
            path = (base / relative).resolve()
            if not path.is_relative_to(base) or sha(path) != digest:
                raise ValueError(f'OGPC worker differs from the registered source: {relative}')


def dependencies(root):
    verify_study_sources(root)
    use_local_diagnostics()


def record_for(root,job):
    return next(r for r in read(Path(root)/'inventory.json')['selected'] if r['id']==job)


def policy_for(root,job,platform='cpu',trained=None,checkpoint_step=1000000):
    dependencies(root)
    from impls.agents.frozen import Policy
    p=Policy(record_for(root,job),platform=platform)
    if trained is not None:
        import flax.serialization
        from flax.core import FrozenDict
        side=read(Path(trained).with_suffix('.json'))
        if sha(trained)!=side['sha256']: raise ValueError('Experimental checkpoint mismatch')
        if side['original_checkpoint_sha256']!=p.record['checkpoint_sha256']:
            raise ValueError('Experimental checkpoint has different ancestor')
        with Path(trained).open('rb') as f: payload=pickle.load(f)
        p.agent=p.agent.replace(config=FrozenDict(payload['agent_config']))
        p.agent=p.jax.device_put(flax.serialization.from_state_dict(p.agent,payload['agent']))
        p.config=dict(payload['agent_config'])
    elif checkpoint_step!=1000000:
        import flax.serialization
        from impls.runtime.checkpoints import validate_metadata
        cp=p.artifacts/f'params_{checkpoint_step}.pkl'
        side=read(p.artifacts/f'checkpoint_{checkpoint_step}.json')
        if sha(cp)!=side['sha256']: raise ValueError('Historical checkpoint hash differs')
        with cp.open('rb') as f: payload=pickle.load(f)
        validate_metadata(payload['metadata'],p.metadata,required=True)
        if payload['step']!=checkpoint_step: raise ValueError('Wrong historical step')
        p.agent=p.jax.device_put(flax.serialization.from_state_dict(p.agent,payload['agent']))
    return p


def save_training(policy,output,step,arm,agent_config,rng_states,metrics,from_scratch=False):
    import flax.serialization
    path=Path(output)/f'checkpoint_{step}.pkl'
    if path.exists(): raise FileExistsError(path)
    payload={'agent':flax.serialization.to_state_dict(policy.jax.device_get(policy.agent)),
             'agent_config':dict(agent_config),'additional_updates':step,'arm':arm,
             'from_scratch':from_scratch,'original_checkpoint_sha256':policy.record['checkpoint_sha256'],
             'rng_states':rng_states,'metrics':metrics}
    with path.with_suffix('.pkl.tmp').open('xb') as f: pickle.dump(payload,f,pickle.HIGHEST_PROTOCOL)
    path.with_suffix('.pkl.tmp').replace(path)
    write(path.with_suffix('.json'),{'sha256':sha(path),'bytes':path.stat().st_size,
          'original_checkpoint_sha256':policy.record['checkpoint_sha256'],
          'additional_updates':step,'from_scratch':from_scratch,'arm':arm,'saved_at':stamp()})
    return path
