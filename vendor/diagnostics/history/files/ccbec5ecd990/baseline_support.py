"""Identity, serialization and immutable dependencies for baseline studies."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
from datetime import datetime
from zoneinfo import ZoneInfo


def stamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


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


def dependencies(root):
    source=Path(root)/'source'
    sys.path.insert(0,str(source))
    for rel,digest in read(Path(root)/'source_manifest.json').items():
        if sha(source/rel)!=digest: raise ValueError(f'Frozen study source changed: {rel}')


def record_for(root,job):
    return next(r for r in read(Path(root)/'inventory.json')['selected'] if r['id']==job)


def policy_for(root,job,platform='cpu',trained=None,checkpoint_step=1000000):
    dependencies(root)
    from diagnostics.adapter import Policy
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
        from utils.experiment_utils import validate_metadata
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
