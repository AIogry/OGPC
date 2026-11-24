"""Audit raw Stitch trajectories and freeze equal-duration, held-out-episode queries."""
import ast
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np

from impls.utils.baseline_support import read, sha, write
from impls.utils.supervision_decomposition import episode_layout


BODIES = ('point', 'ant', 'humanoid')
BLOCKS = ((1, 10), (11, 30), (31, 50), (51, 100))
REPO = Path(__file__).resolve().parents[2]
RAW = '/data/qijunrong/06-RL/offline-rl/data/raw_ogbench'


def donor_rows(starts, ends, h):
    """Absolute pre-action frame indices, including the final legal start of each episode."""
    if h < 1:
        raise ValueError('Expected a positive segment duration')
    starts = np.asarray(starts, np.int64)
    counts = np.maximum(np.asarray(ends) - starts - h + 1, 0)
    offsets = np.cumsum(counts) - counts
    return np.arange(counts.sum(), dtype=np.int64) + np.repeat(starts - offsets, counts)


def query_design(starts, ends, body):
    lengths = ends - starts
    panel = np.flatnonzero(lengths >= 100)
    if not len(panel):
        raise ValueError('No complete episode covers the entire query panel')
    body_id = BODIES.index(body)
    records = []
    for block, (lo, hi) in enumerate(BLOCKS, start=1):
        seed = [20261121, body_id, block]
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([*seed, 0])))
        episodes = rng.permutation(panel)
        durations = rng.permutation(np.arange(lo, hi + 1))
        for ix, episode in enumerate(episodes):
            duration = int(durations[ix % len(durations)])
            options = int(lengths[episode] - duration + 1)
            local_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([*seed, 1, int(episode)])))
            for start in sorted(local_rng.choice(options, min(2, options), replace=False)):
                records.append((episode, int(start), duration, block, starts[episode]+start))
    columns = np.asarray(records, dtype=np.int64).T
    queries = dict(zip(('episode', 'start', 'h', 'block', 'row'), columns))
    queries['query_id'] = np.arange(len(records), dtype=np.int64)
    if np.any(queries['row']+queries['h'] > ends[queries['episode']]):
        raise ValueError('Query crossed an episode boundary')
    return queries


def _model(body):
    import mujoco

    base = REPO / 'ogbench/locomaze'
    path = base / 'assets' / (body+'.xml')
    model = mujoco.MjModel.from_xml_path(str(path))
    src = base / (body + '.py')
    parsed = ast.parse(src.read_text())
    skips = {kw.value.value for call in ast.walk(parsed) if isinstance(call, ast.Call)
             for kw in call.keywords if kw.arg == 'frame_skip' and isinstance(kw.value, ast.Constant)}
    if len(skips) != 1:
        raise ValueError('Ambiguous frame skip in locomotion source')
    frame_skip, = skips
    joints = [dict(name=model.joint(i).name, type=int(model.jnt_type[i]),
                   qpos_address=int(model.jnt_qposadr[i]), qvel_address=int(model.jnt_dofadr[i]),
                   limited=bool(model.jnt_limited[i])) for i in range(model.njnt)]
    if body == 'point':
        if [j['type'] for j in joints] != [mujoco.mjtJoint.mjJNT_SLIDE]*2:
            raise ValueError('Point model does not have two slide coordinates')
    else:
        if (model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE or model.jnt_qposadr[0] != 0
                or model.jnt_dofadr[0] != 0 or not np.all(model.jnt_type[1:] == mujoco.mjtJoint.mjJNT_HINGE)
                or not np.all(model.jnt_limited[1:])
                or not np.array_equal(model.jnt_qposadr[1:], np.arange(7,model.nq))
                or not np.array_equal(model.jnt_dofadr[1:], np.arange(6,model.nv))):
            raise ValueError('Model indices differ from registered free root and limited hinges')
    return {'nq': model.nq, 'nv': model.nv, 'joints': joints, 'timestep': model.opt.timestep,
            'frame_skip': frame_skip, 'step_seconds': model.opt.timestep * frame_skip,
            'xml_sha256': sha(path), 'env_source_sha256': sha(src)}


def _motion(q, pos, vel, body, starts):
    i = q['row']
    j = i + q['h']
    xy = np.asarray(pos[:, :2], np.float64)
    delta = xy[j] - xy[i]
    q['dx'], q['dy'] = delta.T
    q['displacement'] = np.linalg.norm(delta, axis=1)
    increments = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    increments[starts[1:] - 1] = 0.
    prefix = np.r_[0., np.cumsum(increments, dtype=np.float64)]
    q['path_length'] = prefix[j]-prefix[i]
    for endpoint, rows in (('entry',i), ('exit',j)):
        q[endpoint+'_speed'] = np.linalg.norm(vel[rows,:2].astype(np.float64), axis=1)
    angle = np.full(len(i), np.nan)
    if body != 'point':
        a = pos[i,3:7].astype(np.float64)
        b = pos[j,3:7].astype(np.float64)
        a /= np.linalg.norm(a, axis=1)[:,None]
        b /= np.linalg.norm(b, axis=1)[:,None]
        angle = 2*np.arccos(np.clip(np.abs(np.sum(a*b, axis=1)),0.,1.))
    q['root_angle'] = angle
    q['motion_group'] = np.select([q['displacement'] >= .1, q['path_length'] >= .30,
                                    angle >= np.deg2rad(15.)],[1,2,3],default=4).astype(np.int8)


def _check_arrays(data, body, model):
    fields = {}
    n = len(data['terminals'])
    for k,a in data.items():
        if (a.ndim not in (1,2) or len(a) != n or not all(np.isfinite(a[i:i+65536]).all()
                                                          for i in range(0,n,65536))):
            raise ValueError(f'Nonfinite or incompatible archive field {k}')
        fields[k] = {'dtype': str(a.dtype), 'shape': list(a.shape), 'all_finite': True}
    p,v,ob = (data[k] for k in ('qpos','qvel','observations'))
    if p.shape[1] != model['nq'] or v.shape[1] != model['nv']:
        raise ValueError('Archive physical degrees of freedom differ from compiled model')
    checks = [('xy', ob[:,:2], p[:,:2])]
    if body == 'ant':
        checks.append(('full_qpos', ob[:,:model['nq']], p))
    if body != 'point':
        checks.append(('qvel', ob[:,-model['nv']:], v))
    if body == 'humanoid':
        checks.append(('hinge_position', ob[:,2:2+model['nq']-7], p[:,7:]))
    for name,x,y in checks:
        if not all(np.array_equal(x[i:i+65536],y[i:i+65536]) for i in range(0,n,65536)):
            raise ValueError(f'Observations disagree with pre-decision {name}')
    if body != 'point':
        norm_min = min(float(np.linalg.norm(p[i:i+65536,3:7].astype(np.float64),axis=1).min())
                       for i in range(0,n,65536))
        if norm_min <= 0.:
            raise ValueError('Zero quaternion in raw physical data')
    return fields, [k for k,_,_ in checks]


def prepare(root, body):
    root = Path(root)
    parent = root / 'inputs'
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / body
    if dest.is_dir():
        summary = read(dest/'summary.json')
        for name,digest in summary['files'].items():
            if sha(dest/name) != digest:
                raise ValueError(f'Prepared input changed: {name}')
        return summary
    config = read(root/'config.json')
    path = Path(config.get('raw_directory', RAW)) / f'{body}maze-giant-stitch-v0.npz'
    raw_sha = sha(path)
    with tempfile.TemporaryDirectory(dir=parent, prefix='.'+body+'-') as tmp:
        folder = Path(tmp)/'data'
        folder.mkdir()
        with zipfile.ZipFile(path) as archive:
            members = set(archive.namelist())
            expected = {'qpos.npy','qvel.npy','observations.npy','actions.npy','terminals.npy'}
            if members != expected:
                raise ValueError(f'Unexpected field set in {path}: {members}')
            for name in sorted(members):
                with archive.open(name) as source, (folder/name).open('wb') as sink:
                    shutil.copyfileobj(source,sink,1024*1024)
        data = {Path(k).stem: np.load(folder/k,mmap_mode='r',allow_pickle=False) for k in members}
        model = _model(body)
        fields, identity_checks = _check_arrays(data, body, model)
        term = data['terminals']
        if term.ndim != 1 or term.dtype != np.bool_:
            raise ValueError('Unexpected terminal array')
        starts, ends, _ = episode_layout(term)
        np.save(folder/'starts.npy', starts)
        np.save(folder/'ends.npy', ends)
        q = query_design(starts, ends, body)
        _motion(q, data['qpos'], data['qvel'], body, starts)
        np.savez(folder/'queries.npz', **q)
        # Raw archive and row index retain the exact original action and observation.
        del data, term
        for name in ('observations.npy','actions.npy','terminals.npy'):
            (folder/name).unlink()
        lengths = ends-starts
        dur,freq = np.unique(lengths,return_counts=True)
        per_h = {}
        for h in range(1,101):
            counts = np.maximum(0,lengths-h+1)
            selected = q['h']==h
            per_h[str(h)] = dict(donor_episodes=int(np.count_nonzero(counts)), donor_windows=int(counts.sum()),
                                queries=int(selected.sum()), query_episodes=int(len(np.unique(q['episode'][selected]))))
        summary = dict(body=body, raw_path=str(path), raw_sha256=raw_sha, fields=fields, model=model,
                       step_seconds=model['step_seconds'], equal_observation_fields=identity_checks,
                       source_sha256=sha(__file__), episode_layout_sha256=sha(Path(__file__).with_name('supervision_decomposition.py')),
                       episodes=len(starts), query_episodes=int(np.sum(lengths>=100)), queries=len(q['row']),
                       length_histogram={str(x):int(c) for x,c in zip(dur,freq)}, per_h=per_h,
                       raw_windows_all_h=sum(row['donor_windows'] for row in per_h.values()),
                       files={p.name:sha(p) for p in sorted(folder.iterdir())})
        write(folder/'summary.json',summary)
        os.rename(folder,dest)
    return summary
