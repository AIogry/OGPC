"""Read-only archive validation and memory-mapped fields for trajectory statistics."""
from pathlib import Path
import shutil
import tempfile
import zipfile
import numpy as np
from impls.runtime.artifacts import read, write, sha
from impls.graphs.recurrence.recurrence_inputs import _model, _check_arrays


def prepare(path, destination, body, environment_source):
    path, destination = Path(path), Path(destination)
    if (destination/'summary.json').exists():
        saved = read(destination/'summary.json')
        if sha(path) != saved['sha256'] or any(sha(destination/name)!=digest for name,digest in saved['files'].items()):
            raise ValueError('Prepared trajectory inputs changed')
        return saved
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        folder = Path(temporary)/'fields'
        folder.mkdir()
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if '/' in name or not name.endswith('.npy'):
                    raise ValueError(f'Unexpected archive entry {name}')
                with archive.open(name) as src,(folder/name).open('wb') as dst:
                    shutil.copyfileobj(src,dst,1024*1024)
        data = {p.stem:np.load(p,mmap_mode='r',allow_pickle=False) for p in folder.glob('*.npy')}
        required = {'terminals','observations','qpos','qvel','actions'}
        if not required <= data.keys():
            raise ValueError(f'Missing fields: {required-data.keys()}')
        model = _model(body,base=environment_source)
        # Preserve invalid rows for geometric quality reporting instead of deleting them.
        shapes = {k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in data.items()}
        n = len(data['terminals'])
        if any(len(v)!=n for v in data.values()):
            raise ValueError('Archive fields have different row counts')
        finite = {k:sum(int((~np.isfinite(v[i:i+65536])).sum()) for i in range(0,n,65536)) for k,v in data.items()}
        checks = []
        if not any(finite.values()):
            _, checks = _check_arrays(data,body,model)
        else:
            if data['qpos'].shape[1]!=model['nq'] or data['qvel'].shape[1]!=model['nv']:
                raise ValueError('Physical field dimensions differ from frozen model')
            valid = np.isfinite(data['qpos'][:,:2]).all(1)&np.isfinite(data['observations'][:,:2]).all(1)
            if not np.array_equal(data['qpos'][valid,:2],data['observations'][valid,:2]):
                raise ValueError('Observed XY disagrees with physical XY')
            checks=['xy_finite_rows']
        ends = np.flatnonzero(np.asarray(data['terminals'],bool))
        starts = np.r_[0,ends[:-1]+1] if len(ends) else np.array([],dtype=int)
        trailing = int(ends[-1]+1) if len(ends) else 0
        lengths = ends-starts+1
        np.save(folder/'starts.npy',starts)
        np.save(folder/'ends.npy',ends)
        summary = dict(path=str(path.resolve()),sha256=sha(path),bytes=path.stat().st_size,
            body=body,fields=shapes,nonfinite_values=finite,rows=n,episodes=len(ends),
            incomplete_tail_start=trailing if trailing<n else None,incomplete_tail_rows=n-trailing,
            effective_transitions=int(np.maximum(lengths-1,0).sum()),
            length_histogram={str(k):int(v) for k,v in zip(*np.unique(lengths,return_counts=True))},
            model=model,observation_checks=checks,speed_field='qvel[:, :2]',speed_unit='m/s',
            files={p.name:sha(p) for p in folder.glob('*.npy')})
        write(folder/'summary.json',summary)
        folder.rename(destination)
    return summary
