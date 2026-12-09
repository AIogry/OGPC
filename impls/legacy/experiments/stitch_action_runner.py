from impls.runtime.locks import dispatcher_lock
"""Dependency-aware dispatch for a single frozen teacher and two GPU 1 student workers."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

from impls.runtime.artifacts import read, sha, stamp, write




def verify_registered_source(root, files):
    """Audit a local run or the registered pre-migration run against OGPC-owned bytes."""
    import hashlib
    import json
    from zipfile import ZipFile
    from impls.runtime.sources import ogpc_root
    project = ogpc_root()
    folder = (Path(root) / 'source').resolve()
    if folder.is_relative_to(project):
        for rel, digest in files.items():
            path = (folder / rel).resolve()
            if not path.is_relative_to(folder) or sha(path) != digest:
                raise ValueError(f'Stitch source differs: {rel}')
        return
    with ZipFile(project / 'vendor/stitch/registered_sources.zip') as archive:
        known = json.loads(archive.read('manifests.json'))
        if files not in known.values():
            raise ValueError('Unregistered external Stitch source manifest')
        for rel, digest in files.items():
            if hashlib.sha256(archive.read('files/' + digest)).hexdigest() != digest:
                raise ValueError(f'Stitch source witness differs: {rel}')


def snapshot(root,repo,cfg):
    files=['configs/legacy/action_distillation/stitch_action.json',cfg['design'],cfg['teacher_reference'],'scripts/legacy/navigation/navigation.py',
        'impls/legacy/experiments/stitch_action.py','impls/legacy/experiments/stitch_action_runner.py',
        'impls/runtime/sources.py','impls/legacy/utils/stitch_routes.py','impls/legacy/utils/stitch_students.py','impls/legacy/evaluation/stitch_action.py','impls/legacy/evaluation/stitch_action_analysis.py',
        'impls/legacy/utils/supervision_decomposition.py','impls/legacy/utils/supervision_decomposition_training.py',
        'impls/legacy/utils/supervision_action_distillation.py','impls/runtime/artifacts.py','impls/legacy/networks/baseline_planner.py']
    digests={rel:sha(repo/rel) for rel in files};directory=root/'source';manifest=root/'source_manifest.json'
    if manifest.exists():
        if read(manifest)!=digests:
            revision=root/'revision_preflight_001'/'manifest.json'
            if not revision.exists():raise ValueError('Source differs from dispatch snapshot')
            repair=read(revision)
            if repair['original_manifest_sha256']!=sha(manifest) or repair['active_sources']!=digests:
                raise ValueError('Source differs from the pinned preflight revision')
            for rel in repair['changed']:
                if sha(revision.parent/'source'/rel)!=digests[rel]:raise ValueError('Preflight repair snapshot changed')
        return
    for f in files:
        dest=directory/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(repo/f,dest)
    write(manifest,digests)


def dispatch(root,cfg,repo,python):
    root=Path(root);repo=Path(repo);logdir=root/'logs';logdir.mkdir(exist_ok=True)
    with dispatcher_lock(root):
        snapshot(root,repo,cfg);write(root/'dispatch.json',{'started_at':stamp(),'pid':os.getpid(),'physical_gpu':1,'parallel_students':2,
            'parallel_evaluations':2,'dag':'final teacher -> cached labels -> 9 students; 3 interface preflights -> 11 paired evaluations -> report/audit',
            'source_snapshot_sha256':sha(root/'source_manifest.json')})
        if not read(root/'analysis/input_audit.json')['passed'] or len(read(root/'official_cohort.json')['rows'])!=200:
            raise ValueError('Offline input audit or official cohort unavailable')
        def stage(name,arm=None,seed=None,marker=None):
            if marker and marker.exists():return
            args=[name];args+=(['--arm',arm] if arm else []);args+=(['--seed',str(seed)] if seed is not None else [])
            tag='_'.join(str(x) for x in (name,arm,seed) if x is not None);cmd=[str(python),'-u',str(repo/'scripts/legacy/navigation/navigation.py'),'stitch-action',*args]
            cores=sorted(os.sched_getaffinity(0));slot=(sum(ord(c) for c in tag)%2 if seed is None else seed%2)
            # CPU thread caps keep independent JAX processes from oversubscribing the host. Both student processes see only the authorized GPU.
            use=cores[slot::2][:5];env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1',
                'PYTHONDONTWRITEBYTECODE':'1','PYTHONHASHSEED':'0','XLA_PYTHON_CLIENT_PREALLOCATE':'false','CUDA_DEVICE_ORDER':'PCI_BUS_ID'}
            with (logdir/(tag+'.log')).open('a') as f:
                p=subprocess.Popen(['taskset','-c',','.join(map(str,use)),*cmd],cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT)
                j={'stage':name,'arm':arm,'seed':seed,'pid':p.pid,'start':stamp(),'command':cmd,'cpu_affinity':use};write(logdir/(tag+'.json'),j)
                code=p.wait();j.update(exit_code=code,end=stamp());write(logdir/(tag+'.json'),j)
            if code:raise RuntimeError(f'{tag} exited {code}; see {logdir}/{tag}.log')
        while not (root/'teacher/exit.json').exists():
            pid=read(root/'teacher/worker.json')['pid']; cmdline=Path(f'/proc/{pid}/cmdline')
            if not cmdline.exists() or b'--env_name=pointmaze-giant-stitch-v0' not in cmdline.read_bytes():
                time.sleep(2)
                if not (root/'teacher/exit.json').exists():raise RuntimeError('Stitch teacher process is no longer running')
            else:time.sleep(15)
        if read(root/'teacher/exit.json')['status']!=0:raise RuntimeError('Teacher exited unsuccessfully')
        stage('action-labels',marker=root/'inputs/action_labels.json')
        def train(item):
            arm,seed=item;stage('train',arm,seed,root/'students'/f'{arm}__s{seed}'/'summary.json')
        def evaluate(item):
            arm,seed=item;name=arm if seed is None else f'{arm}__s{seed}';stage('evaluate',arm,seed,root/'evaluations'/name/'summary.json' if (root/'evaluations'/name/'protocol.json').exists() and (root/'evaluations'/name/'summary.json').exists() and 'records_sha256' in read(root/'evaluations'/name/'summary.json') else None)
        jobs=[(arm,seed) for arm in cfg['conditions'] for seed in cfg['student_seeds']]
        with ThreadPoolExecutor(2) as pool:list(pool.map(train,jobs))
        for arm in [*cfg['references'],cfg['conditions'][0]]:
            kind=arm if arm in cfg['references'] else 'student';stage('preflight',arm,0,root/'preflight'/(kind+'.json'))
        with ThreadPoolExecutor(2) as pool:list(pool.map(evaluate,[(arm,None) for arm in cfg['references']]+jobs))
        stage('report',marker=root/'analysis/completion_audit.json')
        if not read(root/'analysis/completion_audit.json')['passed']:raise ValueError('Completion audit unavailable')
        write(root/'dispatch_complete.json',{'at':stamp(),'report':str(root/'analysis/FINDINGS.md'),'audit_sha256':sha(root/'analysis/completion_audit.json')})
