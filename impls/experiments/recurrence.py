"""Register, verify and execute the full-library Stitch recurrence study."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from impls.runtime.artifacts import read, sha, stamp, write

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / 'configs/trajectory_audit/giant_stitch_segment_recurrence.json'


def register(root, cfg):
    plan = REPO / cfg['plan']
    inputs = {}
    for body in cfg['bodies']:
        path = Path(cfg['raw_directory']) / f'{body}maze-giant-stitch-v0.npz'
        if not path.is_file():
            raise FileNotFoundError(path)
        inputs[body] = dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))
    revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    root.mkdir(parents=True,exist_ok=False)
    shutil.copy2(plan,root/'plan.md')
    write(root/'config.json',cfg)
    write(root/'raw_inputs.json',inputs)
    write(root/'protocol.json',dict(registered_at=stamp(),source_commit=revision,
        plan_sha256=sha(root/'plan.md'),config_sha256=sha(root/'config.json'),
        input_manifest_sha256=sha(root/'raw_inputs.json'), scope='data statistics',
        query_source='all full trajectories with at least 100 valid actions',
        donor_source='all complete same-body same-h legal windows',
        matching='float64 joint displacement, entry body and exit body; inclusive thresholds',
        main_estimand='foreign-trajectory recurrence at kappa=1 with at least one distinct donor',
        all_horizons=list(range(1,101))))
    write(root/'status.json',dict(status='registered',at=stamp()))
    print(f'Registered {root}',flush=True)


@contextmanager
def study_lock(root):
    with (root/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def freeze(root, stage, source_parent=None, overlays=()):
    """Snapshot sources for each stage, with a separate immutable directory for retries."""
    from impls.runtime.queue import snapshot

    directory = root/'stages'/stage
    directory.mkdir(parents=True,exist_ok=True)
    attempts = sorted(directory.glob('attempt_*'))
    attempt = directory/f'attempt_{len(attempts):03d}'
    attempt.mkdir()
    if source_parent is not None:
        approved=snapshot(Path(source_parent))
        shutil.copytree(approved,attempt/'source')
        changes={}
        for relative in overlays:
            target=attempt/'source'/relative
            changes[relative]=dict(before=sha(target),after=sha(REPO/relative))
            shutil.copy2(REPO/relative,target)
        if changes:
            write(attempt/'runtime_overlay.json',dict(base_source=str(approved),files=changes))
            manifest=read(attempt/'source/manifest.json')
            for relative in changes:manifest[relative]=sha(attempt/'source'/relative)
            write(attempt/'source/manifest.json',manifest)
    source = snapshot(attempt)
    write(attempt/'dispatch.json',dict(at=stamp(),source_manifest_sha256=sha(source/'manifest.json'),
        pid=os.getpid(),python=sys.executable,parent_attempt=attempts[-1].name if attempts else None))
    return attempt,source


def worker_command(root, source, *parts):
    return [sys.executable,'-B','-u',str(source/'scripts/ogpc.py'),'segment-recurrence',
            'worker','--root',str(root),*parts]


def invoke(root, attempt, source, parts):
    tag = '__'.join(parts)
    command = worker_command(root,source,*parts)
    env = {**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
           'NUMEXPR_NUM_THREADS':'1','PYTHONHASHSEED':'0','PYTHONDONTWRITEBYTECODE':'1',
           'CUDA_VISIBLE_DEVICES':'','MPLCONFIGDIR':str(root/'cache/matplotlib'),
           'SEGMENT_NATIVE_CACHE':str(root/'cache/native')}
    start = time.monotonic()
    with (attempt/(tag+'.log')).open('w') as log:
        process = subprocess.Popen(command,env=env,cwd=source,stdout=log,stderr=subprocess.STDOUT)
        write(attempt/(tag+'.json'),dict(started=stamp(),pid=process.pid,command=command))
        result = process.wait()
    write(attempt/(tag+'.exit.json'),dict(at=stamp(),seconds=time.monotonic()-start,exit_code=result))
    if result:
        raise RuntimeError(f'{tag} exited {result}; see {attempt/(tag+".log")}')


def parallel_jobs(root, attempt, source, jobs, cap, phase):
    failures = []
    with ThreadPoolExecutor(max_workers=cap) as pool:
        tasks = {pool.submit(invoke,root,attempt,source,job):job for job in jobs}
        finished = 0
        for future in as_completed(tasks):
            finished += 1
            try:
                future.result()
            except Exception as exc:
                failures.append(str(exc))
            write(root/'status.json',dict(status='running',phase=phase,at=stamp(),
                jobs_returned=finished,total_jobs=len(jobs),failures=failures))
    if failures:
        raise RuntimeError('\n'.join(failures))


def checked_inputs(root):
    cfg = read(root/'config.json')
    protocol = read(root/'protocol.json')
    for path,key in [('config.json','config_sha256'),('plan.md','plan_sha256'),('raw_inputs.json','input_manifest_sha256')]:
        if sha(root/path)!=protocol[key]:
            raise ValueError(f'Registered {path} changed')
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['register','prepare','preflight','execute','search','report','status','worker'])
    parser.add_argument('--config',type=Path)
    parser.add_argument('--root',type=Path)
    parser.add_argument('args',nargs='*')
    cmd = parser.parse_intermixed_args(argv)
    cfg = read(cmd.config or CONFIG)
    if cfg.get('study_kind') == 'trajectory_audit' or (cmd.root and ((cmd.root/'active_request.json').exists()
            or (cmd.root/'config.json').exists() and read(cmd.root/'config.json').get('study_kind')=='trajectory_audit')):
        from impls.experiments.trajectory_audit.stages import main as trajectory_main
        return trajectory_main(cmd.stage,cmd.root,cfg,parts=cmd.args)
    root = (cmd.root or REPO/cfg['run_root']).resolve()
    if cmd.stage in ('preflight','execute'):
        raise ValueError('These stages require a registered trajectory_audit configuration')
    if cmd.stage=='register':
        register(root,cfg)
    elif cmd.stage=='status':
        print((root/'status.json').read_text(),end='')
    elif cmd.stage=='worker':
        worker(root,*cmd.args)
    else:
        with study_lock(root):
            try:
                run_stage(root,cmd.stage)
            except BaseException as exc:
                write(root/'status.json',dict(status='interrupted',phase=cmd.stage,at=stamp(),error=str(exc)))
                raise
    return 0


def freeze_queries(root, cfg):
    import numpy as np

    inputs = read(root/'raw_inputs.json')
    prepared = {}
    for body_number,body in enumerate(cfg['bodies']):
        path = root/'inputs'/body
        if read(path/'summary.json')['raw_sha256']!=inputs[body]['sha256']:
            raise ValueError(f'Prepared data does not come from registered {body} archive')
        files = {p.name:sha(p) for p in sorted(path.iterdir()) if p.is_file()}
        with np.load(path/'queries.npz',allow_pickle=False) as archive:
            q = dict(archive)
        starts = np.load(path/'starts.npy',allow_pickle=False)
        ends = np.load(path/'ends.npy',allow_pickle=False)
        length = ends-starts
        panel = np.flatnonzero(length>=100)
        if len(np.unique(q['query_id']))!=len(q['h']) or len(np.unique(np.c_[q['row'],q['h']],axis=0))!=len(q['h']):
            raise ValueError(f'Duplicate query for {body}')
        if not np.array_equal(q['row'],starts[q['episode']]+q['start']) or np.any(
                (q['row']<starts[q['episode']])|(q['row']+q['h']>ends[q['episode']])):
            raise ValueError(f'Illegal query for {body}')
        for block,(low,high) in enumerate(cfg['blocks'],1):
            rng = np.random.default_rng(np.random.SeedSequence([cfg['seed'],body_number,block,0]))
            ids = rng.permutation(panel)
            horizons = np.resize(rng.permutation(np.arange(low,high+1)),len(ids))
            permutation = np.argsort(q['episode'][q['block']==block],kind='stable')
            actual = np.flatnonzero(q['block']==block)[permutation]
            expected = []
            for episode,h in zip(ids,horizons,strict=True):
                draw = np.random.default_rng(np.random.SeedSequence([cfg['seed'],body_number,block,1,int(episode)]))
                available = int(length[episode]-h+1)
                expected.extend((int(episode),int(h),int(start)) for start in draw.choice(available,min(2,available),replace=False))
            actual = zip(q['episode'][actual],q['h'][actual],q['start'][actual],strict=True)
            if sorted(actual)!=sorted(expected):
                raise ValueError(f'Query draw does not replicate the protocol for {body} block {block}')
        audits = {}
        for h in cfg['audit_horizons']:
            local = np.flatnonzero(q['h']==h)
            random = np.random.default_rng(np.random.SeedSequence([cfg['seed'],body_number,98,h]))
            index = int(random.integers(len(local)))
            row = int(local[index])
            audits[str(h)] = dict(local_index=index,query_id=int(q['query_id'][row]),row=int(q['row'][row]),
                                   episode=int(q['episode'][row]),start=int(q['start'][row]))
        prepared[body] = dict(raw_sha256=inputs[body]['sha256'],input_files=files,query_count=len(q['h']),
                              eligible_query_episodes=len(panel),audits=audits)
    write(root/'query_manifest.json',dict(registered_at=stamp(),prepared=prepared,
          audit_rng='SeedSequence([seed, body, 98, h]) in exact-h query order'))


def checked_prepared(root, cfg):
    if not (root/'query_manifest.json').is_file():
        raise ValueError('Run preparation to freeze the query allocation')
    manifest = read(root/'query_manifest.json')['prepared']
    for body in cfg['bodies']:
        for name,digest in manifest[body]['input_files'].items():
            if sha(root/'inputs'/body/name)!=digest:
                raise ValueError(f'Prepared {body} input changed: {name}')
    return manifest


def engine_digest():
    folder = REPO/'impls/graphs/recurrence'
    return {p.name:sha(p) for p in sorted(folder.glob('segment_*.?*')) if p.is_file()}


def check_counts(result, arrays, rows, h, audit_indices):
    import numpy as np

    pos,_,start,end = arrays
    owner = np.searchsorted(start,rows,side='right')-1
    donor_windows = int(result['total_windows']) - (end[owner]-start[owner]-h+1)
    donor_episodes = int(result['eligible_episodes'])-1
    n,m = result['N'],result['M']
    for value in (n,m):
        if value.shape!=(len(rows),3,3) or (value<0).any() or (np.diff(value,axis=1)<0).any() or (np.diff(value,axis=2)<0).any():
            raise ValueError('Counts must be nonnegative and nested in tolerance and source')
    entry = result['entry_M']
    if ((n>m) | ((n==0)!=(m==0))).any() or (n[:,:,2]>n[:,:,0]+1).any() or (n[:,:,0]>donor_episodes).any():
        raise ValueError('Incorrect deduplication or foreign trajectory denominator')
    if (m[:,:,0]>entry).any() or (entry>donor_windows[:,None]).any() or (np.diff(entry,axis=1)<0).any():
        raise ValueError('Incorrect entrance-only denominator')
    for field,expected in [('stage_N',n),('stage_M',m)]:
        val = result[field]
        if (val[:,:,2]!=expected[:,:,0]).any() or (np.diff(val,axis=2)>0).any():
            raise ValueError('Joint count does not agree with staged counts')
    witness = result['witness']
    if not np.array_equal(witness>=0,m>0):
        raise ValueError('Witness ledger does not cover positive counts')
    q,_,mode = np.where(witness>=0)
    donor = witness[witness>=0]
    ep = np.searchsorted(start,donor,side='right')-1
    same = ep==owner[q]
    if ((donor==rows[q]) | (donor+h>end[ep]) | ((mode==0)&same) |
        ((mode==1)&same&(np.abs(donor-rows[q])<h))).any():
        raise ValueError('Witness is outside the legal horizon or source condition')
    remote = result['distant_witness']
    if not np.array_equal(remote>=0,result['distant']):
        raise ValueError('Cross-position witness count differs')
    q,_ = np.where(remote>=0)
    donor = remote[remote>=0]
    ep = np.searchsorted(start,donor,side='right')-1
    if (ep==owner[q]).any() or (donor+h>end[ep]).any() or (
            np.linalg.norm(pos[donor,:2].astype(float)-pos[rows[q],:2],axis=1)<4.).any():
        raise ValueError('Cross-position witness has incorrect provenance')
    if (not bool(result['audit_passed']) or not np.array_equal(result['audit_indices'],audit_indices)
        or not np.array_equal(result['audit_query_rows'],rows[np.asarray(audit_indices,dtype=int)])):
        raise ValueError('Independent audit does not cover its registered query')


def search_shard(root, body, horizons):
    import numpy as np

    from impls.graphs.recurrence.recurrence import search_h

    path = root/'inputs'/body
    target = root/'counts'/body
    target.mkdir(parents=True,exist_ok=True)
    query_sha = sha(root/'query_manifest.json')
    prep = read(root/'query_manifest.json')['prepared'][body]
    native = engine_digest()
    arrays = [np.load(path/f'{name}.npy',mmap_mode='r',allow_pickle=False)
              for name in ('qpos','qvel','starts','ends')]
    lengths = arrays[3]-arrays[2]
    with np.load(path/'queries.npz',allow_pickle=False) as z:
        queries = dict(z)
    for h in horizons:
        at = time.monotonic()
        dest = target/f'h_{h:03d}.npz'
        receipt = dest.with_suffix('.json')
        if receipt.exists():
            previous = read(receipt)
            if (previous['query_manifest_sha256'],previous['engine_source'],previous['counts_sha256']) != (
                    query_sha,native,sha(dest)):
                raise ValueError(f'Completed output differs from registration: {dest}')
            continue
        selected = queries['h']==h
        rows = queries['row'][selected]
        audit = prep['audits'].get(str(h))
        indices = (audit['local_index'],) if audit is not None else ()
        result = search_h(body,*arrays,h,rows,audit_indices=indices)
        expected = int(np.maximum(0,lengths-h+1).sum())
        eligible = int(np.count_nonzero(lengths>=h))
        if int(result['total_windows'])!=expected or int(result['eligible_episodes'])!=eligible:
            raise ValueError(f'Wrong exhaustive donor count {body} h={h}')
        if int(np.sum(result['hist_count']))!=expected:
            raise ValueError('Displacement grid lost a legal donor')
        check_counts(result,arrays,rows,h,indices)
        tmp = dest.with_suffix('.tmp.npz')
        if int(result['h'])!=h or not np.array_equal(result['query_rows'],rows):
            raise ValueError('Engine returned a different set of queries')
        np.savez_compressed(tmp,**result,query_id=queries['query_id'][selected])
        tmp.replace(dest)
        write(receipt,dict(body=body,h=h,queries=len(rows),total_windows=expected,eligible_episodes=eligible,
            query_manifest_sha256=query_sha,engine_source=native,counts_sha256=sha(dest),
            brute_force_query=audit,brute_force_passed=audit is not None,seconds=time.monotonic()-at,at=stamp()))
        print(f'{body} h={h} queries={len(rows)} donor_windows={expected} seconds={time.monotonic()-at:.2f}',flush=True)


def run_stage(root, phase):
    cfg = checked_inputs(root)
    attempt,source = freeze(root,phase)
    write(root/'status.json',dict(status='running',phase=phase,at=stamp(),attempt=str(attempt)))
    if phase=='prepare':
        parallel_jobs(root,attempt,source,[('prepare',body) for body in cfg['bodies']],3,'prepare')
        freeze_queries(root,cfg)
    elif phase=='search':
        checked_prepared(root,cfg)
        invoke(root,attempt,source,('hand-cases',))
        audits = cfg['audit_horizons']
        audit_jobs = [('search',body,*map(str,audits[i::2])) for i in range(2) for body in cfg['bodies']]
        parallel_jobs(root,attempt,source,audit_jobs,len(audit_jobs),'brute-force audit')
        rest = [h for h in range(1,101) if h not in audits]
        # Limit Humanoid resident memory independently of the scheduler's CPU cap.
        per_body = cfg['workers_per_body']
        partitions = {'point':per_body,'ant':per_body,'humanoid':min(2,per_body)}
        jobs = [('search',body,*map(str,rest[i::partitions[body]]))
                for i in range(max(partitions.values())) for body in cfg['bodies'] if i<partitions[body]]
        parallel_jobs(root,attempt,source,jobs,cfg['workers'],'full search')
        receipts = [read(root/'counts'/body/f'h_{h:03d}.json') for body in cfg['bodies'] for h in range(1,101)]
        write(root/'audit.json',dict(hand_cases=read(root/'hand_cases.json'),
              brute_force=[r for r in receipts if r['brute_force_passed']],
              completed_body_h=len(receipts),integer_monotonicity_passed=True,query_manifest_sha256=sha(root/'query_manifest.json')))
    elif phase=='report':
        audit = read(root/'audit.json')
        if audit['completed_body_h']!=300 or len(audit['brute_force'])!=3*len(cfg['audit_horizons']):
            raise ValueError('Incomplete search or independent audit')
        for body,raw in read(root/'raw_inputs.json').items():
            if sha(raw['path'])!=raw['sha256']:
                raise ValueError(f'Raw {body} file changed during the study')
        invoke(root,attempt,source,('report',))
        if not (root/'FINDINGS.md').is_file():
            raise ValueError('Expected a Findings report')
    write(attempt/'complete.json',dict(at=stamp(),phase=phase))
    write(root/'status.json',dict(status='completed' if phase=='report' else 'stage_completed',phase=phase,at=stamp(),
                                 attempt=str(attempt)))


def worker(root, stage, *parts):
    if stage=='prepare':
        from impls.graphs.recurrence.recurrence_inputs import prepare
        return prepare(root,*parts)
    if stage=='hand-cases':
        from impls.graphs.recurrence.recurrence import hand_cases
        return write(root/'hand_cases.json',hand_cases())
    if stage=='search':
        return search_shard(root,parts[0],map(int,parts[1:]))
    if stage=='report':
        from impls.evaluation.recurrence.report import report
        return report(root)
    raise ValueError(f'Unknown worker stage: {stage}')
