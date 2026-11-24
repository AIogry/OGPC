"""Bounded, restartable worker queue for the two-body Navigate protocol."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from impls.experiments.stitch_action_runner import dispatcher_lock
from impls.utils.baseline_support import read, sha, stamp, write

REPO = Path(__file__).resolve().parents[2]


def snapshot(root):
    """Freeze worker dependencies, including uncommitted changes in the checkout."""
    dest = root/'source'
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=root, prefix='.snapshot-') as tmp:
            staging = Path(tmp)/'source'
            for folder in ('impls','scripts','vendor','configs','ogbench'):
                shutil.copytree(REPO/folder, staging/folder,
                                ignore=shutil.ignore_patterns('exp','__pycache__','*.pyc'))
            files = {str(p.relative_to(staging)):sha(p) for p in sorted(staging.rglob('*')) if p.is_file()}
            write(staging/'manifest.json',files)
            staging.rename(dest)
    files = read(dest/'manifest.json')
    for name,digest in files.items():
        if sha(dest/name)!=digest:
            raise ValueError(f'Frozen source changed: {name}')
    return dest


def worker(root,stage,*args):
    kind = read(root/'config.json').get('study_kind')
    if kind=='distillation_mechanisms':
        from impls.experiments.distillation_mechanisms import worker as mechanisms_worker
        return mechanisms_worker(root,stage,*args)
    if kind=='action_student_continuation':
        from impls.experiments.action_continuation import worker as continuation_worker
        return continuation_worker(root,stage,*args)
    if stage=='prepare':
        from impls.utils.point_ant_routes import prepare
        prepare(root,*args)
    elif stage=='allocate':
        from impls.evaluation.point_ant_episodes import allocate
        allocate(root)
    elif stage=='report':
        from impls.evaluation.point_ant import report
        report(root)
    elif stage=='evaluate':
        from impls.evaluation.point_ant import evaluate
        body,method,seed,condition=args
        evaluate(root,body,method,int(seed),condition)
    else:
        from impls.utils import point_ant_students as students
        body,method,seed=args
        operation={'preflight':students.preflight,'label':students.label,'train':students.train}[stage]
        operation(root,body,method,int(seed))


@dataclass(frozen=True)
class Job:
    args: tuple
    requires: tuple = ()

    @property
    def name(self):
        return '__'.join(self.args)


def jobs(cfg,seeds):
    plan=[]
    preflights=[]
    evaluations=[]
    for seed in seeds:
        for method in cfg['methods']:
            for body in cfg['bodies']:
                key=(body,method,str(seed))
                probe=Job(('preflight',*key))
                preflights.append(probe)
                reuse=body=='point' and method in ('gcivl','coghp')
                train=None
                if not reuse:
                    label=Job(('label',*key),(probe.name,))
                    train=Job(('train',*key),(label.name,))
                    plan.extend((label,train))
                conditions=cfg['conditions']+(['EXACT_G2'] if body=='ant' and seed==0 else [])
                for arm in conditions:
                    deps=(train.name,) if train and arm=='ACTION_G4' else ()
                    evaluations.append((('evaluate',*key,arm),deps))
    gates=tuple(j.name for j in preflights)
    return [*preflights,*plan,*(Job(a,dep+gates) for a,dep in evaluations)]


def invoke(root,source,job,slot,cores,cfg):
    folder=root/'workers'/job.name
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (folder/'completed.json').exists():
            run_process(root,source,job,slot,cores,cfg,folder)


def run_process(root,source,job,slot,cores,cfg,folder):
    attempts=sorted(folder.glob('attempt_*'))
    attempt=folder/f'attempt_{len(attempts):03d}'
    attempt.mkdir()
    use_gpu=job.args[0] in cfg.get('gpu_stages',('train',))
    workflow = cfg.get('worker_command','point-ant-action')
    arguments = ['--job',json.dumps(job.args)] if workflow=='baseline-study' else list(job.args)
    cmd=[sys.executable,'-B','-u',str(source/'scripts/ogpc.py'),workflow,
         'worker','--root',str(root),*arguments]
    env=dict(os.environ,OGPC_ROOT=str(source),PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
             XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_FLAGS='--xla_gpu_deterministic_ops',
             JAX_PLATFORMS='cuda' if use_gpu else 'cpu',CUDA_DEVICE_ORDER='PCI_BUS_ID',
             CUDA_VISIBLE_DEVICES=cfg['gpu_uuid'] if use_gpu else '',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',
             MPLCONFIGDIR=str(root/'cache/matplotlib'),PYTHONHASHSEED='0')
    command=['taskset','-c',','.join(map(str,cores)),*cmd]
    start=time.monotonic()
    with (attempt/'stdout.log').open('w') as log:
        process=subprocess.Popen(command,env=env,cwd=source,stdout=log,stderr=subprocess.STDOUT)
        info=dict(started=stamp(),pid=process.pid,command=command,affinity=cores,slot=slot,
                  accelerator=env['CUDA_VISIBLE_DEVICES'],jax_platform=env['JAX_PLATFORMS'],
                  parent_attempt=attempts[-1].name if attempts else None)
        write(attempt/'invocation.json',info)
        result=process.wait()
    info.update(finished=stamp(),seconds=time.monotonic()-start,exit_code=result)
    write(attempt/'exit.json',info)
    if result:
        raise RuntimeError(f'{job.name} exited {result}. See {attempt}/stdout.log')
    write(folder/'completed.json',dict(at=stamp(),attempt=attempt.name))


def run_wave(root,source,plan,cfg,name):
    n=cfg['cpu_workers']
    cpus=sorted(os.sched_getaffinity(0))
    g=cfg.get('gpu_workers',1)
    gpu_stages=cfg.get('gpu_stages',('train',))
    if 'cpu_core_offset' in cfg:
        def spread(offset, width):
            return [cpus[i%len(cpus)] for i in range(offset,offset+min(width,len(cpus)))]
        c=cfg['cpu_cores_per_worker']
        a=cfg.get('gpu_cores_per_worker',c)
        slots=[spread(cfg['cpu_core_offset']+i*c,c) for i in range(n)]+[spread(i*a,a) for i in range(g)]
    else:
        slots=[cpus[i::n+g][:cfg['cpu_cores_per_worker']] or cpus[:1] for i in range(n+g)]
    done={j.name for j in plan if (root/'workers'/j.name/'completed.json').exists()}
    active={}
    failures={}
    with ThreadPoolExecutor(n+g) as pool:
        while len(done)+len(failures)<len(plan):
            free=set(range(n+g))-{v[1] for v in active.values()}
            busy={v[0].name for v in active.values()}
            for job in plan:
                if job.name in done or job.name in failures or job.name in busy:
                    continue
                if not all(dep in done for dep in job.requires):
                    continue
                heavy = cfg.get('exclusive_gpu_body')
                if (heavy and job.args[0] in gpu_stages and job.args[1]==heavy
                        and any(r.args[0] in gpu_stages and r.args[1]==heavy for r,_ in active.values())):
                    continue
                options=free & (set(range(n,n+g)) if job.args[0] in gpu_stages else set(range(n)))
                if not options:
                    continue
                slot=min(options)
                free.remove(slot)
                future=pool.submit(invoke,root,source,job,slot,slots[slot],cfg)
                active[future]=(job,slot)
            write(root/cfg.get('status_file','status.json'),dict(status='running',pid=os.getpid(),at=stamp(),wave=name,
                completed=len(done),wave_jobs=len(plan),active=[v[0].name for v in active.values()],failures=failures))
            if not active:
                break
            finished,_=wait(active,return_when=FIRST_COMPLETED)
            for future in finished:
                job,_=active.pop(future)
                try:
                    future.result()
                except Exception as exc:
                    failures[job.name]=str(exc)
                else:
                    done.add(job.name)
    if failures or len(done)!=len(plan):
        raise RuntimeError(f'{name}: {len(done)}/{len(plan)} completed; {failures}')


def dispatch(root, *, phase=None):
    from impls.experiments.point_ant_action import benchmark
    cfg=read(root/'config.json')
    protocol=read(root/'protocol.json')
    for filename,field in [('config.json','config_sha256'),('inventory.json','inventory_sha256'),('plan.md','plan_sha256')]:
        if sha(root/filename)!=protocol[field]:
            raise ValueError(f'Registered {filename} changed')
    with dispatcher_lock(root):
        try:
            if cfg.get('study_kind')=='distillation_mechanisms':
                from impls.experiments.distillation_mechanisms import dispatch as mechanisms_dispatch
                return mechanisms_dispatch(root,cfg,phase)
            if phase:
                raise ValueError('Phase selection requires a distillation-mechanisms run')
            if cfg.get('study_kind')=='action_student_continuation':
                from impls.experiments.action_continuation import dispatch as continuation_dispatch
                source = snapshot(root)
                revision = root/'active_source.json'
                if revision.exists():
                    change = read(revision)
                    revised_root = (root/change['directory']).resolve()
                    if not revised_root.is_relative_to(root/'revisions') or not (revised_root/'source').is_dir():
                        raise ValueError('Expected an existing registered revision')
                    revised = snapshot(revised_root)
                    if (sha(revised/'manifest.json') != change['manifest_sha256'] or
                        sha(source/'manifest.json') != change['original_manifest_sha256']):
                        raise ValueError('Source revision identity differs from registration')
                    source = revised
                return continuation_dispatch(root,source,cfg)
            if not (root/'preflight/throughput.json').exists():
                benchmark(root)
            source=snapshot(root)
            route_manifest = root/'inputs/route_source.json'
            if route_manifest.exists():
                for rel,digest in read(route_manifest)['sources'].items():
                    if sha(source/rel)!=digest:
                        raise ValueError(f'Prepared route source differs: {rel}')
            early_manifest = root/'preflight/source_manifest.json'
            if early_manifest.exists():
                for rel,digest in read(early_manifest).items():
                    if rel.startswith(('vendor/', 'impls/utils/', 'impls/networks/', 'configs/')) or rel=='impls/evaluation/stitch_action.py':
                        if sha(source/rel)!=digest:
                            raise ValueError(f'Early teacher/label worker source differs: {rel}')
            run_wave(root,source,[Job(('prepare',body)) for body in cfg['bodies']]+[Job(('allocate',))],cfg,'inputs')
            write(root/'dispatch.json',dict(started=stamp(),pid=os.getpid(),python=sys.executable,
                cpu_workers=cfg['cpu_workers'],gpu=cfg['gpu_uuid'],gpu_workers=1,
                allocation_sha256=sha(root/'episode_allocation.json'),source_manifest_sha256=sha(source/'manifest.json'),
                throughput=read(root/'preflight/throughput.json')))
            for group in protocol['rounds']:
                run_wave(root,source,jobs(cfg,group),cfg,'seeds '+','.join(map(str,group)))
            run_wave(root,source,[Job(('report',))],cfg,'report')
            write(root/'status.json',dict(status='completed',at=stamp(),report='FINDINGS.md'))
        except BaseException as exc:
            write(root/'status.json',dict(status='interrupted',at=stamp(),pid=os.getpid(),error=str(exc)))
            raise
