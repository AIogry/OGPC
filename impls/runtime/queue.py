"""Bounded workers, physical-device assignment and immutable source snapshots."""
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
from impls.runtime.locks import dispatcher_lock
from impls.runtime.artifacts import read, sha, stamp, write
from impls.runtime.execution import gpu_lock
REPO = Path(__file__).resolve().parents[2]

def snapshot(root):
    """Freeze worker dependencies, including uncommitted changes in the checkout."""
    dest = root/'source'
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=root, prefix='.snapshot-') as tmp:
            staging = Path(tmp)/'source'
            for folder in ('impls','scripts','vendor','configs','ogbench','tests'):
                shutil.copytree(REPO/folder, staging/folder,
                                ignore=shutil.ignore_patterns('exp','__pycache__','*.pyc'))
            (staging/'experiment_records').mkdir()
            shutil.copy2(REPO/'experiment_records/graph_source_layout.json', staging/'experiment_records/graph_source_layout.json')
            files = {str(p.relative_to(staging)):sha(p) for p in sorted(staging.rglob('*')) if p.is_file()}
            write(staging/'manifest.json',files)
            staging.rename(dest)
    files = read(dest/'manifest.json')
    for name,digest in files.items():
        if sha(dest/name)!=digest:
            raise ValueError(f'Frozen source changed: {name}')
    return dest


def stage_source(root, name):
    stage = root/'stages'/name
    stage.mkdir(parents=True,exist_ok=True)
    versions = sorted(stage.glob('attempt_*'))
    attempt = stage/f'attempt_{len(versions):03d}'
    attempt.mkdir()
    source = snapshot(attempt)
    write(attempt/'dispatch.json',dict(at=stamp(),source_manifest_sha256=sha(source/'manifest.json'),
                              previous_attempt=versions[-1].name if versions else None,python=sys.executable))
    return source,attempt


@dataclass(frozen=True)
class Job:
    args: tuple
    requires: tuple = ()

    @property
    def name(self):
        return '__'.join(self.args)


def _nvidia_rows(query):
    output = subprocess.check_output(
        ['nvidia-smi', query, '--format=csv,noheader,nounits'], text=True, timeout=5)
    return [[field.strip() for field in line.split(',')] for line in output.splitlines() if line.strip()]


def _gpu_devices():
    return [dict(physical_gpu=int(index),gpu_uuid=uuid,used_mib=int(used),free_mib=int(free))
            for index,uuid,used,free in _nvidia_rows('--query-gpu=index,uuid,memory.used,memory.free')]


def _fixed_gpu_slots(cfg, count):
    if 'gpu_slots' in cfg:
        slots = cfg['gpu_slots']
        devices = {dev['gpu_uuid']:dev['physical_gpu'] for dev in _gpu_devices()}
        if len(slots) != count or len({(s['gpu_uuid'],s['slot']) for s in slots}) != count:
            raise ValueError('GPU slots must have distinct device/slot identities')
        if any(devices.get(s['gpu_uuid']) != s['physical_gpu'] for s in slots):
            raise ValueError('Physical GPU mapping changed')
        fds = cfg.get('_device_lock_fds', {})
        if any(s['gpu_uuid'] not in fds for s in slots):
            raise ValueError('Shared GPU slots require a held device ownership lock')
        return {cfg['cpu_workers']+i:dict(s,device_lock_fd=fds[s['gpu_uuid']]) for i,s in enumerate(slots)}
    if 'gpu_uuids' not in cfg:
        return {}
    uuids = cfg['gpu_uuids']
    if (not isinstance(uuids,list) or not uuids or len(uuids) != count
            or not all(isinstance(uuid,str) and uuid.startswith('GPU-') for uuid in uuids)
            or len(set(uuids)) != count):
        raise ValueError('gpu_uuids must assign a distinct physical GPU UUID to each GPU worker')
    devices = {dev['gpu_uuid']:dev['physical_gpu'] for dev in _gpu_devices()}
    if any(uuid not in devices for uuid in uuids):
        raise ValueError(f'Registered GPU UUIDs not found on this host: {uuids}; found {devices}')
    indices = [devices[uuid] for uuid in uuids]
    if len(set(indices)) != count or cfg.get('physical_gpus',indices) != indices:
        raise ValueError(f'Registered physical GPU indices differ from the host UUID mapping: {devices}')
    return {cfg['cpu_workers']+offset:dict(gpu_uuid=uuid,physical_gpu=devices[uuid])
            for offset,uuid in enumerate(uuids)}


def _gpu_sample():
    compute = []
    for uuid,pid,memory in _nvidia_rows('--query-compute-apps=gpu_uuid,pid,used_memory'):
        pid = int(pid)
        try:
            group = os.getpgid(pid)
        except ProcessLookupError:
            group = None
        compute.append(dict(gpu_uuid=uuid,pid=pid,process_group=group,
                            used_mib=int(memory) if memory.isdecimal() else None))
    memory = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                  if line.startswith('MemAvailable:'))
    return dict(at=stamp(),devices=_gpu_devices(),compute=compute,memory_available_kib=memory)


def _measure_worker(process, attempt):
    samples = []
    peaks = {}
    seen = set()
    while process.poll() is None:
        try:
            sample = _gpu_sample()
            for client in sample['compute']:
                if client['process_group'] != process.pid:
                    continue
                pid, used = client['pid'], client['used_mib']
                seen.add((client['gpu_uuid'],pid))
                if used is not None:
                    peaks[pid] = max(peaks.get(pid,0),used)
        except (OSError,ValueError,subprocess.SubprocessError) as error:
            sample = dict(at=stamp(),error=str(error))
        samples.append(sample)
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            continue
    telemetry = attempt/'gpu_telemetry.json'
    write(telemetry,samples)
    return dict(gpu_telemetry_file=telemetry.name,gpu_telemetry_sha256=sha(telemetry),gpu_telemetry_samples=len(samples),
                trainer_gpu_pids=sorted({pid for _,pid in seen}),peak_gpu_mib_by_pid=peaks,
                observed_gpu_uuids=sorted({uuid for uuid,_ in seen}))


def invoke(root,source,job,slot,cores,cfg,gpu=None):
    folder=root/'workers'/job.name
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if _completed(root,job,cfg):
            return
        if gpu is None:
            run_process(root,source,job,slot,cores,cfg,folder)
        elif 'device_lock_fd' in gpu:
            run_process(root,source,job,slot,cores,cfg,folder,gpu=gpu,gpu_fd=gpu['device_lock_fd'])
        else:
            with gpu_lock(gpu['gpu_uuid'],hold_inherited=True) as gpu_fd:
                run_process(root,source,job,slot,cores,cfg,folder,gpu=gpu,gpu_fd=gpu_fd)


def run_process(root,source,job,slot,cores,cfg,folder,*,gpu=None,gpu_fd=None):
    attempts=sorted(folder.glob('attempt_*'))
    attempt=folder/f'attempt_{len(attempts):03d}'
    attempt.mkdir()
    use_gpu=job.args[0] in cfg.get('gpu_stages',('train',))
    cmd = worker_invocation(root, source, job, cfg)
    accelerator = (gpu['gpu_uuid'] if gpu else cfg['gpu_uuid']) if use_gpu else ''
    env=dict(os.environ,OGPC_ROOT=str(source),PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
             XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_FLAGS='--xla_gpu_deterministic_ops',
             JAX_PLATFORMS='cuda' if use_gpu else 'cpu',CUDA_DEVICE_ORDER='PCI_BUS_ID',
             CUDA_VISIBLE_DEVICES=accelerator,MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',
             MPLCONFIGDIR=str(root/'cache/matplotlib'),PYTHONHASHSEED='0')
    launch_options = {}
    if gpu is not None:
        env.update(OGPC_GPU_LOCK_FD=str(gpu_fd),OGPC_GPU_PHYSICAL_INDEX=str(gpu['physical_gpu']))
        launch_options.update(pass_fds=(gpu_fd,),start_new_session=True)
    command=['taskset','-c',','.join(map(str,cores)),*cmd]
    start=time.monotonic()
    with (attempt/'stdout.log').open('w') as log:
        process=subprocess.Popen(command,env=env,cwd=source,stdout=log,stderr=subprocess.STDOUT,**launch_options)
        info=dict(started=stamp(),pid=process.pid,command=command,affinity=cores,slot=slot,
                  accelerator=env['CUDA_VISIBLE_DEVICES'],jax_platform=env['JAX_PLATFORMS'],
                  parent_attempt=attempts[-1].name if attempts else None)
        if gpu is not None:
            info.update(gpu)
            info['process_group'] = process.pid
        write(attempt/'invocation.json',info)
        if gpu is not None:
            info.update(_measure_worker(process,attempt))
        result=process.wait()
    info.update(finished=stamp(),seconds=time.monotonic()-start,exit_code=result)
    write(attempt/'exit.json',info)
    if result:
        raise RuntimeError(f'{job.name} exited {result}. See {attempt}/stdout.log')
    if gpu is not None and set(info['observed_gpu_uuids']) - {accelerator}:
        raise RuntimeError(f'{job.name} reached an unexpected GPU: {info["observed_gpu_uuids"]}')
    files = {}
    if cfg.get('schema_version') == 2:
        receipt = root/'task_results'/(job.name+'.json')
        files = {str(receipt):sha(receipt),**read(receipt)['files']}
        if any(sha(path) != expected for path,expected in files.items()):
            raise ValueError(f'Worker receipt does not match its artifacts: {job.name}')
    write(folder/'completed.json',dict(at=stamp(),attempt=attempt.name,files=files))


def worker_invocation(root, source, job, cfg):
    workflow = cfg.get('worker_command', 'point-ant-action')
    command = [workflow]
    arguments = list(job.args)
    if workflow in ('study', 'baseline-study'):
        if (source / 'impls/experiments/study.py').is_file():
            from impls.experiments.study import study_type
            command = ['study', study_type(cfg)]
        else:
            # Use the CLI implemented by the byte-verified frozen source.
            command = ['baseline-study']
        arguments = ['--job', json.dumps(job.args)]
    return [sys.executable, '-B', '-u', str(source / 'scripts/ogpc.py'),
            *command, 'worker', '--root', str(root), *arguments]


def _completed(root, job, cfg):
    path = root/'workers'/job.name/'completed.json'
    if not path.exists():
        return False
    if cfg.get('schema_version') != 2:
        return True
    try:
        files = read(path)['files']
        return bool(files) and all(sha(name)==expected for name,expected in files.items())
    except (OSError,ValueError,KeyError):
        return False


def run_wave(root,source,plan,cfg,name):
    n=cfg['cpu_workers']
    cpus=sorted(os.sched_getaffinity(0))
    g=cfg.get('gpu_workers',1)
    fixed_gpus=_fixed_gpu_slots(cfg,g)
    gpu_stages=cfg.get('gpu_stages',('train',))
    if 'cpu_core_offset' in cfg:
        def spread(offset, width):
            return [cpus[i%len(cpus)] for i in range(offset,offset+min(width,len(cpus)))]
        c=cfg['cpu_cores_per_worker']
        a=cfg.get('gpu_cores_per_worker',c)
        slots=[spread(cfg['cpu_core_offset']+i*c,c) for i in range(n)]+[spread(i*a,a) for i in range(g)]
    else:
        slots=[cpus[i::n+g][:cfg['cpu_cores_per_worker']] or cpus[:1] for i in range(n+g)]
    done={j.name for j in plan if _completed(root,j,cfg)}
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
                future=pool.submit(invoke,root,source,job,slot,slots[slot],cfg,fixed_gpus.get(slot))
                active[future]=(job,slot)
            status = dict(status='running',pid=os.getpid(),at=stamp(),wave=name,completed=len(done),
                          wave_jobs=len(plan),active=[v[0].name for v in active.values()],failures=failures)
            if fixed_gpus:
                status['active_devices'] = {job.name:fixed_gpus[slot] for job,slot in active.values() if slot in fixed_gpus}
            write(root/cfg.get('status_file','status.json'),status)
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
