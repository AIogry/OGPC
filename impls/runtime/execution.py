"""GPU admission and process identity for bounded, locally managed runs."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess


def process_identity(pid, script, run_root):
    # Field 22; split after comm because Linux process names may contain spaces.
    fields=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
    return {'pid':int(pid),'start_ticks':int(fields[19]),
            'script':str(Path(script).resolve()),'run_root':str(Path(run_root).resolve())}


def valid_process(record):
    try:
        actual=process_identity(record['pid'],record['script'],record['run_root'])
        if actual!=record:return False
        command=(Path('/proc')/str(record['pid'])/'cmdline').read_bytes().split(b'\0')
        command=[part.decode() for part in command if part]
        return (record['script'] in command and '--frozen' in command and
                '--run-root' in command and command[command.index('--run-root')+1]==record['run_root'])
    except (OSError,ValueError,IndexError,KeyError):
        return False


def gpu_inventory(index, allowed_processes=(), min_free_mib=0):
    raw=subprocess.check_output(['nvidia-smi',
        '--query-gpu=index,uuid,name,memory.used,memory.total','--format=csv,noheader,nounits'],text=True)
    selected=None
    for line in raw.strip().splitlines():
        i,uuid,name,used,total=[s.strip() for s in line.split(',')]
        if int(i)==index:
            selected={'physical_index':index,'uuid':uuid,'name':name,
                      'used_mib':int(used),'total_mib':int(total),'free_mib':int(total)-int(used)}
    if selected is None:raise RuntimeError('Requested physical GPU not found.')
    apps=subprocess.check_output(['nvidia-smi',
        '--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader'],text=True)
    live=[]
    for line in apps.splitlines():
        fields=[s.strip() for s in line.split(',')]
        if fields[0]==selected['uuid']:live.append({'pid':int(fields[1]),'description':line})
    allowed={r['pid']:r for r in allowed_processes}
    unknown=[p for p in live if p['pid'] not in allowed or not valid_process(allowed[p['pid']])]
    if unknown or (not live and selected['used_mib']>512):
        raise RuntimeError(f'Refusing unowned GPU occupancy: {selected}, {unknown}')
    if selected['free_mib']<min_free_mib:
        raise RuntimeError(f'Insufficient GPU memory headroom: {selected}, required {min_free_mib} MiB')
    selected['admitted_processes']=live
    return selected


@contextmanager
def gpu_lock(uuid, *, hold_inherited=False):
    """Nonblocking advisory lock shared by the project launchers."""
    path=Path('/tmp')/f'coghp-{uuid}.lock'
    with path.open('a+') as stream:
        try:fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:raise RuntimeError(f'Another CoGHP launcher owns {uuid}') from error
        # Standalone runner preserves this descriptor across exec into its snapshot.
        os.set_inheritable(stream.fileno(),True)
        try:yield stream.fileno()
        finally:
            # Closing the final inherited descriptor releases the lock after its trainer exits.
            if not hold_inherited:
                fcntl.flock(stream.fileno(),fcntl.LOCK_UN)


def training_environment(gpu,source,seed):
    source=Path(source)
    env=os.environ.copy()
    resolved=source/'configs/resolved.json'
    if resolved.is_file():
        env['COGHP_CONFIG']=str(resolved.resolve())
    env.update(CUDA_VISIBLE_DEVICES=gpu['uuid'],CUDA_DEVICE_ORDER='PCI_BUS_ID',
        JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='false',MUJOCO_GL='egl',
        MUJOCO_EGL_DEVICE_ID=str(gpu['physical_index']),PYTHONHASHSEED=str(seed),
        JAX_DEFAULT_MATMUL_PRECISION='highest',CUBLAS_WORKSPACE_CONFIG=':4096:8',
        PYTHONPATH=f'{source}:{source/"impls"}',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    flags=env.get('XLA_FLAGS','')
    if '--xla_gpu_deterministic_ops' not in flags:
        env['XLA_FLAGS']=(flags+' --xla_gpu_deterministic_ops').strip()
    return env
