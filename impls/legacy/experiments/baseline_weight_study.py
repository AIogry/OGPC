"""One CPU worker for a read-only hierarchical AWR audit."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from impls.runtime.artifacts import worker_source, worker_pythonpath, verify_study_sources
from impls.runtime.artifacts import read,write,status,sha,stamp

PROJECT = Path(__file__).resolve().parents[3]
FILES = ['scripts/legacy/navigation/navigation.py','impls/legacy/experiments/baseline_weight_study.py',
         'impls/legacy/evaluation/baseline_weight_audit.py','impls/legacy/agents/baseline_actor_weights.py',
         'impls/legacy/agents/baseline_actor_value.py','impls/legacy/utils/baseline_actor_value_training.py',
         'impls/runtime/sources.py', 'impls/runtime/artifacts.py','impls/legacy/utils/baseline_training.py']


def identity(pid):
    fields = (Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
    return {'pid':pid,'start_ticks':int(fields[19])}


def prepare(root, output, batches=16, gradient_batches=2):
    output.mkdir(parents=True,exist_ok=False)
    for rel in FILES:
        dst=output/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(PROJECT/rel,dst)
    write(output/'source_manifest.json',{p.relative_to(output/'source').as_posix():sha(p) for p in (output/'source').rglob('*') if p.is_file()})
    models=read(root/'inventory.json')['selected']
    selected=[r for r in models if r['seed']==0 and r['method'] in ('hiql','coghp','ota')]
    write(output/'protocol.json',{'registered_at':stamp(),'root':str(root),'batches':batches,
        'gradient_batches':gradient_batches,'jobs':[r['id'] for r in selected],
        'purpose':'Separate changes in sample weighting from changes in per-head weight mean, before interpreting unit-weight training collapse.',
        'prior_observation':'Round5 seed0 Point: HIQL and CoGHP actor_unweighted reached0% in50 pilot episodes; native/frozen-value actor controls remain nonzero. This audit is selected after that observation.',
        'data':'Original offline validation records; unchanged native sampler, no simulator rollouts or task-success labels.',
        'modes':['native','unit','normalized','matched_mean'],'training_updates_committed':0,
        'resources':'One CPU worker at a time,2 CPU cores; CUDA_VISIBLE_DEVICES empty, JAX_PLATFORMS cpu. EGL may initialize on physicalGPU1 solely to reconstruct native environment metadata, then close.',
        'interpretation':'A gradient difference is not a demonstrated task improvement. Matched_mean fixes weight means, not gradient norms. Native loss and actor gradient parity required for each model.'})
    status(output,'prepared',jobs=len(selected))


def execute(output):
    cfg=read(output/'protocol.json')
    verify_study_sources(output)
    (output/'logs').mkdir(exist_ok=True);done=[];failed=[]
    available=sorted(os.sched_getaffinity(0));affinity=available[2::6][:2] or available[:1]
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID='1',
        PYTHONPATH=worker_pythonpath())
    for job in cfg['jobs']:
        out=output/'jobs'/job
        if out.exists():raise FileExistsError('Use a new audited execution directory: '+str(out))
        command=['taskset','-c',','.join(map(str,affinity)),sys.executable,'-u',str(worker_source()/'scripts/legacy/navigation/navigation.py'),
            'audit-actor-weights','worker','--root',cfg['root'],'--job',job,'--output',str(out),
            '--batches',str(cfg['batches']),'--gradient-batches',str(cfg['gradient_batches'])]
        with (output/'logs'/f'{job}.log').open('xb') as stream:
            child=subprocess.Popen(command,env=env,cwd=worker_source(),stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            write(output/'launcher.json',{'status':'running','updated_at':stamp(),'launcher':identity(os.getpid()),
                'live':{**identity(child.pid),'job':job},'completed':done,'failed':failed})
            code=child.wait()
        if code or not (out/'status.json').exists() or read(out/'status.json')['status']!='completed':failed.append(job)
        else:done.append(job)
    final='completed_with_failures' if failed else 'completed'
    write(output/'launcher.json',{'status':final,'updated_at':stamp(),'live':None,'completed':done,'failed':failed})
    status(output,final,completed=len(done),failed=failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','execute','worker'])
    parser.add_argument('--root',type=Path)
    parser.add_argument('--job')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--batches',type=int,default=16)
    parser.add_argument('--gradient-batches',type=int,default=2)
    args = parser.parse_args()
    if args.action=='prepare':
        if args.root is None:parser.error('--root required for prepare')
        prepare(args.root,args.output,args.batches,args.gradient_batches);return
    if args.action=='execute':execute(args.output);return
    if args.root is None or args.job is None:parser.error('--root and --job required for worker')
    args.output.mkdir(parents=True,exist_ok=False)
    status(args.output,'running',stage='loading')
    try:
        from impls.legacy.evaluation.baseline_weight_audit import audit
        audit(args.root,args.job,args.output,args.batches,args.gradient_batches)
    except BaseException as e:
        status(args.output,'failed',error=repr(e),traceback=traceback.format_exc());raise


if __name__=='__main__':main()
