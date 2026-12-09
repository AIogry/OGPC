"""Register and execute bounded CPU replay audits of completed study conditions."""
import argparse
from collections import defaultdict
from pathlib import Path
import os
import shutil
import subprocess
import sys
import traceback
from impls.runtime.artifacts import worker_source, worker_pythonpath, verify_study_sources
from impls.runtime.artifacts import read,write,sha,stamp,status

PROJECT=Path(__file__).resolve().parents[3]
FILES=['scripts/legacy/navigation/navigation.py','impls/legacy/experiments/baseline_replay_study.py',
       'impls/legacy/evaluation/baseline_replay_audit.py','impls/runtime/sources.py', 'impls/runtime/artifacts.py']


def identity(pid):
    fields=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
    return {'pid':pid,'start_ticks':int(fields[19])}


def prepare(root, output, environment, split):
    output.mkdir(parents=True,exist_ok=False)
    models={r['id']:r for r in read(root/'inventory.json')['selected']};groups=defaultdict(list)
    for j in read(root/'jobs.json'):
        if j['kind']!='eval' or j.get('evaluation_split')!=split or models[j['job']]['env']!=environment:continue
        if j.get('checkpoint_step') not in (None,50000):continue
        if j.get('planner_job') or j['condition'] not in ('native',) and not j.get('trained_job'):continue
        folder=root/'jobs'/j['id']
        if not(folder/'status.json').exists() or read(folder/'status.json')['status']!='completed':
            raise RuntimeError('Requested cohort has unfinished evaluations: '+j['id'])
        rows=read(folder/'records.json');chosen=[]
        for success in (True,False):
            hits=[i for i,r in enumerate(rows) if r['success']==success]
            if hits:chosen.append(hits[0])
        groups[j['job']].append({'job':j,'case_indices':chosen,'records_sha256':sha(folder/'records.json')})
    if not groups:raise ValueError('No completed cohort selected')
    for rel in FILES:
        dest=output/'source'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(PROJECT/rel,dest)
    write(output/'source_manifest.json',{p.relative_to(output/'source').as_posix():sha(p) for p in (output/'source').rglob('*') if p.is_file()})
    protocol={'registered_at':stamp(),'root':str(root),'environment':environment,'split':split,
        'groups':dict(groups),'conditions':sum(len(x) for x in groups.values()),
        'cases':sum(len(j['case_indices']) for x in groups.values() for j in x),
        'selection':'First saved successful case and first failed case when available for every native/final50k condition in the completed cohort. This selection audits recording integrity, not performance.',
        'resources':'One CPU worker at a time,2cores. No training or GPU inference; EGL metadata initialization onGPU1 only.',
        'policy_action_tolerance':1e-6,'simulator_saved_float32_tolerance':0.}
    write(output/'protocol.json',protocol);status(output,'prepared',conditions=protocol['conditions'],cases=protocol['cases'])


def execute(output):
    verify_study_sources(output)
    cfg=read(output/'protocol.json');(output/'logs').mkdir(exist_ok=True);done=[];failed=[]
    cores=sorted(os.sched_getaffinity(0))[2::6][:2];env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID='1',PYTHONPATH=worker_pythonpath())
    for model in cfg['groups']:
        command=['taskset','-c',','.join(map(str,cores)),sys.executable,'-u',str(worker_source()/'scripts/legacy/navigation/navigation.py'),
            'audit-baseline-replay','worker','--output',str(output),'--model',model]
        with (output/'logs'/f'{model}.log').open('xb') as stream:
            child=subprocess.Popen(command,env=env,cwd=worker_source(),stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            write(output/'launcher.json',{'status':'running','updated_at':stamp(),'launcher':identity(os.getpid()),
                'live':{**identity(child.pid),'model':model},'completed':done,'failed':failed})
            code=child.wait()
        if code or read(output/'jobs'/model/'status.json')['status']!='completed':failed.append(model)
        else:done.append(model)
    results=[read(output/'jobs'/m/'summary.json') for m in done]
    final='completed_with_failures' if failed else 'completed'
    write(output/'summary.json',{'passed':not failed,'verified_at':stamp(),'models':len(done),'failed':failed,
        'cases':sum(len(r['rows']) for r in results),'steps':sum(r['steps_replayed'] for r in results),
        'maximum_action_error':max((r['max_action_error'] for r in results),default=None),
        'scope':cfg['selection']})
    write(output/'launcher.json',{'status':final,'updated_at':stamp(),'live':None,'completed':done,'failed':failed})
    status(output,final,cases=sum(len(r['rows']) for r in results))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute','worker'])
    p.add_argument('--root',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--environment');p.add_argument('--split',default='pilot');p.add_argument('--model')
    a=p.parse_args()
    if a.action=='prepare':prepare(a.root,a.output,a.environment,a.split)
    elif a.action=='execute':execute(a.output)
    else:
        cfg=read(a.output/'protocol.json');out=a.output/'jobs'/a.model;out.mkdir(parents=True,exist_ok=False)
        try:
            from impls.legacy.evaluation.baseline_replay_audit import audit_model
            audit_model(Path(cfg['root']),a.model,cfg['groups'][a.model],out)
        except BaseException as error:
            status(out,'failed',error=repr(error),traceback=traceback.format_exc());raise


if __name__=='__main__':main()
