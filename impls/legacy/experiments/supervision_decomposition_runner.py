"""Two-GPU, four-CPU bounded scheduler for the fixed PhaseA matrix."""
from collections import Counter
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from impls.runtime.artifacts import (
    read, write, sha, stamp, dependencies, freeze_diagnostics, worker_pythonpath, worker_source,
)

from impls.runtime.sources import ogpc_root

PROJECT = ogpc_root()
FILES=['impls/runtime/sources.py','impls/legacy/utils/supervision_sources.py','vendor/navigate/round4_planner.py',
    'scripts/legacy/navigation/navigation.py','configs/legacy/baseline_mechanisms/supervision_decomposition.json',
    'impls/legacy/experiments/supervision_decomposition.py','impls/legacy/experiments/supervision_decomposition_runner.py',
    'impls/runtime/artifacts.py','impls/legacy/utils/supervision_decomposition.py','impls/legacy/utils/supervision_decomposition_labels.py',
    'impls/legacy/utils/supervision_decomposition_training.py','impls/legacy/networks/baseline_planner.py',
    'impls/legacy/evaluation/supervision_decomposition_models.py','impls/legacy/evaluation/supervision_decomposition_analysis.py',
    'impls/legacy/evaluation/supervision_decomposition_rollouts.py','tests/graphs/test_supervision_decomposition.py',
    'docs/legacy/experiments/round4_supervision_decomposition_20261118.md']


def identity(pid):
    fields=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
    return {'pid':pid,'start_ticks':int(fields[19])}


def state(root,job):
    path=Path(root)/job['output']/'status.json'
    return read(path)['status'] if path.exists() else 'queued'


def prepare(root):
    root=Path(root);cfg=read(root/'config.json')
    if read(root/'readonly_analysis.json')['status']!='completed':raise ValueError('Phase0 must finish before formal source freeze')
    if (root/'source').exists():raise FileExistsError('Formal source already frozen')
    import unittest
    suite=unittest.defaultTestLoader.discover(str(PROJECT/'tests'),pattern='test_supervision_decomposition.py')
    result=unittest.TextTestRunner().run(suite)
    if not result.wasSuccessful():raise ValueError('Scientific label contracts failed')
    source=root/'source';source.mkdir()
    for rel in FILES:
        target=source/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(PROJECT/rel,target)
    freeze_diagnostics(source)
    write(root/'source_manifest.json',{p.relative_to(source).as_posix():sha(p) for p in source.rglob('*') if p.is_file()})
    jobs=[]
    for slot in range(2):jobs.append({'id':f'preflight_gpu{slot}','kind':'gpu_preflight','slot':slot,'output':f'jobs/preflight_gpu{slot}','requires':[]})
    models=[r for r in read(root/'inventory.json')['selected'] if r['method'] in cfg['core_executors']]
    for model in models:
        ident='preflight_cpu__'+model['id'];jobs.append({'id':ident,'kind':'cpu_preflight','model':model['id'],'output':'jobs/'+ident,'requires':[]})
    gates=[j['id'] for j in jobs]
    for condition in cfg['new_label_conditions']:
        for seed in cfg['seeds']:
            ident=f'train__{condition}__s{seed}';jobs.append({'id':ident,'kind':'train','condition':condition,'seed':seed,'output':'jobs/'+ident,'requires':gates})
    for split in ['pilot','confirmation']:
        for model in models:
            for condition in cfg['conditions']:
                ident=f'eval__{model["id"]}__{condition}__{split}'
                requirements=list(gates)
                if condition in cfg['new_label_conditions']:requirements.append(f'train__{condition}__s{model["seed"]}')
                jobs.append({'id':ident,'kind':'eval','model':model['id'],'condition':condition,'seed':model['seed'],
                             'split':split,'output':'evaluations/'+ident,'requires':requirements})
    if len(jobs)!=119 or sum(j['kind']=='train' for j in jobs)!=15 or sum(j['kind']=='eval' for j in jobs)!=96:
        raise ValueError('Fixed PhaseA registry differs from design')
    write(root/'jobs.json',jobs)
    write(root/'campaign.json',{'registered_at':stamp(),'phase':'A','config_sha256':sha(root/'config.json'),
        'protocol_sha256':sha(root/'protocol.json'),'source_manifest_sha256':sha(root/'source_manifest.json'),
        'job_registry_sha256':sha(root/'jobs.json'),'jobs':119,'training_networks':15,'training_updates':450000,
        'evaluation_jobs':96,'new_official_episodes':12000,'preflight_gate':gates,
        'additional_numerical_preflight_updates':512,'additional_old_reproduction_episodes':90,
        'preflight_scope':'Verification work is separately budgeted; no new scientific conditions or new held-out performance claims.'})
    req=read(root/'requirements.json')
    for row in req['items']:
        if row['id'] in ('A.label_contract_tests','A.freeze_formal_source'):row.update(status='completed',evidence='campaign.json / source_manifest.json / tests/graphs/test_supervision_decomposition.py')
    write(root/'requirements.json',req);write(root/'progress.json',{'updated_at':stamp(),'status':'active','phase':'A_prepared','jobs':119})
    return jobs


def worker(root,ident):
    root=Path(root);dependencies(root);job=next(j for j in read(root/'jobs.json') if j['id']==ident);out=root/job['output']
    if out.exists():raise FileExistsError('Existing worker result is immutable: '+str(out))
    try:
        if job['kind']=='gpu_preflight':
            from impls.legacy.utils.supervision_decomposition_training import preflight
            preflight(root,job['slot'])
        elif job['kind']=='cpu_preflight':
            from impls.legacy.evaluation.supervision_decomposition_rollouts import preflight
            preflight(root,job['model'])
        elif job['kind']=='train':
            from impls.legacy.utils.supervision_decomposition_training import train
            train(root,job['condition'],job['seed'])
        elif job['kind']=='eval':
            from impls.legacy.evaluation.supervision_decomposition_rollouts import evaluate
            evaluate(root,job['model'],job['condition'],job['split'],out)
        else:raise ValueError(job)
    except BaseException as error:
        write(out/'status.json',{'status':'failed','updated_at':stamp(),'pid':os.getpid(),'error':repr(error),
                                'numerical_failure':isinstance(error,FloatingPointError),'traceback':traceback.format_exc()})
        raise


def child_environment(root,slot=None):
    cfg=read(Path(root)/'config.json');env=os.environ.copy();gpu=cfg['gpu_slots'][slot] if slot is not None else None
    env.update(CUDA_VISIBLE_DEVICES=gpu['uuid'] if gpu else '',JAX_PLATFORMS='cuda' if gpu else 'cpu',
        XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_FLAGS='--xla_gpu_deterministic_ops',
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',
        MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID='1',PYTHONPATH=worker_pythonpath(),OGPC_ROOT=str(ogpc_root()))
    return env


def device_busy(cfg,slot,own_pids):
    lines=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader'],text=True)
    unknown=[]
    for line in lines.splitlines():
        uuid,pid,name=[x.strip() for x in line.split(',',2)]
        if uuid==cfg['gpu_slots'][slot]['uuid'] and int(pid) not in own_pids and not name.endswith('ToDesk_Session'):
            unknown.append({'pid':int(pid),'name':name})
    return unknown


def execute(root):
    root=Path(root).resolve();dependencies(root);cfg=read(root/'config.json');campaign=read(root/'campaign.json')
    for filename,key in [('config.json','config_sha256'),('protocol.json','protocol_sha256'),('jobs.json','job_registry_sha256')]:
        if sha(root/filename)!=campaign[key]:raise ValueError('Formal registration changed: '+filename)
    lock=(root/'launcher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=read(root/'jobs.json');live=[];cores=sorted(os.sched_getaffinity(0));began=time.monotonic();own=identity(os.getpid())
    (root/'logs').mkdir(exist_ok=True)
    while True:
        for item in list(live):
            code=item['process'].poll()
            if code is not None:
                item['stream'].close();live.remove(item)
                if code!=0 or state(root,item['job'])!='completed':
                    write(root/'launcher.json',{'status':'failed','updated_at':stamp(),'launcher':own,'job':item['job']['id'],'exit_code':code,
                        'live':[{'id':r['job']['id'],**r['identity']} for r in live]})
                    # Let already-running independent children finish; do not
                    # terminate unrelated workers or relaunch failed outputs.
                    for child in live:child['process'].wait();child['stream'].close()
                    raise RuntimeError('Worker failed: '+item['job']['id'])
        states={j['id']:state(root,j) for j in jobs};failed=[k for k,v in states.items() if v=='failed']
        if failed:raise RuntimeError('Preserved failed jobs require diagnosis: '+str(failed))
        if all(v=='completed' for v in states.values()):
            write(root/'launcher.json',{'status':'completed','updated_at':stamp(),'launcher':own,'live':[],
                'completed':len(jobs),'elapsed_seconds':time.monotonic()-began});break
        pilot_done=all(states[j['id']]=='completed' for j in jobs if j['kind']=='eval' and j['split']=='pilot')
        review=root/'analysis/pilot_review.json';reviewed=review.exists() and read(review).get('allow_confirmation',False)
        if pilot_done and not reviewed and not live:
            write(root/'launcher.json',{'status':'awaiting_pilot_review','updated_at':stamp(),'launcher':own,'live':[],
                'completed':sum(v=='completed' for v in states.values()),'scope':'Inspect G4/GLEGACY attachment effects before the pre-registered confirmation. All8 conditions remain required.'})
            break
        if all(states.get(f'preflight_gpu{k}')=='completed' for k in range(2)):
            a=read(root/'jobs/preflight_gpu0/summary.json');b=read(root/'jobs/preflight_gpu1/summary.json')
            if a['initial_parameter_sha256_by_seed']!=b['initial_parameter_sha256_by_seed']:
                raise ValueError('Cross-GPU initialization differs')
        active_ids={x['job']['id'] for x in live};own_pids={x['process'].pid for x in live};blocked=[]
        for job in jobs:
            if states[job['id']]!='queued' or job['id'] in active_ids or any(states[x]!='completed' for x in job['requires']):continue
            if job['kind']=='eval' and job['split']=='confirmation' and not (pilot_done and reviewed):continue
            gpu=job['kind'] in ('gpu_preflight','train')
            occupied={x['slot'] for x in live if x['gpu']==gpu}
            available=[s for s in range(2 if gpu else cfg['cpu_evaluation_workers']) if s not in occupied]
            if job['kind']=='gpu_preflight':available=[s for s in available if s==job['slot']]
            if gpu:
                possible=[]
                for s in available:
                    foreign=device_busy(cfg,s,own_pids)
                    if foreign:blocked.append({'slot':s,'foreign_processes':foreign})
                    else:possible.append(s)
                available=possible
            if not available:continue
            slot=available[0];cpu_slot=slot if gpu else slot+2;affinity=cores[cpu_slot::6]
            command=['taskset','-c',','.join(map(str,affinity)),sys.executable,'-u',str(worker_source()/'scripts/legacy/navigation/navigation.py'),
                'supervision-decomposition','worker','--root',str(root),'--job',job['id']]
            stream=(root/'logs'/(job['id']+'.log')).open('x')
            proc=subprocess.Popen(command,cwd=worker_source(),env=child_environment(root,slot if gpu else None),
                stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            live.append({'job':job,'process':proc,'stream':stream,'identity':identity(proc.pid),'slot':slot,'gpu':gpu})
            active_ids.add(job['id']);own_pids.add(proc.pid)
            print('STARTED',job['id'],proc.pid,'gpu_slot' if gpu else 'cpu_slot',slot,flush=True)
        write(root/'launcher.json',{'status':'running','updated_at':stamp(),'launcher':own,
            'live':[{'id':x['job']['id'],'kind':x['job']['kind'],'slot':x['slot'],'gpu':x['gpu'],**x['identity']} for x in live],
            'counts':dict(Counter(states.values())),'blocked_gpu_slots':blocked,'elapsed_seconds':time.monotonic()-began})
        time.sleep(5)
    return read(root/'launcher.json')
