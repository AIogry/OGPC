#!/usr/bin/env python3
"""Run exactly two independent full-state pilots on one physical GPU, without retries."""
import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'impls')]
from impls.legacy.experiments import settings as settings
from impls.legacy.experiments.train import freeze_source, prepare
from impls.legacy.experiments.common import stamp, write
from impls.legacy.utils.trajectory_data import sha256
from impls.runtime.execution import gpu_inventory,gpu_lock,process_identity,training_environment


def child_status(process, run_root):
    path=run_root/'run.json'
    status=json.loads(path.read_text()) if path.exists() else {'status':'starting','last_step':0}
    code=process.poll()
    if code is not None:
        status['worker_exit_code']=code
        if code!=0 or status.get('status')!='completed':
            status['reported_training_status']=status.get('status')
            status['status']='failed'
    return status


def execute(args,gpu):
    campaign=args.campaign_root.resolve()
    campaign.mkdir(parents=True,exist_ok=False)
    status={'status':'preparing','created_at':stamp(),'pid':os.getpid(),'physical_gpu':gpu,
            'max_workers':2,'automatic_retry':False,'purpose':'two-seed engineering pilot',
            'target_total_steps':args.steps,'workers':[]}
    write(campaign/'campaign.json',status)
    shutil.copy2(__file__,campaign/'launcher.py')
    write(campaign/'launcher_manifest.json',{'sha256':sha256(campaign/'launcher.py'),
        'python':sys.executable,'arguments':vars(args)|{'cache':str(args.cache),
            'campaign_root':str(campaign),'seed0_checkpoint':str(args.seed0_checkpoint) if args.seed0_checkpoint else None}})
    running=[]
    try:
        # Verify/build the cache once before any worker can read it concurrently.
        data,pool,manifest=prepare(args.cache,args.queries)
        write(campaign/'data_manifest.json',manifest)
        del data,pool;gc.collect()
        jobs=[]
        for seed in (0,1):
            run_root=campaign/f'seed_{seed:03d}'
            source=freeze_source(run_root,gpu)
            script=source/'impls/legacy/experiments/train.py'
            command=[sys.executable,'-u',str(script),'--frozen','--run-root',str(run_root),
                '--cache',str(args.cache.resolve()),'--queries',str(args.queries),'--gpu',str(args.gpu),
                '--seed',str(seed),'--steps',str(args.steps),'--batch-size',str(args.batch_size),
                '--width',str(args.width),'--h',str(args.h),'--l',str(args.l),
                '--log-interval',str(args.log_interval),'--save-interval',str(args.save_interval),
                '--probes',str(args.probes)]
            if seed==0 and args.seed0_checkpoint:command+=['--resume-checkpoint',str(args.seed0_checkpoint.resolve())]
            jobs.append((seed,run_root,source,script,command))
        for seed,run_root,source,script,command in jobs:
            allowed=[entry['identity'] for _,entry in running]
            admitted=gpu_inventory(args.gpu,allowed_processes=allowed,min_free_mib=7000)
            if admitted['uuid']!=gpu['uuid']:raise RuntimeError('Physical GPU mapping changed during launch.')
            log=campaign/f'seed_{seed:03d}.log'
            with log.open('xb') as stream:
                process=subprocess.Popen(command,cwd=source,env=training_environment(gpu,source,seed),
                    stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            entry={'seed':seed,'pid':process.pid,'identity':process_identity(process.pid,script,run_root),
                   'run_root':str(run_root),'log':str(log),'command':command,'started_at':stamp()}
            running.append((process,entry));status['workers'].append(entry)
            write(campaign/'campaign.json',status)
            print('STARTED',json.dumps(entry),flush=True)
        status['status']='running'
        while True:
            for process,entry in running:
                entry['training']=child_status(process,Path(entry['run_root']))
            status['updated_at']=stamp();write(campaign/'campaign.json',status)
            if all(process.poll() is not None for process,_ in running):break
            time.sleep(5)
        status.update(status='completed' if all(e['training']['status']=='completed' for _,e in running) else 'failed',
                      completed_at=stamp())
        write(campaign/'campaign.json',status)
        print(status['status'].upper(),json.dumps(status),flush=True)
        return 0 if status['status']=='completed' else 1
    except BaseException as error:
        # Never signal unrelated processes, and never automatically restart a failed worker.
        for process,_ in running:
            if process.poll() is None:process.terminate()
        deadline=time.monotonic()+30
        for process,entry in running:
            try:process.wait(timeout=max(.01,deadline-time.monotonic()))
            except subprocess.TimeoutExpired:process.kill();process.wait()
            entry['training']=child_status(process,Path(entry['run_root']))
        status.update(status='failed',error=repr(error),failed_at=stamp())
        write(campaign/'campaign.json',status)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=settings.path('cache'))
    parser.add_argument('--campaign-root',type=Path,required=True)
    parser.add_argument('--seed0-checkpoint',type=Path)
    parser.add_argument('--gpu',type=int,default=settings.CONFIG['training']['gpu'])
    parser.add_argument('--steps',type=int,default=settings.CONFIG['training']['steps'])
    parser.add_argument('--queries',type=int,default=settings.CONFIG['training']['queries'])
    parser.add_argument('--batch-size',type=int,default=settings.CONFIG['training']['batch_size'])
    parser.add_argument('--width',type=int,default=settings.CONFIG['training']['width'])
    parser.add_argument('--h',type=int,default=settings.CONFIG['training']['h'])
    parser.add_argument('--l',type=int,default=settings.CONFIG['training']['l'])
    parser.add_argument('--log-interval',type=int,default=settings.CONFIG['training']['log_interval'])
    parser.add_argument('--save-interval',type=int,default=settings.CONFIG['training']['save_interval'])
    parser.add_argument('--probes',type=int,default=settings.CONFIG['training']['probes'])
    args=parser.parse_args()
    if min(args.steps,args.queries,args.batch_size,args.width,args.h,args.l,args.log_interval,args.save_interval)<1:
        parser.error('Positive sizes required.')
    if args.probes<0:parser.error('--probes must be nonnegative.')
    if args.seed0_checkpoint and not args.seed0_checkpoint.is_file():parser.error('Resume checkpoint does not exist.')
    def stopped(signum,frame):raise InterruptedError(f'Received signal {signum}')
    signal.signal(signal.SIGTERM,stopped)
    gpu=gpu_inventory(args.gpu,min_free_mib=14000)
    with gpu_lock(gpu['uuid']):
        gpu=gpu_inventory(args.gpu,min_free_mib=14000)
        return execute(args,gpu)


if __name__=='__main__':sys.exit(main())
