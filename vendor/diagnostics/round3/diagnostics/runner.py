"""Finite four-slot inference scheduler with explicit live process accounting."""
import argparse
import os
from pathlib import Path
from impls.utils.baseline_support import source_witness, worker_source
import shutil
import subprocess
import sys
import time

from .common import read, write, stamp, sha256


def gpu_inventory():
    output=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,memory.total',
                                    '--format=csv,noheader,nounits'],text=True)
    result={}
    for line in output.splitlines():
        index,uuid,name,used,total=[x.strip() for x in line.split(',')]
        result[int(index)]={'uuid':uuid,'name':name,'used_mib':int(used),'total_mib':int(total)}
    return result


def process_identity(pid):
    stat=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
    return {'pid':pid,'start_ticks':int(stat[19])}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--phase',choices=('screen','native','goal_alias','oracle_route','native_cpu','goal_alias_cpu','oracle_route_cpu','point_field','action_gain2_cpu','point_counterfactual_cpu','local_witness_cpu','local_scale_cpu','goal_alias_scores','flat_probe','flat_decode_cpu','generalization_cpu'),required=True)
    p.add_argument('--jobs',nargs='*')
    p.add_argument('--episodes',type=int)
    p.add_argument('--source-name',default='analysis_source')
    p.add_argument('--cpu-workers',type=int,default=6)
    p.add_argument('--tag')
    p.add_argument('--env-prefix')
    p.add_argument('--oracle-lookahead',type=float)
    p.add_argument('--counterfactual-prefix',type=int,default=25)
    p.add_argument('--decoder',choices=('noise_iid','noise_hold10','q_local','random_local','q_grid','retrieval_adv','retrieval_random','retrieval_mean'))
    p.add_argument('--episode-start',type=int,default=0)
    p.add_argument('--diagnostic',choices=('reverse','graph_policy','graph_reference','reverse_reference','fixed1','fixed2','periodic','stalled','fast_periodic','action_mean'))
    args=p.parse_args()
    root=args.campaign.resolve();config=read(root/'config.json');all_jobs=read(root/'inventory.json')['selected']
    jobs=[r for r in all_jobs if not args.jobs or r['id'] in args.jobs]
    if args.phase.startswith('goal_alias'):jobs=[r for r in jobs if not r['env'].startswith('pointmaze')]
    if args.phase in ('point_field','action_gain2_cpu','point_counterfactual_cpu'):jobs=[r for r in jobs if r['env'].startswith('pointmaze') and r['method'] in ('qrl','mqe')]
    if args.phase=='local_scale_cpu':jobs=[r for r in jobs if r['env'].startswith('pointmaze')]
    if args.phase=='flat_decode_cpu':
        jobs=[r for r in jobs if r['env'].startswith('pointmaze') and r['method'] in ('crl','gciql','gcivl')]
        if args.decoder in ('q_local','q_grid'):jobs=[r for r in jobs if r['method'] in ('crl','gciql')]
        if args.decoder and args.decoder.startswith('retrieval_'):jobs=[r for r in jobs if r['method']=='gcivl']
    if args.env_prefix:jobs=[r for r in jobs if r['env'].startswith(args.env_prefix)]
    if args.phase=='generalization_cpu':
        jobs=[r for r in jobs if r['env'].startswith('pointmaze')]
        if args.diagnostic in ('fixed1','fixed2','periodic','stalled','fast_periodic','action_mean'):jobs=[r for r in jobs if r['seed']==0]
        if args.diagnostic in ('graph_reference','reverse_reference'):jobs=[r for r in jobs if r['method']=='qrl']
    name=args.tag or args.phase;state_path=root/(name+'_scheduler.json')
    if state_path.exists():raise FileExistsError(state_path)
    runtime = Path(__file__).resolve().parents[1]
    source=root/args.source_name
    manifest_path=root/(args.source_name+'_manifest.json')
    if not source.exists():
        shutil.copytree(runtime,source,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        write(manifest_path,{str(f.relative_to(source)):sha256(f) for f in source.rglob('*') if f.is_file()})
    else:
        for file,sha in read(manifest_path).items():
            source_witness(source, file, sha)
    cpu=args.phase.endswith('_cpu')
    queue=list(jobs);live=[];completed=[];slots=([(i%2,i) for i in range(args.cpu_workers)] if cpu else [(0,0),(1,0),(0,1),(1,1)])
    hardware=gpu_inventory();logdir=root/'logs';logdir.mkdir(exist_ok=True)
    def save(state):
        write(state_path,{'status':state,'phase':name,'launcher':process_identity(os.getpid()),
                         'updated_at':stamp(),'queued':[x['id'] for x in queue],
                         'live':[j for proc,j in live],'completed':completed,'hardware':hardware})
    save('running')
    try:
        while queue or live:
            remaining=[]
            for proc,job in live:
                code=proc.poll()
                if code is None:remaining.append((proc,job));continue
                record=read(Path(job['output'])/'status.json') if (Path(job['output'])/'status.json').exists() else {}
                job.update(exit_code=code,result_status=record.get('status'),finished_at=stamp())
                completed.append(job)
                print('FINISHED',job['id'],code,flush=True)
            live=remaining
            used={tuple(job['slot']) for proc,job in live}
            for slot in slots:
                if not queue:break
                if slot in used:continue
                hardware=gpu_inventory();gpu=hardware[slot[0]]
                if not cpu and gpu['total_mib']-gpu['used_mib']<6000:continue
                record=queue.pop(0);output=root/name/record['id']
                if output.exists():raise FileExistsError(output)
                env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='' if cpu else gpu['uuid'],JAX_PLATFORMS='cpu' if cpu else 'cuda',
                     XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_MEM_FRACTION='.18',
                     XLA_FLAGS='--xla_gpu_deterministic_ops',PYTHONDONTWRITEBYTECODE='1',
                     OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                     MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID=str(slot[0]),PYTHONHASHSEED='0',PYTHONPATH=os.pathsep.join(map(str, (runtime, worker_source()))))
                if args.phase=='point_field':env['JAX_PLATFORMS']='cuda,cpu'
                available=sorted(os.sched_getaffinity(0));slot_index=slots.index(slot)
                cpu_group=available[slot_index::len(slots)]
                command=['taskset','-c',','.join(map(str,cpu_group)),sys.executable,'-u','-m','diagnostics.worker','--campaign',str(root),
                         '--job',record['id'],'--phase',args.phase,'--output',str(output),
                         '--counterfactual-prefix',str(args.counterfactual_prefix)]
                if cpu:command+=['--platform','cpu']
                if args.oracle_lookahead is not None:command+=['--oracle-lookahead',str(args.oracle_lookahead)]
                if args.episodes:command+=['--episodes',str(args.episodes)]
                if args.decoder:command+=['--decoder',args.decoder]
                if args.episode_start:command+=['--episode-start',str(args.episode_start)]
                if args.diagnostic:command+=['--diagnostic',args.diagnostic]
                log=logdir/(name+'__'+record['id']+'.log')
                with log.open('xb') as stream:
                    proc=subprocess.Popen(command,cwd=runtime,env=env,stdin=subprocess.DEVNULL,
                           stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                job={'id':record['id'],'slot':slot,'gpu_uuid':gpu['uuid'],
                     **process_identity(proc.pid),'output':str(output),'log':str(log),'command':command,'started_at':stamp()}
                live.append((proc,job));print('STARTED',record['id'],slot,proc.pid,flush=True)
                time.sleep(1)
            save('running')
            if live:time.sleep(5)
            elif queue:time.sleep(10)
        save('completed' if all(j['exit_code']==0 and j['result_status']=='completed' for j in completed) else 'failed')
    except BaseException:
        for proc,job in live:
            if proc.poll() is None:proc.terminate()
        for proc,job in live:
            try:proc.wait(timeout=20)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        save('interrupted');raise


if __name__=='__main__':main()
