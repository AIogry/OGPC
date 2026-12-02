"""Measure CPU resource peaks by replaying the registered cases with OGPC."""
import argparse
import importlib
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
import traceback

from impls.runtime.artifacts import sha, worker_pythonpath, worker_source
from impls.runtime.sources import ogpc_root
from impls.legacy.utils.supervision_sources import verify_snapshot


def replay_directory(original):
    original = Path(original).resolve()
    if original.is_relative_to(ogpc_root()):
        return original / 'analysis/resource_replay'
    identity = hashlib.sha256(str(original).encode()).hexdigest()[:12]
    return ogpc_root() / 'impls/exp/baseline/resource_replay' / (original.name + '_' + identity)


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def prepare(original):
    original=Path(original).resolve();base=replay_directory(original);clone=base/'run';clone.mkdir(parents=True,exist_ok=False)
    for name in ['config.json','inventory.json','protocol.json','source_manifest.json','label_source_manifest.json','inputs','jobs']:
        (clone/name).symlink_to(original/name,target_is_directory=(original/name).is_dir())
    (clone/'analysis').mkdir();(clone/'labels').mkdir();(clone/'evaluations').mkdir();(clone/'extensions').mkdir()
    for name in ['recording_index.npz','B_snapshot_replay_preflight.json']:(clone/'analysis'/name).symlink_to(original/'analysis'/name)
    (clone/'extensions/B').symlink_to(original/'extensions/B',target_is_directory=True)
    specs=[{'id':'graph_cache','kind':'labels','module':'impls.legacy.utils.supervision_decomposition_labels','function':'graph_cache','arguments':[],
            'registered_stage':'label_source','requires':[],'output':'labels/graph'}]
    for condition in ['TA4','W4','LE4','S4','G4']:
        specs.append({'id':'labels_'+condition,'kind':'labels','module':'impls.legacy.utils.supervision_decomposition_labels','function':'generate',
            'arguments':[condition],'registered_stage':'label_source','requires':['graph_cache'],'output':'labels/'+condition})
    cfg=json.loads((original/'config.json').read_text());models=json.loads((original/'inventory.json').read_text())['selected']
    for model in models:
        if model['method'] not in cfg['core_executors']:continue
        specs.append({'id':'snapshots_'+model['id'],'kind':'snapshot','module':'impls.legacy.evaluation.supervision_execution_snapshots','function':'collect',
            'arguments':[model['id']],'registered_stage':'extensions/B/collection_source','requires':['graph_cache'],'output':'evaluations/snapshots__'+model['id']})
        specs.append({'id':'branches_'+model['id'],'kind':'branches','module':'impls.legacy.evaluation.supervision_execution_branches','function':'evaluate',
            'arguments':[model['id']],'registered_stage':'extensions/B/branch_source_revision001',
            'requires':['graph_cache','snapshots_'+model['id']],'output':'evaluations/counterfactuals__'+model['id']})
    stage_manifests={}
    for stage in {s['registered_stage'] for s in specs}:
        source=original/stage
        manifest=source.with_name(source.name+'_manifest.json')
        stage_manifests[stage]={'sha256':sha(manifest),'verified_using':verify_snapshot(source,manifest)}
    write(base/'protocol.json',{'purpose':'Measure CPU/RSS with OGPC on the registered historical cases and compare all replayed scientific arrays with the saved outputs.',
        'original_run':str(original),'source_manifests':stage_manifests,'runtime_root':str(worker_source()),
        'new_models':0,'new_independent_cases':0,'maximum_CPU_workers':4,'jobs':len(specs),
        'source_snapshots_repeated':1200,'candidate_branches_repeated':9600,'full_continuations_repeated':1920,
        'label_queries_repeated':2600000,'driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Verification/resource overhead, never added to scientific episode denominators. The replay uses saved checkpoints and inputs read-only. All generated outputs go to the separate replay run.'})
    write(base/'jobs.json',specs)
    shutil.copyfile(Path(__file__),base/'driver.py')
    return base


def worker(original,ident):
    original=Path(original).resolve();base=replay_directory(original);clone=base/'run'
    spec=next(x for x in json.loads((base/'jobs.json').read_text()) if x['id']==ident)
    before=resource.getrusage(resource.RUSAGE_SELF);began=time.monotonic();result={'id':ident,'kind':spec['kind']}
    try:
        module=importlib.import_module(spec['module'])
        executed_source=Path(module.__file__).resolve()
        if not executed_source.is_relative_to(ogpc_root()):
            raise ValueError('Replay implementation is outside OGPC')
        result.update(executed_source=str(executed_source),executed_source_sha256=sha(executed_source))
        getattr(module,spec['function'])(clone,*spec['arguments']);result['status']='completed'
    except BaseException as error:
        result.update(status='failed',error=repr(error),traceback=traceback.format_exc());raise
    finally:
        after=resource.getrusage(resource.RUSAGE_SELF)
        result.update(wall_seconds=time.monotonic()-began,user_cpu_seconds=after.ru_utime-before.ru_utime,
            system_cpu_seconds=after.ru_stime-before.ru_stime,peak_rss_kib=after.ru_maxrss,
            scope='Full callable execution including imports/data loading/compilation, measured in an isolated CPU process. This is a replay resource measurement, not a retroactive claim about the original process peak.')
        write(base/'profiles'/(ident+'.json'),result)


def execute(original):
    original=Path(original).resolve();base=replay_directory(original);specs=json.loads((base/'jobs.json').read_text())
    cores=sorted(os.sched_getaffinity(0));live=[];done=set();(base/'logs').mkdir(exist_ok=True)
    while len(done)<len(specs):
        for item in list(live):
            code=item['process'].poll()
            if code is None:continue
            item['log'].close();live.remove(item)
            if code:
                for child in live:child['process'].wait();child['log'].close()
                raise RuntimeError('Preserved resource replay failure:'+item['id'])
            done.add(item['id']);print('COMPLETED',item['id'],flush=True)
        for spec in specs:
            if len(live)>=4:break
            if spec['id'] in done or spec['id'] in {x['id'] for x in live} or not set(spec['requires'])<=done:continue
            slot=next(x for x in range(4) if x not in {x['slot'] for x in live})
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',
                OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID='1',
                PYTHONPATH=worker_pythonpath(),OGPC_ROOT=str(ogpc_root()))
            command=['taskset','-c',','.join(map(str,cores[slot::4])),sys.executable,'-u','-m','impls.legacy.evaluation.supervision_resource_replay','worker','--root',str(original),'--job',spec['id']]
            log=(base/'logs'/(spec['id']+'.log')).open('x');process=subprocess.Popen(command,cwd=worker_source(),env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            live.append({'id':spec['id'],'process':process,'log':log,'slot':slot});print('STARTED',spec['id'],process.pid,flush=True)
        write(base/'status.json',{'status':'completed' if len(done)==len(specs) else 'running','completed':sorted(done),
              'live':[{'id':x['id'],'pid':x['process'].pid,'slot':x['slot']} for x in live]})
        if live:time.sleep(5)


def verify(original):
    import numpy as np
    original=Path(original).resolve();base=replay_directory(original);clone=base/'run';specs=json.loads((base/'jobs.json').read_text())
    if json.loads((base/'status.json').read_text())['status']!='completed':raise ValueError('Resource replay incomplete')
    checked=[]
    def array_file(path,reference):
        if path.suffix=='.npy':
            if not np.array_equal(np.load(path,mmap_mode='r'),np.load(reference,mmap_mode='r'),equal_nan=True):raise ValueError('Replay array differs:'+str(path))
        else:
            with np.load(path) as a,np.load(reference) as b:
                if set(a.files)!=set(b.files):raise ValueError('Replay array keys differ')
                for key in a.files:
                    if not np.array_equal(a[key],b[key],equal_nan=True):raise ValueError('Replay data differs:'+str(path)+':'+key)
    for spec in specs:
        profile=json.loads((base/'profiles'/(spec['id']+'.json')).read_text())
        if profile['status']!='completed':raise ValueError('Resource job not completed')
        out=clone/spec['output'];old=original/spec['output'];count=0
        if spec['kind']=='labels':
            for path in sorted(out.iterdir()):
                if path.suffix in ['.npy','.npz']:array_file(path,old/path.name);count+=1
            if spec['id']=='labels_S4':
                for path in sorted((clone/'labels/episode_graphs').glob('*.npz')):array_file(path,original/'labels/episode_graphs'/path.name);count+=1
        elif spec['kind']=='snapshot':
            array_file(out/'snapshots.npz',old/'snapshots.npz');count+=1
            # The snapshot records contain no timing fields and preserve exact
            # selected indices,RNG,goals and source-physics checksums.
            if json.loads((out/'snapshots.json').read_text())!=json.loads((old/'snapshots.json').read_text()):raise ValueError('Snapshot selection/provenance replay differs')
            for path in sorted((out/'sources').rglob('*.npz')):array_file(path,old/path.relative_to(out));count+=1
        else:
            for name in ['predictions.npz','physical_trajectories.npz']:array_file(out/name,old/name);count+=1
            for name in ['candidates.json','predicted_decisions.json','physical_records.json']:
                if json.loads((out/name).read_text())!=json.loads((old/name).read_text()):raise ValueError('Counterfactual replay record differs:'+name)
        checked.append({'job':spec['id'],'scientific_array_files_equal':count,'profile':profile})
    result={'passed':True,'jobs':len(checked),'checked':checked,
        'scope':'Every replayed label/cache or physical/prediction array compared exactly to the retained original; snapshot/branch scientific JSON records also identical. Timing metadata naturally differs. Resource measurements are reproduced measurements, separate from original records and from scientific sample counts.'}
    write(base/'verification.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','execute','worker','verify']);parser.add_argument('--root',type=Path,required=True);parser.add_argument('--job')
    args=parser.parse_args()
    if args.action=='prepare':print(prepare(args.root))
    elif args.action=='execute':execute(args.root)
    elif args.action=='worker':worker(args.root,args.job)
    else:print({k:v for k,v in verify(args.root).items() if k in ['passed','jobs']})
