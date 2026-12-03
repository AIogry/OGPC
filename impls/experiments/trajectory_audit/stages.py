"""Registered CPU-only stages for multiscale logged-trajectory relations."""
import os
from pathlib import Path
import resource
import subprocess
import time
import sys
from impls.runtime.artifacts import read,write,sha,stamp
from impls.runtime.configuration import resolve
from impls.runtime.groups import submission,registered_request,locked
from impls.runtime.sources import ogpc_root


def register(cfg):
    cfg=resolve(cfg)
    root=Path(cfg['run_root'])
    source=ogpc_root()/'vendor/teachers/navigation/ogbench/locomaze'
    inputs=[]
    for body in cfg['bodies']:
        for split in cfg['splits']:
            p=Path(cfg['raw_directory'])/(f'{body}maze-giant-stitch-v0'+('-val' if split=='val' else '')+'.npz')
            inputs.append(dict(body=body,split=split,path=str(p),exists=p.is_file(),
                sha256=sha(p) if p.is_file() else None,bytes=p.stat().st_size if p.is_file() else None))
    with submission(root) as request:
        write(request/'config.json',cfg)
        write(request/'inputs.json',inputs)
        (request/'plan.md').write_bytes(Path(cfg['design']).read_bytes())
        write(request/'map_source.json',dict(directory=str(source),files={str(p):sha(p) for p in
            [source/'maze.py',source/'__init__.py',*[source/(b+'.py') for b in cfg['bodies']],
             *[source/'assets'/(b+'.xml') for b in cfg['bodies']]]}))
        tasks=[dict(body=x['body'],split=x['split'],radius_cm=r,statistics=cfg['statistics'],status='pending') for x in inputs for r in cfg['radius_cm']]
        if cfg['statistics']==[1]:tasks=[dict(t,local_window_m=length) for t in tasks for length in cfg['local_windows_m']]
        write(request/'tasks.json',dict(tasks=tasks))
        write(request/'protocol.json',dict(schema_version=2,study_kind='trajectory_audit',at=stamp(),
            source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ogpc_root(),text=True).strip(),
            files={p:sha(request/p) for p in ('config.json','inputs.json','map_source.json','tasks.json','plan.md')}))
        write(request/'status.json',dict(status='registered',combinations=len(tasks),completed_statistics=0))
    print(request,flush=True)
    return request


def prepare(root,cfg):
    from impls.data.trajectory_logs import prepare as prepare_input
    from impls.graphs.trajectory_audit.geometry import Grid
    source=read(root/'map_source.json')
    if any(sha(p)!=digest for p,digest in source['files'].items()):raise ValueError('Frozen environment source changed')
    grid=Grid.from_source(Path(source['directory'])/'maze.py')
    write(root/'map_instances.json',dict(cells=grid.cells.tolist(),unit=grid.unit,offset=grid.offset.tolist(),
        sections=[dict(instance_id=i,origin=a,destination=b) for i,(a,b) in enumerate(grid.sections)],
        junctions=[p for p in grid.open if grid.junction(p)]))
    results=[]
    for entry in read(root/'inputs.json'):
        if not entry['exists']:
            results.append(dict(**entry,status='missing'));continue
        if sha(entry['path'])!=entry['sha256']:raise ValueError('Raw data changed since registration')
        started=time.monotonic()
        dest=root/'inputs'/entry['body']/entry['split']
        result=prepare_input(entry['path'],dest,entry['body'],source['directory'])
        results.append(dict(body=entry['body'],split=entry['split'],summary=str(dest/'summary.json'),
            summary_sha256=sha(dest/'summary.json'),seconds=time.monotonic()-started,episodes=result['episodes'],
            rows=result['rows'],effective_transitions=result['effective_transitions'],status='prepared'))
        write(root/'input_preflight.json',dict(at=stamp(),inputs=results,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        print(entry['body'],entry['split'],result['episodes'],result['rows'],flush=True)
    write(root/'status.json',dict(status='inputs_prepared',at=stamp(),completed_statistics=0))


def main(stage,root,cfg,parts=()):
    if stage=='register':register(cfg);return 0
    root,cfg=registered_request(root or cfg['run_root'])
    if stage=='status':print(read(root/'status.json'));return 0
    allowed=set(os.sched_getaffinity(0))
    if stage=='worker':
        if not allowed<=set(cfg['cpu_cores']):raise ValueError('Worker affinity is outside its registered CPU allocation')
    else:
        if not set(cfg['cpu_cores'])<=allowed:raise ValueError('Requested CPU cores unavailable')
        os.sched_setaffinity(0,set(cfg['cpu_cores']))
    os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',MPLBACKEND='Agg',MPLCONFIGDIR=str(root/'cache/matplotlib'),OGPC_TRAJECTORY_CACHE=str(root/'cache/native'))
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]=str(cfg['threads_per_worker'])
    if not os.environ.get('OGPC_TRAJECTORY_SOURCE'):
        if stage=='worker':raise ValueError('Workers are launched from a registered immutable source')
        from impls.experiments.recurrence import freeze
        approved=None
        if stage in ('execute','search'):
            pinned=root/'accepted_preflight.json';identity=root/'accepted_preflight_identity.json'
            if pinned.exists():
                if sha(pinned)!=read(identity)['preflight_sha256']:raise ValueError('Accepted preflight receipt changed')
                gate=read(pinned)
            else:
                gate=read(root/'feature_preflight.json')
                write(pinned,gate)
                write(identity,dict(at=stamp(),preflight_sha256=sha(pinned),accepted_receipt=gate['receipt']))
            approved=Path(gate['receipt']).parents[1]
        overlays=runtime_overlays(approved/'source') if approved else ()
        attempt,source=freeze(root,stage,source_parent=approved,overlays=overlays)
        if approved and implementation(source)!=gate['implementation']:
            raise ValueError('Runtime overlay changed an accepted numerical dependency')
        command=[sys.executable,'-B','-u',str(source/'scripts/ogpc.py'),'segment-recurrence',stage,'--root',str(root)]
        env=dict(os.environ,OGPC_TRAJECTORY_SOURCE=str(source))
        with (attempt/'stdout.log').open('w') as log:
            process=subprocess.Popen(command,env=env,cwd=source,stdout=log,stderr=subprocess.STDOUT)
            write(attempt/'worker.json',dict(pid=process.pid,started=stamp(),command=command,cpu_cores=sorted(os.sched_getaffinity(0)),cuda_visible_devices=env['CUDA_VISIBLE_DEVICES']))
            code=process.wait()
        write(attempt/'exit.json',dict(exit_code=code,finished=stamp()))
        if code:raise RuntimeError(f'{stage} failed: {attempt}/stdout.log')
        return 0
    if not Path(__file__).resolve().is_relative_to(Path(os.environ['OGPC_TRAJECTORY_SOURCE'])):
        raise ValueError('Trajectory worker did not load its frozen source')
    if stage=='worker':
        if len(parts)!=3 or parts[0]!='audit-file':raise ValueError(f'Invalid trajectory worker task: {parts}')
        file_worker(root,cfg,parts[1],parts[2]);return 0
    with locked(root/'dispatch.lock'):
        if stage=='prepare':prepare(root,cfg)
        elif stage=='preflight':preflight(root,cfg)
        elif stage in ('execute','search'):execute(root,cfg)
        elif stage=='report':report(root,cfg)
        else:raise ValueError(f'Trajectory stage not implemented yet: {stage}')
    return 0


def preflight(root,cfg):
    import numpy as np
    import matplotlib.pyplot as plt
    from impls.graphs.trajectory_audit.features import save_features
    from impls.graphs.trajectory_audit.geometry import Grid
    check=subprocess.run([sys.executable,'-m','unittest','tests.graphs.trajectory_audit.test_geometry','tests.graphs.trajectory_audit.test_relations'],capture_output=True,text=True)
    (root/'geometry_tests.log').write_text(check.stdout+check.stderr)
    if check.returncode:raise ValueError('Synthetic geometry checks failed')
    info=read(root/'map_instances.json');grid=Grid(info['cells'],info['unit'],info['offset'])
    results=[]
    output=Path(os.environ['OGPC_TRAJECTORY_SOURCE']).parent/'results'
    for index,body in enumerate(cfg['bodies']):
        folder=root/'inputs'/body/'train'
        summary=read(folder/'summary.json')
        rng=np.random.default_rng(np.random.SeedSequence([cfg['sample_seed'],index]))
        selected=sorted(map(int,rng.choice(summary['episodes'],min(cfg['preflight_episodes'],summary['episodes']),replace=False)))
        started=time.monotonic()
        data=save_features(root,body,'train',selected,cfg['spacing_m'],output_root=output/'features')
        q=np.load(folder/'qpos.npy',mmap_mode='r')
        fig,ax=plt.subplots(figsize=(10,7))
        ax.imshow(grid.cells,origin='lower',extent=(-6,grid.cells.shape[1]*4-6,-6,grid.cells.shape[0]*4-6),cmap='Greys',vmin=0,vmax=1)
        for episode in data['episodes'][:6]:
            xy=q[episode['start']:episode['end']+1,:2];ax.plot(xy[:,0],xy[:,1],linewidth=.8)
        ax.set(xlabel='World X (m)',ylabel='World Y (m)',title=f'{body}: fixed raw trajectory sample')
        fig.tight_layout();fig.savefig(output/'features'/body/'train'/'map_overlay.png',dpi=150);plt.close(fig)
        from impls.evaluation.trajectory_audit.report import analyze_file
        analysis=analyze_file(root,body,'train',data,output/'analysis'/body/'train')
        sensitivity=resolution_sensitivity(root,cfg,body,data,selected,output,grid)
        results.append(dict(body=body,episodes=selected,seconds=time.monotonic()-started,
            events=len(data['events']),visits=len(data['visits']),invalid_transitions=len(data['quality']),
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            analysis=str(output/'analysis'/body/'train'),completed_statistics=analysis['completed_statistics'],sensitivity=sensitivity))
        print(results[-1],flush=True)
    write(output/'preflight.json',dict(passed=True,scope='synthetic checks, saved-ledger recount and small-sample resolution sensitivity',results=results))
    pinned=(root/'accepted_preflight.json').exists()
    target=root/('feature_preflight_candidate.json' if pinned else 'feature_preflight.json')
    write(target,dict(passed=True,receipt=str(output/'preflight.json'),results=results,implementation=implementation()))
    if not pinned:write(root/'status.json',dict(status='statistics_preflight_completed',completed_statistics=0,at=stamp()))


def resolution_sensitivity(root,cfg,body,coarse,selected,output,grid):
    if cfg.get('statistics')==[1]:
        from impls.evaluation.trajectory_audit.report import local_resolution_check
        return local_resolution_check(root,cfg,body,coarse,selected,output,grid)
    import copy
    import sqlite3
    import numpy as np
    from impls.graphs.trajectory_audit.features import features
    from impls.graphs.trajectory_audit.relations import local_pairs,endpoint_pairs,duplicate_pairs,junction_pairs
    fine_cfg=copy.deepcopy(cfg);fine_cfg['spacing_m']=cfg['sensitivity_spacing_m']
    folder=root/'inputs'/body/'train'
    fine=features(folder,grid,selected,fine_cfg['spacing_m'],cfg['endpoint_window_m'],cfg['local_window_m'],cfg['direction_halfwidth_m'])
    arrays={k:np.load(folder/(k+'.npy'),mmap_mode='r') for k in ('qpos','qvel','actions')}
    with sqlite3.connect(output/'analysis'/body/'train'/'relations.sqlite') as con:
        original={(s,m,l,i,a,b):d for s,m,l,i,a,b,d in con.execute('SELECT statistic,mode,layer,instance,a,b,min(distance) FROM evidence GROUP BY statistic,mode,layer,instance,a,b')}
    newer={}
    generators=[local_pairs(fine['events'],grid,arrays['actions'],arrays['qvel'],fine_cfg),
        local_pairs(fine['events'],grid,arrays['actions'],arrays['qvel'],fine_cfg,True,fine['visits']),
        endpoint_pairs(fine['episodes'],grid,fine_cfg,0.),endpoint_pairs(fine['episodes'],grid,fine_cfg,cfg['endpoint_window_m']),
        duplicate_pairs(fine['episodes'],grid,fine_cfg),junction_pairs(fine,grid,arrays['qpos'],fine_cfg)]
    for generator in generators:
        for row in generator:
            a,b=row['episode_a'],row['episode_b']
            if row['statistic'] in (1,2,4):a,b=sorted((a,b))
            key=(row['statistic'],row.get('mode',''),row.get('layer','map'),str(row.get('instance_id','global')),a,b)
            distance=row.get('distance')
            if distance is not None:newer[key]=min(newer.get(key,float('inf')),distance)
    keys=set(original)|set(newer);changes=[]
    for key in sorted(keys):
        a=original.get(key);b=newer.get(key)
        first=a is not None and a<=.1+cfg['distance_epsilon_m'];second=b is not None and b<=.1+cfg['distance_epsilon_m']
        if first!=second:changes.append(dict(key=key,coarse_distance=a,fine_distance=b))
    result=dict(compared_instance_episode_pairs=len(keys),changed=len(changes),changes=changes,
        scope='union of candidate instance/episode pairs observed at maximum radius in either sampling',
        radius_m=.1,coarse_spacing=cfg['spacing_m'],fine_spacing=cfg['sensitivity_spacing_m'])
    write(output/'analysis'/body/'train'/'resolution_sensitivity.json',result)
    return result


def runtime_overlays(source):
    """Keep older accepted layouts intact; never mix old numerics with new imports."""
    if not (Path(source)/'impls/experiments/trajectory_audit/stages.py').is_file():
        return ()
    return ('impls/experiments/recurrence.py','impls/experiments/trajectory_audit/stages.py')


def implementation(base=None):
    repo=Path(base or ogpc_root())
    # Historical requests keep their original paths and byte identities.
    grouped=(repo/'impls/graphs/trajectory_audit/geometry.py').is_file()
    evaluation='impls/evaluation/trajectory_audit/report.py' if grouped else 'impls/evaluation/trajectory_audit.py'
    graph_prefix='impls/graphs/trajectory_audit/' if grouped else 'impls/graphs/trajectory_'
    names=['impls/data/trajectory_logs.py','impls/graphs/recurrence/recurrence_inputs.py',
        evaluation,*[f'{graph_prefix}{name}' for name in
        ('geometry.py','features.py','relations.py','support.py','alignment.py','alignment.cpp')]]
    return {name:sha(repo/name) for name in names}


def file_group(root,cfg,body,split):
    from impls.runtime.groups import config_identity
    entries=read(root/'inputs.json')
    entry,=[e for e in entries if (e['body'],e['split'])==(body,split)]
    keys=('radius_cm','spacing_m','direction_halfwidth_m','angle_degrees','local_window_m',
          'endpoint_window_m','turn_length_tolerance_m','distance_epsilon_m','remove_episodes','remove_groups',
          'statistics','local_windows_m','local_pair_rule','local_length_ratio')
    scientific=dict(body=body,split=split,input_sha256=entry['sha256'],
        train_sha256=next(x['sha256'] for x in entries if x['body']==body and x['split']=='train'),
        map_source=read(root/'map_source.json')['files'],parameters={k:cfg[k] for k in keys},implementation=implementation())
    campaign=Path(read(root/'request.json')['campaign_root'])
    return campaign/'groups'/f'{body}_{split}_{config_identity(scientific)}',scientific,entry


def reusable_local_result(root,cfg,body,split,scientific):
    """Reuse completed files only when predicates and independent recount agree."""
    if not cfg.get('reuse_request'):return None
    import ast
    from impls.evaluation.trajectory_audit.report import verify_file
    from impls.runtime.groups import config_identity
    parent=Path(cfg['reuse_request'])
    if parent.resolve()==root.resolve():raise ValueError('A request cannot reuse itself')
    path=parent/'task_results'/f'audit-file__{body}__{split}.json'
    if not path.exists():return None
    saved=read(path);result=saved['result']
    if result['status']!='completed':return None
    group=Path(result['group']);old=read(group/'config.json')
    if group.name!=f'{body}_{split}_{config_identity(old)}':raise ValueError('Parent group identity changed')
    if {k:v for k,v in old.items() if k!='implementation'}!={k:v for k,v in scientific.items() if k!='implementation'}:return None
    report='impls/evaluation/trajectory_audit/report.py'
    if set(old['implementation'])!=set(scientific['implementation']) or any(old['implementation'][k]!=v for k,v in scientific['implementation'].items() if k!=report):return None
    gate=read(parent/'accepted_preflight.json')
    if sha(parent/'accepted_preflight.json')!=read(parent/'accepted_preflight_identity.json')['preflight_sha256']:raise ValueError('Parent preflight changed')
    source=Path(gate['receipt']).parents[1]/'source'
    if implementation(source)!=old['implementation']:raise ValueError('Parent numerical source changed')
    def compatible_core(base):
        tree=ast.parse((Path(base)/report).read_text())
        functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
        fn=functions['verify_local_overlap']
        loop=next(n for n in fn.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='length')
        return tuple(ast.dump(n,include_attributes=False) for n in (functions['clean'],functions['relation_ledger'],functions['analyze_local_overlap'],loop))
    if compatible_core(source)!=compatible_core(ogpc_root()):return None
    if any(sha(p)!=digest for p,digest in saved['files'].items()):raise ValueError('Parent task artifacts changed')
    features=group/'features'/body/split;feature_meta=read(features/'summary.json')
    if feature_meta['input_sha256']!=old['input_sha256'] or sha(features/'features.pkl')!=feature_meta['features_sha256']:raise ValueError('Parent feature cache changed')
    output=Path(result['output']);audit=read(output/'independent_audit.json')
    if not audit.get('passed') or audit['receipt_sha256']!=sha(output/'receipt.json'):raise ValueError('Parent independent recount is not signed')
    verify_file(output,reuse_audit=True)
    return dict(status='completed',output=str(output),receipt_sha256=sha(output/'receipt.json'),
        origin_request=str(parent),source_group=str(group),origin_kind='verified_equivalent_parent',
        verification='same registered inputs, predicates, ledger producer and analysis dispatch; identical independent recount loop; full artifact hashes verified')


def file_worker(root,cfg,body,split):
    from impls.graphs.trajectory_audit.features import save_features
    from impls.evaluation.trajectory_audit.report import analyze_file,verify_file
    gate=read(root/'accepted_preflight.json') if (root/'accepted_preflight.json').exists() else read(root/'feature_preflight.json')
    if not gate['passed'] or gate['implementation']!=implementation():
        raise ValueError('Statistics implementation differs from its accepted preflight')
    group,scientific,entry=file_group(root,cfg,body,split)
    files={}
    if not entry['exists']:
        result=dict(body=body,split=split,status='missing',reason='Input absent at registration')
    else:
        with locked(group/'analysis.lock'):
            if (group/'config.json').exists() and read(group/'config.json')!=scientific:raise ValueError('Scientific group identity conflict')
            write(group/'config.json',scientific)
            result_path=group/'result.json'
            if not result_path.exists():
                imported=reusable_local_result(root,cfg,body,split,scientific)
                if imported:
                    feature_link=group/'features';target=Path(imported['source_group'])/'features'
                    if not feature_link.exists():feature_link.symlink_to(target,target_is_directory=True)
                    elif feature_link.resolve()!=target.resolve():raise ValueError('Imported feature cache conflicts')
                    write(result_path,imported)
            origin={}
            reused=False
            if result_path.exists():
                prior=read(result_path);destination=Path(prior['output'])
                if sha(destination/'receipt.json')!=prior['receipt_sha256']:raise ValueError('Completed statistics receipt changed')
                verify_file(destination,reuse_audit=True);reused=True
                origin={k:prior[k] for k in ('origin_request','source_group','origin_kind','verification') if k in prior}
            else:
                attempts=sorted(group.glob('attempt_*'));attempt=group/f'attempt_{len(attempts):03d}'
                attempt.mkdir();destination=attempt/'analysis'
                write(attempt/'invocation.json',dict(request=str(root),started=stamp(),pid=os.getpid(),cpu_cores=sorted(os.sched_getaffinity(0)),implementation=implementation()))
                started=time.monotonic()
                try:
                    cuts=None
                    if split=='val':
                        training_group,_,training_input=file_group(root,cfg,body,'train')
                        if training_input['exists']:
                            parent=read(training_group/'result.json');parent_output=Path(parent['output'])
                            if sha(parent_output/'receipt.json')!=parent['receipt_sha256']:raise ValueError('Training-stratum receipt changed')
                            cuts=read(parent_output/'speed_cuts.json')['cuts']
                        else:cuts=[]
                    data=save_features(root,body,split,spacing=cfg['spacing_m'],output_root=group/'features')
                    analyze_file(root,body,split,data,destination,cuts)
                except BaseException as error:
                    write(attempt/'exit.json',dict(status='failed',error=str(error),finished=stamp()));raise
                write(attempt/'exit.json',dict(status='completed',seconds=time.monotonic()-started,finished=stamp(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
                write(result_path,dict(status='completed',output=str(destination),receipt_sha256=sha(destination/'receipt.json'),request=str(root)))
            result=dict(body=body,split=split,status='completed',group=str(group),output=str(destination),reused=reused,receipt_sha256=sha(destination/'receipt.json'),**origin)
            files={str(destination/name):sha(destination/name) for name in ('receipt.json','independent_audit.json','speed_cuts.json')}
            print('COMPLETED',body,split,destination,flush=True)
    write(root/'task_results'/f'audit-file__{body}__{split}.json',dict(result=result,files=files))
    return result


def execution_jobs(inputs):
    from impls.runtime.queue import Job
    ordered=sorted(inputs,key=lambda e:(['point','ant','humanoid'].index(e['body']),['train','val'].index(e['split'])))
    first='audit-file__point__train' if any((e['body'],e['split'])==('point','train') for e in inputs) else None
    jobs=[]
    for entry in ordered:
        args=('audit-file',entry['body'],entry['split']);name='__'.join(args);requires=[]
        if first and name!=first:requires.append(first)
        if entry['split']=='val':requires.append(f"audit-file__{entry['body']}__train")
        jobs.append(Job(args,tuple(dict.fromkeys(requires))))
    return jobs


def execute(root,cfg):
    from impls.runtime.queue import run_wave
    gate=read(root/'accepted_preflight.json')
    if gate['implementation']!=implementation():raise ValueError('Unaccepted numerical source')
    runtime=dict(cfg,worker_command='segment-recurrence',gpu_workers=0,gpu_stages=[],cpu_core_offset=0,
        cpu_cores_per_worker=max(cfg['threads_per_worker'],len(cfg['cpu_cores'])//cfg['cpu_workers']))
    write(root/'dispatch_configuration.json',dict(runtime=runtime,numerical_implementation=implementation(),
        source=str(ogpc_root()),manifest_sha256=sha(ogpc_root()/'manifest.json')))
    jobs=execution_jobs(read(root/'inputs.json'))
    try:run_wave(root,ogpc_root(),jobs,runtime,'CPU trajectory statistics')
    finally:
        results=[]
        for job in jobs:
            path=root/'task_results'/(job.name+'.json')
            if path.exists():results.append(read(path)['result'])
        write(root/'results.json',dict(results=results))
    write(root/'status.json',dict(status='statistics_completed',at=stamp(),completed_files=len(results),planned_files=len(jobs)))


def report(root,cfg):
    from impls.evaluation.trajectory_audit.report import final_report
    return final_report(root,cfg)
