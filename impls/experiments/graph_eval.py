"""Coordinate paired evaluations with frozen policies and graph search."""

import json
import os
from pathlib import Path
import subprocess

from impls.runtime.artifacts import read, sha, stamp, write
from impls.runtime.queue import Job, run_wave, snapshot
from impls.runtime.sources import local_teacher_source


REPO = Path(__file__).resolve().parents[2]


def verify_baseline_checkpoint(record, env, method, seed=0, step=1000000):
    cp = Path(record['checkpoint'])
    flag_path = Path(record['artifacts'])/'flags.json'
    flags = read(flag_path)
    side = read(cp.with_name(f'checkpoint_{step}.json'))
    meta = side['metadata']
    if ((record['env'], record['method'], record['seed']) != (env, method, seed)
            or (flags['env_name'], flags['agent']['agent_name'], flags['seed']) != (env, method, seed)
            or (meta['environment'], meta['code_signature'], meta['seed']) != (env, record['source_signature'], seed)
            or (side['step'], side['bytes'], side['file']) != (step, cp.stat().st_size, cp.name)
            or sha(cp) != side['sha256'] or side['sha256'] != record['checkpoint_sha256']
            or sha(flag_path) != record['flags_sha256']):
        raise ValueError(f'Checkpoint, flags or source identity differs: {record["id"]}')
    return flags


def graph_inventory(cfg):
    """Select the requested weight matrix independently of any earlier evaluation run."""
    expected={(body,method,seed) for body in cfg['bodies'] for method in cfg['methods'] for seed in cfg['seeds']}
    found={}
    for filename in cfg['weight_inventories']:
        path=Path(filename)
        if not path.is_file():
            continue
        for record in read(path)['selected']:
            body=record['env'].split('maze-',1)[0]
            key=(body,record['method'],record['seed'])
            if key not in expected or record['env']!=f'{body}maze-giant-stitch-v0':
                continue
            checkpoint=Path(record['artifacts'])/f"params_{cfg['checkpoint_step']}.pkl"
            side=checkpoint.with_name(f"checkpoint_{cfg['checkpoint_step']}.json")
            if not checkpoint.exists() or not side.exists():
                continue
            candidate=dict(record,checkpoint=str(checkpoint),checkpoint_sha256=read(side)['sha256'],updates=cfg['checkpoint_step'])
            if key in found and found[key]['checkpoint_sha256']!=candidate['checkpoint_sha256']:
                raise ValueError(f'Conflicting verified weights need an explicit inventory choice: {key}')
            found[key]=candidate
    missing=sorted(expected-found.keys())
    if missing and cfg['training_search_roots']:
        from impls.experiments.policy_training.batch import historical_giant_dataset_identity as dataset_identity, discover_stitch_checkpoints
        data={body:dataset_identity(Path(cfg['raw_directory']),body) for body in cfg['bodies']}
        discovered,rejections,_=discover_stitch_checkpoints(cfg['training_search_roots'],data,cfg['methods'],cfg['bodies'],cfg['seeds'])
        if any('Conflicting verified checkpoints' in reason for values in rejections.values() for reason in values):
            raise ValueError(f'Conflicting discovered weight identities: {rejections}')
        for record in discovered.values():
            body=record['env'].split('maze-',1)[0];key=(body,record['method'],record['seed'])
            checkpoint=Path(record['artifacts'])/f"params_{cfg['checkpoint_step']}.pkl"
            side=checkpoint.with_name(f"checkpoint_{cfg['checkpoint_step']}.json")
            if key not in found and checkpoint.exists() and side.exists():
                found[key]=dict(record,checkpoint=str(checkpoint),checkpoint_sha256=read(side)['sha256'],updates=cfg['checkpoint_step'])
        missing=sorted(expected-found.keys())
    if missing:
        raise ValueError(f'Missing requested Stitch checkpoints at step {cfg["checkpoint_step"]}: {missing}')
    records=[]
    for body,method,seed in sorted(expected):
        record=found[body,method,seed]
        verify_baseline_checkpoint(record,record['env'],method,seed,cfg['checkpoint_step'])
        local_teacher_source(record)
        records.append(record)
    return records


def register_graph(root, configuration):
    from impls.runtime.configuration import resolve
    from impls.runtime import groups
    from impls.experiments.policy_training.batch import historical_giant_dataset_identity as dataset_identity
    from impls.experiments.graph_inputs import prepare_variant
    from impls.evaluation.graph_eval.tasks import prepare_configured_bank

    cfg=resolve(configuration)
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('PYOPENGL_PLATFORM', os.environ['MUJOCO_GL'])
    root=Path(root).resolve();cfg['run_root']=str(root)
    groups.ensure_campaign_root(root)
    records=graph_inventory(cfg)
    data={body:dataset_identity(Path(cfg['raw_directory']),body) for body in cfg['bodies']}
    with groups.submission(root) as request:
        write(request/'config.json',cfg)
        bank=prepare_configured_bank(request,cfg)
        if cfg['reference_root'] is not None:
            parent=read(Path(cfg['reference_root'])/'official_bank.json')
            original={(row['task'],row['episode']):row for row in parent['banks']['official']}
            for row in bank['banks']['official']:
                old=original.get((row['task'],row['episode']))
                if old is None or any(row[k]!=old[k] for k in ('env_seed','actor_seed','init_ij','goal_ij')):
                    raise ValueError('Configured task seed or allocation differs from the requested reference cohort')
        graphs={}
        for body in cfg['bodies']:
            for condition in cfg['conditions']:
                if condition['controller']=='exact_graph':
                    graphs[f'{body}/{condition["id"]}']=prepare_variant(Path(cfg['groups_root'])/'graphs',body,condition,data[body]['train'])
        tasks=[]
        implementation={name:sha(REPO/name) for name in
            ('impls/agents/frozen.py','impls/evaluation/graph_eval/tasks.py',
             'impls/evaluation/physics.py','impls/evaluation/rollouts.py',
             'impls/controllers/graph.py','impls/graphs/empirical.py','impls/graphs/paths.py')}
        for record in records:
            body=record['env'].split('maze-',1)[0];method=record['method'];seed=record['seed']
            flags=read(Path(record['artifacts'])/'flags.json')
            cohort=bank['cohorts'][body+'maze/official']
            for condition in cfg['conditions']:
                graph=graphs.get(f'{body}/{condition["id"]}')
                scientific=dict(kind='graph_evaluation',body=body,method=method,
                    policy=dict(environment=record['env'],agent=flags['agent'],source_signature=record['source_signature'],
                                checkpoint_step=cfg['checkpoint_step']),
                    condition={k:v for k,v in condition.items() if k!='id'},
                    construction_id=graph['construction_id'] if graph else None,
                    cohort={k:v for k,v in cohort.items() if k!='file'},
                    implementation=implementation,platform='cpu',temperature=0.)
                group=groups.register(cfg['groups_root'],scientific,[seed],request=str(request))
                ident='__'.join((body,method,str(seed),condition['id']))
                tasks.append(dict(id=ident,body=body,method=method,seed=seed,model=record,
                                  condition=condition,graph=graph,group=group,episodes=cohort['resets']))
        write(request/'inventory.json',dict(selected=records))
        write(request/'tasks.json',dict(tasks=tasks))
        write(request/'graphs.json',graphs)
        (request/'plan.md').write_bytes(Path(cfg['design']).read_bytes())
        write(request/'protocol.json',dict(schema_version=2,study_kind='graph_evaluation',registered_at=stamp(),
            source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
            files={name:sha(request/name) for name in ('config.json','tasks.json','inventory.json','graphs.json','official_bank.json','plan.md')}))
        write(request/'status.json',dict(status='registered',planned=len(tasks),episodes=sum(t['episodes'] for t in tasks)))
    print(f'Registered {len(records)} weights and {len(tasks)} graph conditions at {request}',flush=True)
    return request


def graph_worker(root, stage, task_id):
    from impls.runtime import groups
    from impls.evaluation.graph_eval.tasks import evaluate
    from impls.graphs.empirical import load_variant

    root,cfg=groups.registered_request(root)
    if stage not in ('probe-graph','eval-graph'):
        raise ValueError(f'Unknown configured graph worker stage: {stage}')
    task,=[t for t in read(root/'tasks.json')['tasks'] if t['id']==task_id]
    scientific=groups.verify(task['group'])
    from impls.runtime.sources import ogpc_root
    executing=ogpc_root()
    if any(sha(executing/name)!=digest for name,digest in scientific['implementation'].items()):
        raise ValueError('Executing evaluation code differs from the registered implementation')
    probe=stage=='probe-graph'
    base=root/'preflight'/task_id if probe else Path(task['group']['path'])/f"seed_{task['seed']:03d}"
    base.mkdir(parents=True,exist_ok=True)
    with groups.locked(base/'evaluation.lock'):
        result=base/'result.json'
        if not probe and result.exists():
            try:
                previous=groups.verify_result(result)
                if previous['checkpoint_sha256']!=task['model']['checkpoint_sha256']:
                    raise ValueError('Existing seed result uses a different checkpoint')
            except (ValueError,OSError,KeyError) as error:
                if cfg['mode']=='reuse':
                    raise
                rejected=base/'rejected_results';rejected.mkdir(exist_ok=True)
                result.rename(rejected/f'receipt_{len(list(rejected.glob("receipt_*.json"))):03d}.json')
                write(base/'invalid_result.json',dict(at=stamp(),error=str(error)))
            else:
                if cfg['mode'] in ('resume','reuse') or previous['request']==str(root):
                    return _graph_task_receipt(root,stage,task,dict(previous,reused=True))
        if not probe and cfg['mode']=='reuse':
            raise ValueError(f'No verified evaluation to reuse: {task_id}')
        attempts=sorted(base.glob('attempt_*'))
        attempt=base/f'attempt_{len(attempts):03d}';attempt.mkdir()
        graph=load_variant(task['graph'],task['condition']) if task['graph'] else None
        summary=evaluate(root,task['model'],'official',attempt,preflight=probe,graph=graph,condition_spec=task['condition'])
        record=dict(status='completed',request=str(root),attempt=str(attempt),summary=str(attempt/'summary.json'),
                    checkpoint=task['model']['checkpoint'],checkpoint_sha256=task['model']['checkpoint_sha256'],
                    group_config_id=task['group']['config_id'],seed=task['seed'],reused=False,
                    successes=summary['successes'],episodes=summary['episodes'],
                    execution_source=str(executing),execution_manifest_sha256=sha(executing/'manifest.json'))
        files=[attempt/'summary.json',attempt/'records.json',attempt/'trajectories.npz',Path(task['model']['checkpoint'])]
        if graph is not None:files.append(attempt/'graph_trace.npz')
        if not probe:
            record=groups.publish_result(base,record,files)
        else:
            record['verified_files']={str(path):sha(path) for path in files}
            write(result,record)
        _graph_task_receipt(root,stage,task,record)


def _graph_task_receipt(root, stage, task, record):
    write(root/'task_results'/('__'.join((stage,task['id']))+'.json'),
          dict(task_id=task['id'],result=record,files=record['verified_files']))


def execute_graph(root, *, preflight_only=False):
    from impls.runtime import groups
    from impls.evaluation.graph_eval.report import configured_report

    root,cfg=groups.registered_request(root)
    with groups.locked(root/'dispatch.lock'):
        source=snapshot(root)
        runtime=dict(cfg,worker_command='study',gpu_workers=0,gpu_stages=[])
        tasks=read(root/'tasks.json')['tasks']
        for task in tasks:
            scientific=groups.verify(task['group'])
            if any(sha(source/name)!=digest for name,digest in scientific['implementation'].items()):
                raise ValueError('Evaluation code changed after registration; prepare a new submission')
        probes=[Job(('probe-graph',task['id'])) for task in tasks]
        run_wave(root,source,probes,runtime,'configured graph preflight')
        # Read the actual first-step policy command, checkpoint and shared physical start.
        pairs={}
        for task in tasks:
            receipt=read(root/'task_results'/('__'.join(('probe-graph',task['id']))+'.json'))
            summary=read(receipt['result']['summary'])
            row,=read(Path(receipt['result']['summary']).parent/'records.json')
            if (summary['condition_spec']!=task['condition'] or summary['checkpoint_sha256']!=task['model']['checkpoint_sha256']
                    or not summary['preflight']):
                raise ValueError('Graph preflight used an unexpected effective configuration or checkpoint')
            identity=(row['paired_physics_sha256'],row['goal'],row['env_seed'],row['actor_seed'])
            key=(task['body'],task['method'],task['seed'])
            if pairs.setdefault(key,identity)!=identity:
                raise ValueError('Graph conditions did not share their physical initial state and random streams')
        write(root/'preflight.json',dict(passed=True,conditions=len(tasks),pairs=len(pairs),
              source_manifest_sha256=sha(source/'manifest.json'),task_sha256=sha(root/'tasks.json')))
        if preflight_only:
            write(root/'status.json',dict(status='preflight_completed',conditions=len(tasks)))
            return
        jobs=[Job(('eval-graph',task['id'])) for task in tasks]
        run_wave(root,source,jobs,runtime,'configured paired graph evaluation')
        configured_report(root)


def graph_main(action, root, *, config=None, job=None, phase=None):
    from impls.runtime import groups

    if action=='prepare':
        register_graph(root,config)
        return
    root,cfg=groups.registered_request(root)
    if action=='status':print((root/'status.json').read_text())
    elif action=='worker':graph_worker(root,*json.loads(job))
    elif action in ('preflight','execute'):
        if phase not in (None,'preflight','eval'):
            raise ValueError(f'Unsupported graph evaluation phase: {phase}')
        try:
            execute_graph(root,preflight_only=action=='preflight' or phase=='preflight')
        except BaseException as error:
            write(root/'status.json',dict(status='interrupted',error=str(error),at=stamp()))
            raise
    elif action=='report':
        from impls.evaluation.graph_eval.report import configured_report
        configured_report(root)
    else:raise ValueError(f'Unsupported graph action: {action}')
