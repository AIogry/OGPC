"""Frozen task-scale evaluation and matched native baseline training campaigns."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

from impls.runtime.queue import Job, run_wave, snapshot
from impls.runtime.locks import dispatcher_lock
from impls.runtime.artifacts import baseline_artifact, read, sha, stamp, write
from impls.runtime.sources import local_teacher_source

REPO = Path(__file__).resolve().parents[2]
EXTENSION = 'giant_stitch_scale_extension'
EXACT_G4 = 'giant_stitch_exact_g4'
SCALE_BANKS = ('medium', 'half_medium', 'quarter_medium')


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
        from impls.experiments.baseline_training import historical_giant_dataset_identity as dataset_identity, discover_stitch_checkpoints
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
    from impls.experiments.baseline_training import historical_giant_dataset_identity as dataset_identity
    from impls.experiments.graph_inputs import prepare_variant
    from impls.evaluation.giant_tasks import prepare_configured_bank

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
            ('impls/agents/frozen.py','impls/evaluation/giant_tasks.py','impls/evaluation/rollouts.py',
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


def graph_worker(root, stage, task_id):
    from impls.runtime import groups
    from impls.evaluation.giant_tasks import evaluate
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
    from impls.evaluation.giant_graph_report import configured_report

    root,cfg=groups.registered_request(root)
    with groups.locked(root/'dispatch.lock'):
        source=snapshot(root)
        runtime=dict(cfg,worker_command='baseline-study',gpu_workers=0,gpu_stages=[])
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
        from impls.evaluation.giant_graph_report import configured_report
        configured_report(root)
    else:raise ValueError(f'Unsupported graph action: {action}')


def extension_inputs(root, cfg):
    """Register the old bytes and explicitly allocate every reusable or new evaluation."""
    from impls.evaluation.baseline_campaign_report import check_pairing, load_evaluation, verify_context

    local = Path(cfg['local_root'])
    stitch = Path(cfg['stitch_root'])
    for parent, kind in [(local, 'giant_scale'), (stitch, 'stitch_baselines')]:
        if checked_config(parent)['study_kind'] != kind or read(parent/'status.json')['status'] != 'completed':
            raise ValueError(f'Incomplete or unexpected parent campaign: {parent}')
    local_audit = read(local/'analysis/completion_audit.json')
    stitch_audit = read(stitch/'analysis/completion_audit.json')
    for parent, audit, hash_key in [(local, local_audit, 'root_protocol_sha256'),
                                    (stitch, stitch_audit, 'protocol_sha256')]:
        if sha(parent/'FINDINGS.md') != audit['report_sha256'] or sha(parent/'protocol.json') != audit[hash_key]:
            raise ValueError(f'Parent protocol or report differs from completed audit: {parent}')
    if sha(stitch/'stitch_inventory.json') != stitch_audit['stitch_inventory_sha256']:
        raise ValueError('Parent Stitch checkpoint inventory differs from its completed audit')
    bank_file = local/'task_bank.json'
    parent_bank = read(bank_file)
    if sha(bank_file) != stitch_audit['medium_bank_sha256'] or parent_bank['protocol_sha256'] != local_audit['root_protocol_sha256']:
        raise ValueError('Parent campaigns disagree on the frozen Medium bank')
    for bank in SCALE_BANKS[:2]:
        spec = cfg['banks'][bank]
        cases = parent_bank['banks'][bank]
        counts = Counter(str(int(case['grid_distance_m'])) for case in cases)
        if counts != spec['counts'] or parent_bank['limits'][bank] != spec['max_steps']:
            raise ValueError(f'Registered distances or caps differ for {bank}')

    parent_inventories = {domain: {record['id']: record for record in read(parent/name)['selected']}
                          for domain, parent, name in [('navigate', local, 'inventory.json'),
                                                        ('stitch', stitch, 'stitch_inventory.json')]}
    paired_parent = {record['id']: record for record in read(stitch/'inventory.json')['selected']}
    if cfg['seeds'] != [0] or len(cfg['methods']) != 9 or set(cfg['bodies']) != {'point', 'ant', 'humanoid'}:
        raise ValueError('Giant three-scale comparison requires nine methods and only seed 0 for each body')
    records, jobs, data = [], [], {}
    parent_files = [bank_file]
    for parent in (local, stitch):
        parent_files.extend(parent/name for name in ('config.json', 'inventory.json', 'protocol.json', 'FINDINGS.md',
                                                      'analysis/completion_audit.json', 'analysis/result_sources.csv'))
    parent_files.extend(stitch/name for name in ('stitch_inventory.json', 'training_plan.json', 'analysis/paired.csv',
                                                 'official_bank.json'))
    refs = {}
    for body in cfg['bodies']:
        for method in cfg['methods']:
            paired = {}
            for domain, parent in [('navigate', local), ('stitch', stitch)]:
                env = f'{body}maze-giant-{domain}-v0'
                ident = f'{method}__{env}__s0'
                record = parent_inventories[domain][ident]
                if domain == 'navigate' and record != paired_parent[ident]:
                    raise ValueError(f'Navigate checkpoint identity differs across parent runs: {ident}')
                flags = verify_baseline_checkpoint(record, env, method)
                directory = Path(flags['dataset_dir']).resolve()
                if env not in data:
                    data[env] = {}
                    for subset, suffix in [('train', ''), ('validation', '-val')]:
                        f = directory/(env+suffix+'.npz')
                        info = dict(path=str(f), sha256=sha(f), bytes=f.stat().st_size)
                        if domain == 'stitch' and any(info[k] != record['dataset_identity'][subset][k] for k in info):
                            raise ValueError(f'Data changed since the Stitch training registration: {f}')
                        data[env][subset] = info
                if Path(data[env]['train']['path']).parent != directory:
                    raise ValueError(f'Dataset directory conflicts for {env}')
                records.append(record)
                for bank in SCALE_BANKS:
                    result = parent/'evaluations'/ident/bank/'result.json'
                    reuse = bank != 'quarter_medium' and result.is_file()
                    if bank == 'medium' and not reuse:
                        raise ValueError(f'Missing required Medium result: {result}')
                    if reuse:
                        ev = load_evaluation(parent, record, bank)
                        verify_context(ev, local)
                        check_pairing([refs.setdefault((body, bank), ev), ev], match_reset=True)
                        paired.setdefault(bank, []).append(ev)
                    jobs.append(dict(model_id=ident, bank=bank, reused=reuse,
                                     source_root=str(parent if reuse else root),
                                     result_sha256=sha(result) if reuse else None, episodes=100))
            for evals in paired.values():
                check_pairing(evals, match_reset=True)
    if len({r['id'] for r in records}) != 54 or len(jobs) != 162:
        raise ValueError('Incomplete Giant three-scale grid')
    reuse = sum(job['episodes'] for job in jobs if job['reused'])
    allocation = dict(jobs=jobs, new_episodes=16200-reuse, reused_episodes=reuse)
    parents = dict(navigate=str(local), stitch=str(stitch), inputs={str(p):sha(p) for p in parent_files},
                   datasets=data)
    return records, allocation, parents


def exact_g4_inputs(root, cfg):
    from impls.evaluation.baseline_campaign_report import load_evaluation, verify_context

    parent = Path(cfg['stitch_root'])
    if checked_config(parent)['study_kind'] != 'stitch_baselines' or read(parent/'status.json')['status'] != 'completed':
        raise ValueError(f'Incomplete or unexpected Stitch parent: {parent}')
    audit = read(parent/'analysis/completion_audit.json')
    for name, field in [('stitch_inventory.json', 'stitch_inventory_sha256'), ('FINDINGS.md', 'report_sha256'),
                        ('protocol.json', 'protocol_sha256'), ('official_bank.json', 'official_bank_sha256'),
                        ('training_plan.json', 'training_plan_sha256')]:
        if sha(parent/name) != audit[field]:
            raise ValueError(f'Parent differs from completed audit: {parent/name}')
    official = read(parent/'official_bank.json')
    cases = official['banks']['official']
    actual_allocation = {(case['task'],case['episode']) for case in cases}
    if (len(cases) != 100 or actual_allocation != {(i,e) for i in range(1,6) for e in range(660,680)}
            or official['limits']['official'] != {'pointmaze':1000,'antmaze':1000,'humanoidmaze':4000}):
        raise ValueError('Parent official cohort differs from the registered five-task protocol')
    if (cfg['seeds'] not in ([0], [0, 1, 2]) or len(set(cfg['methods'])) != 9 or set(cfg['bodies']) != {'point','ant','humanoid'}
            or (cfg['lookahead_m'], cfg['graph_bin_m'], cfg['attach_limit_m']) != (4., .5, 1.)):
        raise ValueError('Incorrect model grid or graph parameters for EXACT_G4')
    records = read(parent/'stitch_inventory.json')['selected']
    expected = {f'{m}__{b}maze-giant-stitch-v0__s0' for b in cfg['bodies'] for m in cfg['methods']}
    if len(records) != 27 or {r['id'] for r in records} != expected:
        raise ValueError('Expected all 27 Stitch seed 0 weights')
    datasets = read(parent/'training_plan.json')['dataset_identity']
    for body in cfg['bodies']:
        d = datasets[body]['train']
        path = Path(d['path'])
        if path.name != f'{body}maze-giant-stitch-v0.npz' or path.stat().st_size != d['bytes'] or sha(path) != d['sha256']:
            raise ValueError(f'Graph training data changed: {path}')
    jobs, previous_inputs = [], {}
    graph_hashes = None
    slots = None
    if cfg['seeds'] != [0]:
        from impls.experiments.baseline_training import discover_stitch_checkpoints

        previous = Path(cfg['exact_parent'])
        old_cfg = checked_config(previous)
        old_audit = read(previous/'analysis/independent_replay.json')
        if (old_cfg['study_kind'] != EXACT_G4 or old_cfg['seeds'] != [0]
                or Path(old_cfg['stitch_root']) != parent or read(previous/'status.json')['status'] != 'completed'
                or old_audit['status'] != 'passed' or old_audit['bank_sha256'] != sha(parent/'official_bank.json')):
            raise ValueError('Expected a completed seed 0 EXACT_G4 comparison with the same official cohort')
        graph_hashes = old_audit['graph_manifest_sha256']
        previous_inputs = {str(previous/name):sha(previous/name) for name in
            ('config.json','inventory.json','protocol.json','allocation.json','preflight.json',
             'analysis/independent_replay.json','analysis/graph_audit.json','FINDINGS.md')}
        for body in cfg['bodies']:
            manifest = previous/'inputs'/body/'summary.json'
            digest = sha(manifest)
            if digest != graph_hashes[body] or read(manifest)['training_file'] != datasets[body]['train']:
                raise ValueError(f'Frozen graph manifest changed for {body}')
            previous_inputs[str(manifest)] = digest
        found, rejections, search = discover_stitch_checkpoints(
            cfg['training_search_roots'], datasets, cfg['methods'], cfg['bodies'], cfg['seeds'][1:])
        records.extend(found.values())
        available = {record['id'] for record in records}
        grid = []
        for body in cfg['bodies']:
            for method in cfg['methods']:
                for seed in cfg['seeds']:
                    ident = f'{method}__{body}maze-giant-stitch-v0__s{seed}'
                    rejected = rejections.get(ident, [])
                    state = 'verified' if ident in available else 'rejected' if rejected else 'missing'
                    reason = ('; '.join(rejected) if rejected else 'No matching Giant-Stitch million-step weight and completion receipt in scanned roots')
                    grid.append(dict(body=body,method=method,seed=seed,model_id=ident,status=state,
                                     reason=None if state=='verified' else reason))
        slots = dict(slots=grid, expected=len(grid), verified=len(available), search=search)
    for record in records:
        env = record['env']
        body = env.split('maze-')[0]
        if (record['seed'] not in cfg['seeds'] or record['updates'] != 1_000_000
                or record['status'] != 'completed' or record['dataset_identity'] != datasets[body]):
            raise ValueError(f'Unexpected training identity: {record["id"]}')
        flags = verify_baseline_checkpoint(record, env, record['method'], record['seed'])
        if Path(flags['dataset_dir']).resolve() != Path(datasets[body]['train']['path']).resolve().parent:
            raise ValueError(f'Checkpoint does not use the registered dataset location: {record["id"]}')
        for condition in ('NATIVE','EXACT_G4'):
            location = parent if condition=='NATIVE' else Path(cfg['exact_parent']) if graph_hashes else None
            reuse_error, digest = None, None
            if location is not None:
                subdir = 'official' if condition=='NATIVE' else 'exact_g4'
                receipt = location/'evaluations'/record['id']/subdir/'result.json'
                try:
                    existing = load_evaluation(location, record, 'official', condition=condition)
                    verify_context(existing, parent)
                    if condition=='EXACT_G4' and existing.summary['graph_manifest_sha256'] != graph_hashes[body]:
                        raise ValueError('Previously scored graph differs from the frozen graph')
                    digest = sha(receipt)
                except (ValueError, OSError, KeyError, IndexError) as error:
                    reuse_error = f'{type(error).__name__}: {error}'
            jobs.append(dict(model_id=record['id'],bank='official',condition=condition,reused=digest is not None,
                             source_root=str(location if digest else root),result_sha256=digest,episodes=100,
                             reuse_failure=reuse_error))
    reuse = sum(job['episodes'] for job in jobs if job['reused'])
    parents = dict(stitch_root=str(parent),datasets=datasets,inputs={str(parent/name):sha(parent/name)
        for name in ('protocol.json','config.json','inventory.json','stitch_inventory.json','training_plan.json',
                     'official_bank.json','official_historical_usage.json','analysis/completion_audit.json')})
    parents['inputs'].update(previous_inputs)
    if graph_hashes is not None:
        parents['exact_parent'] = cfg['exact_parent']
        parents['graph_manifest_sha256'] = graph_hashes
    return records, dict(jobs=jobs,new_episodes=200*len(records)-reuse,reused_episodes=reuse), parents, slots


def register(root, config):
    cfg = read(config)
    if cfg.get('training_only'):
        return register_stitch_training(root, cfg)
    stitch = cfg['study_kind']=='stitch_baselines'
    extension = cfg['study_kind']==EXTENSION
    exact = cfg['study_kind']==EXACT_G4
    if stitch:
        cfg = {**read(REPO/cfg['local_config']),**cfg}
        cfg['local_root'] = str((REPO/cfg['local_root']).resolve())
    if extension:
        for key in ('local_root', 'stitch_root'):
            cfg[key] = str((REPO/cfg[key]).resolve())
        records, allocation, parents = extension_inputs(root, cfg)
        inventory = dict(selected=records, parents={key:parents[key] for key in ('navigate','stitch')})
    elif exact:
        cfg['stitch_root'] = str((REPO/cfg['stitch_root']).resolve())
        if 'exact_parent' in cfg:
            cfg['exact_parent'] = str((REPO/cfg['exact_parent']).resolve())
        records, allocation, parents, slots = exact_g4_inputs(root, cfg)
        inventory = dict(selected=records, source=cfg['stitch_root'])
    else:
        archive = baseline_artifact(cfg['inventory'])
        known = read(archive)['selected']
        records = []
        for body in cfg['bodies']:
            for method in cfg['methods']:
                for seed in cfg['seeds']:
                    name = f'{method}__{body}maze-giant-navigate-v0__s{seed}'
                    r, = [item for item in known if item['id']==name]
                    cp = Path(r['checkpoint'])
                    flags = Path(r['artifacts'])/'flags.json'
                    metadata = read(cp.with_name('checkpoint_1000000.json'))
                    f = read(flags)
                    if (sha(cp)!=r['checkpoint_sha256'] or sha(flags)!=r['flags_sha256']
                        or metadata['sha256']!=r['checkpoint_sha256']
                        or (f['env_name'],f['seed'],f['agent']['agent_name'])!=(r['env'],seed,method)):
                        raise ValueError(f'Checkpoint identity does not match {name}')
                    records.append(r)
        inventory = dict(selected=records,source=str(archive),sha256=sha(archive))
    unique_sources = {r['source_signature']:r for r in records}
    for r in unique_sources.values():
        local_teacher_source(r)
    root.mkdir(parents=True,exist_ok=False)
    cfg['run_root'] = str(root)
    cfg['worker_command'] = 'baseline-study'
    if stitch:
        cfg.update(gpu_stages=['profile','train'],exclusive_gpu_body='humanoid')
    write(root/'config.json',cfg)
    shutil.copy2(REPO/cfg['design'],root/'plan.md')
    write(root/'inventory.json',inventory)
    protocol = dict(
        registered_at=stamp(),study_kind=cfg['study_kind'],plan_sha256=sha(root/'plan.md'),
        config_sha256=sha(root/'config.json'),inventory_sha256=sha(root/'inventory.json'),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        checkpoint_step=1000000,bootstrap_replicates=cfg['bootstrap_replicates'])
    registration = dict(status='registered',at=stamp(),verified_checkpoints=len(records))
    if extension or exact:
        write(root/'allocation.json',allocation)
        write(root/'parents.json',parents)
        for name in ('allocation','parents'):
            protocol[f'{name}_sha256'] = sha(root/f'{name}.json')
        registration.update({key:allocation[key] for key in ('new_episodes','reused_episodes')})
    if exact and slots is not None:
        write(root/'slots.json',slots)
        protocol['slots_sha256'] = sha(root/'slots.json')
        registration.update(expected_slots=slots['expected'],unverified_slots=slots['expected']-slots['verified'])
        inputs = root/'inputs'
        inputs.mkdir()
        for body in cfg['bodies']:
            (inputs/body).symlink_to(Path(cfg['exact_parent'])/'inputs'/body, target_is_directory=True)
    write(root/'protocol.json',protocol)
    write(root/'status.json',registration)
    print(f'Registered {root} with {len(records)} verified input checkpoints.',flush=True)


def checked_config(root):
    protocol = read(root/'protocol.json')
    checks = [('plan.md','plan_sha256'),('config.json','config_sha256'),('inventory.json','inventory_sha256')]
    if protocol['study_kind'] in (EXTENSION, EXACT_G4):
        checks.extend((f'{name}.json',f'{name}_sha256') for name in ('allocation','parents'))
    if 'slots_sha256' in protocol:
        checks.append(('slots.json','slots_sha256'))
    if protocol.get('training_only'):
        checks.extend((f'{name}.json',f'{name}_sha256') for name in ('tasks','training_plan','device_registration'))
    for name,field in checks:
        if sha(root/name)!=protocol[field]:
            raise ValueError(f'Registered {name} changed')
    return read(root/'config.json')


def training_devices(indices):
    """Resolve physical indices and record host-visible memory and CUDA clients."""
    devices = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.free',
        '--format=csv,noheader,nounits'],text=True)
    clients = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory',
        '--format=csv,noheader,nounits'],text=True)
    visible = {}
    for line in devices.splitlines():
        index, uuid, used, free = (field.strip() for field in line.split(','))
        visible[int(index)] = dict(index=int(index),uuid=uuid,memory_used_mib=int(used),
                                   memory_free_mib=int(free),compute=[])
    result = [visible[index] for index in indices]
    for line in clients.splitlines():
        uuid,pid,memory = (field.strip() for field in line.split(','))
        for card in result:
            if uuid == card['uuid']:
                status = Path(f'/proc/{pid}/status')
                try:
                    rss = next((int(s.split()[1]) for s in status.read_text().splitlines() if s.startswith('VmRSS:')),None)
                except OSError:
                    rss = None
                card['compute'].append(dict(pid=int(pid),memory_mib=int(memory) if memory.isdigit() else None,rss_kib=rss))
    memory = next(int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    return dict(at=stamp(),memory_available_kib=memory,devices=result)


def register_stitch_training(root, cfg):
    from impls.experiments.baseline_training import FINAL, prepare, training_command

    if (cfg['study_kind']!='stitch_baselines' or cfg['seeds']!=[1,2] or cfg['physical_gpus']!=[0,1]
            or cfg['gpu_workers']!=2 or set(cfg['bodies'])!={'point','ant','humanoid'}
            or set(cfg['methods'])!={'gcbc','gciql','gcivl'} or len(cfg['bodies'])!=3 or len(cfg['methods'])!=3):
        raise ValueError('Expected the three-body, three-method, two-seed training matrix on physical GPU 0 and 1')
    parent = (REPO/cfg['training_parent']).resolve()
    source_plan = parent/'training_plan.json'
    if (checked_config(parent)['seeds']!=[0] or read(parent/'status.json')['status']!='completed'
            or sha(source_plan)!=read(parent/'analysis/completion_audit.json')['training_plan_sha256']):
        raise ValueError('The previous Giant-Stitch training plan does not match its completed audit')
    device_registration = training_devices(cfg['physical_gpus'])
    cfg.update(run_root=str(root),training_parent=str(parent),worker_command='baseline-study',
               gpu_stages=['profile','train'],gpu_uuids=[d['uuid'] for d in device_registration['devices']])
    root.mkdir(parents=True,exist_ok=False)
    write(root/'config.json',cfg)
    shutil.copy2(REPO/cfg['design'],root/'plan.md')
    write(root/'inventory.json',dict(selected=[],template_plan=str(source_plan),template_plan_sha256=sha(source_plan)))
    write(root/'device_registration.json',device_registration)
    prepare(root,cfg['bodies'],cfg['methods'],cfg['raw_directory'],seeds=cfg['seeds'],source_plan=source_plan)
    tasks = []
    for body in cfg['bodies']:
        for method in cfg['methods']:
            for seed in cfg['seeds']:
                env = f'{body}maze-giant-stitch-v0'
                commands = []
                for index, uuid in zip(cfg['physical_gpus'],cfg['gpu_uuids']):
                    command,cwd,runtime = training_command(root,body,method,seed,gpu=uuid,gpu_index=index)
                    if (f'--seed={seed}' not in command or f'--train_steps={FINAL}' not in command
                            or runtime['CUDA_VISIBLE_DEVICES']!=uuid
                            or any(x.startswith(('--restore_path=','--restore_epoch=')) for x in command)):
                        raise ValueError(f'Unexpected fresh-training command for {env}/{method}/seed {seed}')
                    commands.append(dict(physical_gpu=index,gpu_uuid=uuid,command=command,cwd=str(cwd)))
                tasks.append(dict(id=f'{method}__{env}__s{seed}',body=body,method=method,seed=seed,
                                  env=env,updates=FINAL,initial_commands=commands))
    if len({t['id'] for t in tasks}) != 18:
        raise ValueError('Expected 18 distinct fresh-training jobs')
    write(root/'tasks.json',dict(tasks=tasks,planned_updates=18*FINAL))
    hashes = {f'{name}_sha256':sha(root/f'{name}.json') for name in
              ('config','inventory','tasks','training_plan','device_registration')}
    write(root/'protocol.json',dict(registered_at=stamp(),study_kind=cfg['study_kind'],training_only=True,
          plan_sha256=sha(root/'plan.md'),checkpoint_step=FINAL,
          source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),**hashes))
    write(root/'status.json',dict(status='registered',at=stamp(),planned=18,completed=0,planned_updates=18*FINAL))
    print(f'Registered {root} with {len(tasks)} fresh Giant-Stitch training jobs.',flush=True)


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


@contextmanager
def measure_gpu(root,cfg,attempt):
    stop=threading.Event()
    samples=[]
    def run():
        while not stop.is_set():
            try:
                gpu = subprocess.check_output(['nvidia-smi','--id='+cfg['gpu_uuid'],
                    '--query-gpu=memory.used,memory.free','--format=csv,noheader,nounits'],text=True)
                used,free = map(int,gpu.strip().split(','))
                compute = subprocess.check_output(['nvidia-smi','--id='+cfg['gpu_uuid'],
                    '--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
                owners = []
                for line in compute.splitlines():
                    fields=line.split(',')
                    if len(fields)==2 and fields[0].strip().isdigit():
                        pid=int(fields[0])
                        stat=Path(f'/proc/{pid}/status')
                        try:
                            rss=next((int(s.split()[1]) for s in stat.read_text().splitlines() if s.startswith('VmRSS:')),None)
                        except OSError:
                            rss=None
                        owners.append(dict(pid=pid,memory_mib=fields[1].strip(),rss_kib=rss))
                memory = next(int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
                samples.append(dict(at=stamp(),gpu_used_mib=used,gpu_free_mib=free,memory_available_kib=memory,compute=owners))
            except (OSError,ValueError,subprocess.SubprocessError) as error:
                samples.append(dict(at=stamp(),error=str(error)))
            stop.wait(2)
    t = threading.Thread(target=run,daemon=True)
    t.start()
    try:
        yield
    finally:
        stop.set()
        t.join()
        write(attempt/'gpu_telemetry.json',samples)


def train_campaign(root,cfg):
    from impls.experiments.baseline_training import prepare

    prepare(root,cfg['bodies'],cfg['methods'],cfg['raw_directory'])
    source,attempt = stage_source(root,'training')
    preflight = [Job(('profile','humanoid','coghp')),Job(('profile','ant','crl'))]
    gate = root/'preflight/double_process.json'
    if not gate.exists():
        with measure_gpu(root,cfg,attempt):
            run_wave(root,source,preflight,cfg,'two-process GPU0 preflight')
        samples = read(attempt/'gpu_telemetry.json')
        pids = set()
        for job in preflight:
            folder = root/'workers'/job.name
            p = folder/read(folder/'completed.json')['attempt']/'invocation.json'
            pids.add(read(p)['pid'])
        # The Python study worker execs a trainer as a child; its PID and the native
        # worker PID are both saved. This check requires simultaneous GPU clients.
        for job in preflight:
            _,body,method = job.args
            for f in (root/'preflight'/body/method).glob('attempt_*/worker.json'):
                pids.add(read(f)['pid'])
        overlap = [s for s in samples if len(pids & {p['pid'] for p in s.get('compute',[])})>=2]
        if not overlap:
            raise RuntimeError('No concurrent training clients were captured in the GPU0 preflight telemetry')
        write(gate,dict(passed=True,at=stamp(),report=str(attempt/'gpu_telemetry.json'),pids=sorted(pids),
            overlap_samples=len(overlap),peak_gpu_used_mib=max(s['gpu_used_mib'] for s in overlap),
            peak_combined_trainer_rss_kib=max(sum((p['rss_kib'] or 0) for p in s['compute'] if p['pid'] in pids) for s in overlap),
            min_host_available_kib=min(s['memory_available_kib'] for s in overlap)))
    jobs = [Job(('train',body,method)) for method in cfg['methods'] for body in ('humanoid','point','ant')]
    run_wave(root,source,jobs,cfg,'Giant-Stitch million-update training')
    write(root/'training_complete.json',dict(at=stamp(),jobs=len(jobs)))
    write(root/'status.json',dict(status='training_completed',at=stamp(),jobs=len(jobs)))


def idle_registered_devices(cfg):
    sample = training_devices(cfg['physical_gpus'])
    devices = sample['devices']
    if [d['uuid'] for d in devices] != cfg['gpu_uuids']:
        raise ValueError('Physical GPU indices no longer match the registered UUIDs')
    occupied = {d['index']:[p['pid'] for p in d['compute']] for d in devices if d['compute']}
    if occupied:
        raise RuntimeError(f'Registered training GPUs already have CUDA clients: {occupied}')
    return sample


@contextmanager
def measure_training_gpus(cfg, path):
    stop = threading.Event()
    samples = []

    def sample():
        while not stop.is_set():
            try:
                samples.append(training_devices(cfg['physical_gpus']))
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                samples.append(dict(at=stamp(),error=str(error)))
            stop.wait(.5)

    thread = threading.Thread(target=sample,daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        write(path,samples)


def preflight_stitch_training(root, cfg, source, attempt):
    from impls.experiments.baseline_stitch_training_audit import (
        audit_cross_seed_rejection, audit_gpu_overlap, audit_resume_parity, audit_seed0_compatibility,
    )
    from impls.experiments.baseline_training import training_output

    gate = root/'preflight/seed12.json'
    current_source = sha(source/'manifest.json')
    if gate.is_file():
        registered = read(gate)
        if (not registered['passed'] or registered['tasks_sha256']!=sha(root/'tasks.json')
                or registered['source_manifest_sha256']!=current_source):
            raise ValueError('Training preflight does not match the task matrix and source being executed')
        return
    idle = idle_registered_devices(cfg)
    plan = read(root/'training_plan.json')
    compatibility = audit_seed0_compatibility(Path(cfg['training_parent']),plan,cfg['bodies'],cfg['methods'])
    telemetry = attempt/'gpu_preflight_samples.json'
    continuous = [Job(('profile','humanoid','gciql',str(seed),'continuous')) for seed in cfg['seeds']]
    if not all((root/'workers'/job.name/'completed.json').is_file() for job in continuous):
        with measure_training_gpus(cfg,telemetry):
            run_wave(root,source,continuous,cfg,'simultaneous short trainings on GPU 0 and GPU 1')
    initial = {}
    trainers = []
    for seed,index,uuid in zip(cfg['seeds'],cfg['physical_gpus'],cfg['gpu_uuids']):
        p = training_output(root,'humanoid','gciql',seed,preflight=True,preflight_name='continuous')
        result = read(p/'result.json')
        trainer = read(Path(result['attempt'])/'worker.json')
        if ((result['seed'],result['updates'],trainer['gpu']) != (seed,cfg['gpu_preflight_steps'],uuid)
                or sha(result['checkpoint'])!=result['checkpoint_sha256']):
            raise ValueError('Independent seed saves or physical GPU assignment differ during preflight')
        trainers.append({**trainer,'physical_gpu':index,'body':'humanoid','method':'gciql','seed':seed})
        initial[seed] = result
    if len({x['checkpoint_sha256'] for x in initial.values()})!=2:
        raise ValueError('Two distinct seeds produced identical short-training checkpoint bytes')
    # Keep measured overlap from an earlier successful short-training wave if
    # a later preflight verification stage had to be retried.
    samples = sorted(attempt.parent.glob('attempt_*/gpu_preflight_samples.json'))
    used_telemetry = [str(path) for path in samples]
    overlap = audit_gpu_overlap([sample for path in samples for sample in read(path)],trainers)

    # Compare the continuous seed 1 schedule to the same seed and physical GPU
    # across an explicit process restart from the short-run checkpoint.
    pinned = dict(cfg,gpu_workers=1,gpu_uuids=cfg['gpu_uuids'][:1],physical_gpus=cfg['physical_gpus'][:1])
    run_wave(root,source,[Job(('profile','humanoid','gciql','1','split'))],pinned,'write short-training resume checkpoint')
    split_base = training_output(root,'humanoid','gciql',1,preflight=True,preflight_name='split')
    split = read(split_base/'result.json')
    crossed = audit_cross_seed_rejection(root,Path(split['checkpoint']),'humanoid','gciql',2)
    run_wave(root,source,[Job(('profile','humanoid','gciql','1','resumed'))],pinned,'resume short training on the same GPU')
    resumed_base = training_output(root,'humanoid','gciql',1,preflight=True,preflight_name='resumed')
    resumed = read(resumed_base/'result.json')
    parity = audit_resume_parity(Path(initial[1]['checkpoint']),Path(resumed['checkpoint']),
                                 restore_file=Path(split['checkpoint']))
    write(gate,dict(passed=True,at=stamp(),tasks_sha256=sha(root/'tasks.json'),source_manifest_sha256=current_source,
                    idle_devices=idle,gpu_overlap=overlap,telemetry=used_telemetry,seed0_compatibility=compatibility,
                    save_by_seed={seed:result for seed,result in initial.items()},cross_seed_rejection=crossed,
                    resume_parity=parity, split_checkpoint=split['checkpoint'],resumed_checkpoint=resumed['checkpoint'],
                    auxiliary_updates={1:2*cfg['gpu_preflight_steps'],2:cfg['gpu_preflight_steps']}))


def train_seed12_campaign(root,cfg,*,preflight_only):
    from impls.experiments.baseline_stitch_training_audit import write_training_report

    source,attempt = stage_source(root,'training')
    preflight_stitch_training(root,cfg,source,attempt)
    tasks = read(root/'tasks.json')['tasks']
    if preflight_only:
        write(root/'status.json',dict(status='preflight_completed',at=stamp(),planned=len(tasks),completed=0))
        return
    write(attempt/'device_admission.json',idle_registered_devices(cfg))
    jobs = [Job(('train',t['body'],t['method'],str(t['seed']))) for t in tasks]
    try:
        run_wave(root,source,jobs,cfg,'Giant-Stitch seed 1/2 million-update training')
    except Exception:
        write_training_report(root,tasks)
        raise
    summary = write_training_report(root,tasks)
    if summary['completed']!=len(tasks):
        raise RuntimeError('The final training readback did not verify all 18 registered checkpoints')
    write(root/'training_complete.json',dict(at=stamp(),jobs=len(tasks),updates=sum(t['updates'] for t in tasks),
          inventory='stitch_inventory.json',inventory_sha256=sha(root/'stitch_inventory.json')))
    write(root/'status.json',dict(status='training_completed',at=stamp(),planned=len(tasks),completed=len(tasks),
                                 report='FINDINGS.md',inventory='stitch_inventory.json'))


def complete_eval(root,cfg,source):
    records = read(root/'inventory.json')['selected']
    jobs = []
    if cfg['study_kind']=='giant_scale':
        run_wave(root,source,[Job(('prepare-bank',))],cfg,'freeze Giant scale task banks')
        model_ids = [r['id'] for r in records]
        # Smoke each source/body through the same eval path on one fixed task.
        smoke = [Job(('probe',r['id'],'medium')) for r in records
                 if r['seed']==0 and r['method'] in ('coghp','mqe')]
        run_wave(root,source,smoke,cfg,'native Giant scale preflight')
        run_wave(root,source,[Job(('eval',ident,'medium')) for ident in model_ids],cfg,'Medium scale')
        run_wave(root,source,[Job(('choose-scales',))],cfg,'register follow-up scale decisions')
        follow = read(root/'scale_decisions.json')
        jobs = [Job(('eval',ident,follow[ident])) for ident in model_ids]
    else:
        if not (root/'training_complete.json').is_file():
            raise ValueError('Stitch training ledger must complete before final scoring')
        run_wave(root,source,[Job(('allocate',))],cfg,'freeze official Giant cohort')
        stitch=[read(root/'teachers'/body/method/'result.json') for body in cfg['bodies'] for method in cfg['methods']]
        write(root/'stitch_inventory.json',dict(selected=stitch))
        smoke=[Job(('probe',r['id'],'official')) for r in stitch if r['method'] in ('coghp','mqe')]
        run_wave(root,source,smoke,cfg,'native Stitch preflight')
        jobs = [Job(('eval',r['id'],'official')) for r in [*records,*stitch]]
        jobs.extend(Job(('eval',r['id'],'medium')) for r in stitch)
    run_wave(root,source,jobs,cfg,'final paired evaluations')
    run_wave(root,source,[Job(('report',))],cfg,'verified report')
    write(root/'status.json',dict(status='completed',at=stamp(),report='FINDINGS.md'))


def audit_extension_probes(root, cfg, source, records, probes):
    from impls.evaluation.baseline_campaign_report import body_of, key_for, registered_cohort

    paired, results = {}, []
    for job in probes:
        _, ident, bank = job.args
        record = records[ident]
        body = body_of(record)
        path = root/'evaluation_preflight'/ident/bank/'result.json'
        result = read(path)
        summary = read(root/result['summary'])
        rows = read(root/result['records'])
        if ((result['model_id'], result['checkpoint_step'], result['checkpoint_sha256'], result['episodes'])
                != (ident, 1_000_000, record['checkpoint_sha256'], 1)
                or not summary['preflight'] or summary['temperature'] != 0
                or summary['flags_sha256'] != record['flags_sha256']
                or summary['source_signature'] != record['source_signature']
                or result['records_sha256'] != sha(root/result['records'])
                or result['summary_sha256'] != sha(root/result['summary'])
                or len(rows) != 1):
            raise ValueError(f'Invalid paired probe: {ident}/{bank}')
        row, = rows
        bank_root = root if bank == 'quarter_medium' else Path(cfg['local_root'])
        cohort = registered_cohort(bank_root, bank, body, summary['bank_sha256'], summary['cohort_sha256'])
        case = cohort[key_for(row, bank)]
        fields = ('env_seed', 'actor_seed', 'initial_state', 'goal', 'physical_goal')
        if (any(row[field] != case[field] for field in fields)
                or row['paired_physics_sha256'] != case['integration_sha256']):
            raise ValueError(f'Probe did not restore registered physics and random stream: {ident}/{bank}')
        if bank == 'quarter_medium' and (
                case['initial_endpoint_kind'], case['goal_endpoint_kind']) != ('edge_midpoint','edge_midpoint'):
            raise ValueError(f'Coordinate probe did not exercise both edge midpoints: {ident}')
        key = (body, record['method'], bank)
        signature = (row['pair_id'], row['paired_physics_sha256'], *(row[field] for field in fields))
        if paired.setdefault(key, signature) != signature:
            raise ValueError(f'Probe arms differ for {key}')
        results.append(dict(model_id=ident, bank=bank, result=str(path.relative_to(root)),
                            result_sha256=sha(path), pair_id=row['pair_id'], steps=row['steps'],
                            first_action=row['first_action'], reset_sha256=row['paired_physics_sha256']))
    if len(results) != 24 or len(paired) != 12:
        raise ValueError('Expected 12 complete matched engineering probes')
    write(root/'preflight.json',dict(passed=True,at=stamp(),probe_episodes=len(results),pairs=len(paired),
          task_bank_sha256=sha(root/'task_bank.json'),allocation_sha256=sha(root/'allocation.json'),
          source_manifest_sha256=sha(source/'manifest.json'),probe_results=results))


def complete_scale_extension(root, cfg, source, *, preflight_only=False):
    for path, digest in read(root/'parents.json')['inputs'].items():
        if sha(path) != digest:
            raise ValueError(f'Registered parent input changed: {path}')
    records = {r['id']:r for r in read(root/'inventory.json')['selected']}
    allocation = read(root/'allocation.json')
    run_wave(root,source,[Job(('prepare-quarter',))],cfg,'freeze quarter-scale physical cohort')
    probes = [Job(('probe',ident,bank)) for ident,r in records.items() if r['method'] in ('coghp','mqe')
              for bank in ('half_medium','quarter_medium')]
    run_wave(root,source,probes,cfg,'paired native-policy preflight')
    audit_extension_probes(root,cfg,source,records,probes)
    if preflight_only:
        write(root/'status.json',dict(status='preflight_completed',at=stamp(),probe_episodes=len(probes)))
        return
    jobs = [Job(('eval',r['model_id'],r['bank'])) for r in allocation['jobs'] if not r['reused']]
    run_wave(root,source,jobs,cfg,'three-scale native-policy evaluation')
    run_wave(root,source,[Job(('report',))],cfg,'three-scale report and independent trajectory audit')
    write(root/'status.json',dict(status='completed',at=stamp(),report='FINDINGS.md',
                                 new_episodes=allocation['new_episodes'],reused_episodes=allocation['reused_episodes']))


def audit_exact_g4_probes(root, cfg, source, records, probes, graph_hashes):
    import numpy as np
    from impls.evaluation.baseline_campaign_report import body_of, key_for, registered_cohort
    from impls.experiments.graph_inputs import load_stitch_graph

    parent = Path(cfg['stitch_root'])
    bank_sha = sha(parent/'official_bank.json')
    shapes = {'point':(2,2), 'ant':(29,8), 'humanoid':(69,21)}
    reused = {(r['model_id'],r['condition']):r for r in read(root/'allocation.json')['jobs'] if r['reused']}
    pairs, results = {}, []
    waypoint_bodies = set()
    first_action_max_abs = {'NATIVE':{},'EXACT_G4':{}}
    for probe in probes:
        _, ident, arm = probe.args
        record = records[ident]
        body = body_of(record)
        condition = 'EXACT_G4' if arm == 'exact_g4' else 'NATIVE'
        path = root/'evaluation_preflight'/ident/arm/'result.json'
        receipt = read(path)
        summary = read(root/receipt['summary'])
        row, = read(root/receipt['records'])
        if ((receipt['model_id'], receipt['condition'], receipt['scope'], receipt['episodes'], receipt['checkpoint_step'],
             receipt['checkpoint_sha256']) != (ident, condition, 'official', 1, 1_000_000, record['checkpoint_sha256'])
                or not summary['preflight'] or summary['temperature'] != 0 or summary['bank_sha256'] != bank_sha
                or summary['source_signature'] != record['source_signature'] or summary['flags_sha256'] != record['flags_sha256']
                or sha(root/receipt['summary']) != receipt['summary_sha256'] or sha(root/receipt['records']) != receipt['records_sha256']):
            raise ValueError(f'Probe restored the wrong checkpoint, task bank or arm: {ident}/{arm}')
        cohort = registered_cohort(parent,'official',body,bank_sha,summary['cohort_sha256'])
        case = cohort[key_for(row,'official')]
        pose = ('env_seed','actor_seed','initial_state','goal','physical_goal')
        signature = (row['pair_id'],row['paired_physics_sha256'],*(row[k] for k in pose))
        if (any(row[k] != case[k] for k in pose) or row['paired_physics_sha256'] != case['integration_sha256']
                or pairs.setdefault(ident,signature) != signature or row['policy_goal'] != case['goal']
                or (len(row['initial_state']),len(row['first_action'])) != shapes[body]
                or len(row['goal']) != shapes[body][0] or not np.isfinite(row['first_action']).all()):
            raise ValueError(f'Probe pairing, physics, goal or action interface differs: {ident}/{arm}')
        folder = (root/receipt['records']).parent
        trace = folder/summary['trajectory']
        if sha(trace) != summary['trajectory_sha256']:
            raise ValueError(f'Probe trace bytes changed: {ident}/{arm}')
        with np.load(trace, allow_pickle=False) as arrays:
            xy = arrays['physical_xy']
        goal_hits = np.linalg.norm(xy[1:]-case['physical_goal'],axis=1) <= summary['radius']
        if bool(goal_hits.any()) != row['success'] or goal_hits[:-1].any():
            raise ValueError(f'Probe terminated using the wrong physical target: {ident}/{arm}')
        waypoint = row.get('graph_first_policy_goal',row['goal'])
        reason = row.get('graph_first_reason','native')
        if condition == 'EXACT_G4':
            if (summary['graph_manifest_sha256'] != graph_hashes[body]
                    or sha(folder/summary['graph_trace']) != summary['graph_trace_sha256']
                    or len(waypoint) != shapes[body][0] or not np.isfinite(waypoint).all()
                    or (waypoint != row['goal']) != (reason == 'waypoint')):
                raise ValueError(f'Probe waypoint or graph lineage differs: {ident}')
            if reason == 'waypoint':
                waypoint_bodies.add(body)
        if (ident,condition) in reused:
            linked = reused[ident,condition]
            source_root = Path(linked['source_root'])
            old = source_root/'evaluations'/ident/arm/'result.json'
            if sha(old) != linked['result_sha256']:
                raise ValueError(f'Parent scoring receipt changed during preflight: {ident}/{arm}')
            ledger = source_root/read(old)['records']
            historical, = (x for x in read(ledger) if key_for(x,'official') == key_for(row,'official'))
            error = float(np.max(np.abs(np.array(historical['first_action'])-row['first_action'])))
            if (error > 1e-5 or (condition=='EXACT_G4' and
                    (historical['graph_first_policy_goal'],historical['graph_first_reason']) != (waypoint,reason))):
                raise ValueError(f'First action or waypoint regression at the frozen start: {ident}/{arm}, max abs {error}')
            first_action_max_abs[condition][ident] = error
        results.append(dict(model_id=ident,condition=condition,task=row['task'],episode=row['episode'],
            reset_sha256=row['paired_physics_sha256'],original_goal=row['goal'],command_goal=waypoint,
            command_reason=reason,first_action=row['first_action'],physical_goal=row['physical_goal'],
            initial_state=row['initial_state'],goal_dimension=len(waypoint),action_dimension=len(row['first_action']),
            loaded_checkpoint_sha256=receipt['checkpoint_sha256'],policy_source_signature=summary['source_signature'],
            first_graph_reachable=row.get('initial_graph_reachable'),first_final_goal_hit=bool(goal_hits[0]),
            graph_manifest_sha256=summary.get('graph_manifest_sha256'),
            result=str(path.relative_to(root)),result_sha256=sha(path)))
    if len(pairs) != len(records) or len(results) != 2*len(records) or waypoint_bodies != set(cfg['bodies']):
        raise ValueError('Paired preflight did not exercise a graph waypoint for every body')

    # A point well outside the map cannot attach. With an attached target,
    # the command must retain every component of that target observation.
    fallback_checks = {}
    for body in cfg['bodies']:
        graph = load_stitch_graph(root,body)
        goal = np.array(graph.representatives[:1],copy=True)
        off_map = goal.copy()
        off_map[:,:2] += 10000.
        command, d = graph.commands(off_map,goal,lookahead=cfg['lookahead_m'])
        if not bool(d['fallback'][0]) or int(d['start_node'][0]) != -1 or not np.array_equal(command,goal):
            raise ValueError(f'Unattached state did not fall back to the full final goal for {body}')
        fallback_checks[body] = dict(start_unattached=True,final_goal_retained=True,goal_dim=goal.shape[1])
    write(root/'preflight.json',dict(passed=True,at=stamp(),probe_episodes=len(results),pairs=len(pairs),
          bank_sha256=bank_sha,allocation_sha256=sha(root/'allocation.json'),graph_manifest_sha256=graph_hashes,
          source_manifest_sha256=sha(source/'manifest.json'),probe_results=results,
          fallback_checks=fallback_checks,waypoint_bodies=sorted(waypoint_bodies),
          native_first_action_max_abs=first_action_max_abs['NATIVE'],
          exact_first_action_max_abs=first_action_max_abs['EXACT_G4']))


def complete_exact_g4(root, cfg, source, *, preflight_only=False):
    parents = read(root/'parents.json')
    for path, digest in parents['inputs'].items():
        if sha(path) != digest:
            raise ValueError(f'Registered parent input changed: {path}')
    records = {r['id']:r for r in read(root/'inventory.json')['selected']}
    allocation = read(root/'allocation.json')
    if 'exact_parent' not in cfg:
        run_wave(root,source,[Job(('prepare-stitch-graph',body)) for body in cfg['bodies']],cfg,'freeze body-specific Stitch graphs')
    graph_hashes = {body:sha(root/'inputs'/body/'summary.json') for body in cfg['bodies']}
    if 'exact_parent' in cfg and graph_hashes != parents['graph_manifest_sha256']:
        raise ValueError('Graph manifest differs from the previous frozen EXACT_G4 run')
    probes = [Job(('probe',ident,arm)) for ident in records for arm in ('official','exact_g4')]
    if 'exact_parent' in cfg:
        priority = [job for job in probes if records[job.args[1]]['method']=='gciql']
        run_wave(root,source,priority,cfg,'GCIQL paired waypoint preflight')
    run_wave(root,source,probes,cfg,'paired exact waypoint and native preflight')
    audit_exact_g4_probes(root,cfg,source,records,probes,graph_hashes)
    if preflight_only:
        write(root/'status.json',dict(status='preflight_completed',at=stamp(),probe_episodes=len(probes)))
        return
    new_jobs = sorted((r for r in allocation['jobs'] if not r['reused']),
                      key=lambda row: records[row['model_id']]['method']!='gciql')
    jobs = [Job(('eval',r['model_id'],'exact_g4' if r['condition']=='EXACT_G4' else 'official')) for r in new_jobs]
    if jobs:
        run_wave(root,source,jobs,cfg,'official Giant EXACT_G4 paired evaluation')
    run_wave(root,source,[Job(('report',))],cfg,'exact G4 report and independent trajectory audit')
    expected = len(cfg['bodies'])*len(cfg['methods'])*len(cfg['seeds'])
    write(root/'status.json',dict(status='completed' if len(records)==expected else 'partial',at=stamp(),report='FINDINGS.md',
          expected_slots=expected,verified_checkpoints=len(records),
          new_episodes=allocation['new_episodes'],reused_episodes=allocation['reused_episodes']))


def evaluate_job(root,cfg,model,bank,probe=False):
    from impls.evaluation.giant_tasks import evaluate

    inventory = [root/'inventory.json',root/'stitch_inventory.json']
    candidates = [r for f in inventory if f.is_file() for r in read(f)['selected'] if r['id']==model]
    if not candidates and cfg['study_kind']=='stitch_baselines':
        method,env,seed = model.split('__')
        body = env.split('maze-',1)[0]
        if method not in cfg['methods'] or body not in cfg['bodies'] or seed!='s0':
            raise ValueError(f'Unregistered Stitch evaluation {model}')
        ready = read(root/'teachers'/body/method/'result.json')
        if (ready['id'],ready['env'],ready['updates']) != (model,f'{body}maze-giant-stitch-v0',1000000):
            raise ValueError(f'Wrong Stitch checkpoint for {model}')
        candidates = [ready]
    record, = candidates
    path = root/('evaluation_preflight' if probe else 'evaluations')/model/bank
    output = path/f"attempt_{len(list(path.glob('attempt_*'))):03d}"
    output.mkdir(parents=True,exist_ok=False)
    bank_root = root if bank == 'quarter_medium' else Path(cfg.get('local_root',root))
    episodes_root, options, condition = root, {}, None
    if cfg['study_kind'] == EXACT_G4:
        if bank not in ('official','exact_g4'):
            raise ValueError(f'Unexpected exact G4 evaluation scope: {bank}')
        episodes_root = Path(cfg['stitch_root'])
        condition = 'EXACT_G4' if bank == 'exact_g4' else 'NATIVE'
        body = record['env'].split('maze-',1)[0]
        if not probe:
            gate = read(root/'preflight.json')
            if (not gate['passed'] or gate['bank_sha256'] != sha(episodes_root/'official_bank.json')
                    or gate['graph_manifest_sha256'][body] != sha(root/'inputs'/body/'summary.json')
                    or gate['allocation_sha256'] != sha(root/'allocation.json')):
                raise ValueError('Official EXACT_G4 evaluation requires the registered paired preflight')
        if condition == 'EXACT_G4':
            from impls.experiments.graph_inputs import load_stitch_graph
            options['graph'] = load_stitch_graph(root,body)
        bank = 'official'
    if cfg['study_kind'] == EXTENSION and not probe:
        gate = read(root/'preflight.json')
        if (not gate['passed'] or gate['task_bank_sha256'] != sha(root/'task_bank.json')
                or gate['allocation_sha256'] != sha(root/'allocation.json')):
            raise ValueError('Giant three-scale formal evaluation requires the registered paired preflight')
    summary = evaluate(root,record,bank,output,bank_root=bank_root,episodes_root=episodes_root,preflight=probe,**options)
    cp=Path(record['checkpoint'])
    rec=output/'records.json'
    receipt = dict(attempt=output.name,records=str(rec.relative_to(root)),records_sha256=sha(rec),
          summary=str((output/'summary.json').relative_to(root)),summary_sha256=sha(output/'summary.json'),
          episodes=summary['episodes'],successes=summary['successes'],checkpoint=str(cp),
          checkpoint_sha256=sha(cp),checkpoint_step=1000000,scope=bank,model_id=model,
          protocol_sha256=sha(root/'protocol.json'))
    if condition is not None:
        receipt['condition'] = condition
    write(path/'result.json',receipt)


def evaluate_official_controls(root, cfg):
    """Evaluate the frozen Navigate controls while Stitch weights are training."""
    if cfg['study_kind']!='stitch_baselines':
        raise ValueError('Official controls require a registered paired campaign')
    state = root/'official_controls_status.json'
    with (root/'official_controls.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        source,_=stage_source(root,'official_controls')
        nav = read(root/'inventory.json')['selected']
        control_cfg = {**cfg,'cpu_workers':2,'gpu_workers':0,'status_file':state.name}
        try:
            run_wave(root,source,[Job(('allocate',))],control_cfg,'official paired cohort')
            smoke = [Job(('probe',r['id'],'official')) for r in nav if r['method'] in ('coghp','mqe')]
            run_wave(root,source,smoke,control_cfg,'official Navigate preflight')
            run_wave(root,source,[Job(('eval',r['id'],'official')) for r in nav],
                     control_cfg,'official Navigate controls')
        except BaseException as err:
            write(state,dict(status='interrupted',at=stamp(),error=str(err)))
            raise
        write(state,dict(status='completed',at=stamp(),jobs=len(nav)))


def ready_stitch_models(root,cfg):
    ready = []
    for body in cfg['bodies']:
        for method in cfg['methods']:
            p = root/'teachers'/body/method/'result.json'
            if p.is_file():
                r = read(p)
                expected = (f'{body}maze-giant-stitch-v0',method,0,1000000,'completed')
                if (r['env'],r['method'],r['seed'],r['updates'],r['status']) != expected:
                    raise ValueError(f'Invalid trained checkpoint identity {p}')
                ready.append(r['id'])
    return ready


def ready_evaluation_source(root):
    """Keep paired rollout workers on the source used for earlier ready weights."""
    attempts = sorted((root/'stages/ready_stitch').glob('attempt_*'))
    for attempt in reversed(attempts):
        registration = attempt/'dispatch.json'
        manifest = attempt/'source/manifest.json'
        if not (registration.is_file() and manifest.is_file()):
            continue
        if sha(manifest)!=read(registration)['source_manifest_sha256']:
            raise ValueError(f'Frozen evaluation manifest changed at {attempt}')
        return snapshot(attempt)
    return stage_source(root,'ready_stitch')[0]


def evaluate_ready_stitch(root,cfg,*,follow=False):
    """Dispatch verified million-step weights without holding the GPU queue lock."""
    if cfg['study_kind']!='stitch_baselines':
        raise ValueError('Ready-weight evaluation requires a registered Stitch campaign')
    state = root/'ready_stitch_status.json'
    with (root/'ready_stitch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        source=ready_evaluation_source(root)
        manifest_sha=sha(source/'manifest.json')
        expected=len(cfg['bodies'])*len(cfg['methods'])
        verified=set()
        eval_cfg={**cfg,'cpu_workers':1,'gpu_workers':0,'status_file':state.name}
        try:
            run_wave(root,source,[Job(('allocate',))],eval_cfg,'official cohort')
            while True:
                ready=ready_stitch_models(root,cfg)
                pending=[model for model in ready if model not in verified]
                jobs=[Job(('eval',model,bank),(Job(('probe',model,bank)).name,))
                      for model in pending for bank in ('official','medium')]
                if jobs:
                    probes=[Job(('probe',job.args[1],job.args[2])) for job in jobs]
                    run_wave(root,source,[*probes,*jobs],eval_cfg,'ready Stitch checkpoint evaluations')
                    verified.update(pending)
                state_info=dict(at=stamp(),models=sorted(verified),jobs=2*len(verified),expected_models=expected,
                                pid=os.getpid(),source=str(source),source_manifest_sha256=manifest_sha)
                if not follow or len(verified)==expected:
                    write(state,dict(status='completed',**state_info))
                    return
                trainer=read(root/'status.json')
                if trainer['status'] in ('interrupted','failed'):
                    raise RuntimeError(f'Stitch training stopped: {trainer}')
                pid=trainer.get('pid')
                if pid is None:
                    if len(ready_stitch_models(root,cfg))==expected:
                        continue
                    raise RuntimeError('No live Stitch trainer was registered for the remaining weights')
                try:
                    os.kill(int(pid),0)
                except ProcessLookupError:
                    latest=ready_stitch_models(root,cfg)
                    if len(latest)==expected:
                        continue
                    raise RuntimeError('Stitch trainer exited with missing weight receipts') from None
                except PermissionError:
                    pass  # A denied liveness probe still identifies a live process.
                write(state,dict(status='waiting_for_weights',**state_info))
                time.sleep(30)
        except BaseException as err:
            write(state,dict(status='interrupted',at=stamp(),error=str(err)))
            raise


def worker(root,stage,*args):
    cfg=checked_config(root)
    if stage in ('train','profile'):
        from impls.experiments.baseline_training import run
        if cfg.get('training_only'):
            from impls.experiments.baseline_training import training_output

            gpu = os.environ.get('CUDA_VISIBLE_DEVICES')
            if gpu not in cfg['gpu_uuids']:
                raise ValueError('Training worker did not receive one registered GPU UUID')
            index = cfg['physical_gpus'][cfg['gpu_uuids'].index(gpu)]
            body,method,seed,*profile = args
            seed = int(seed)
            if not any((body,method,seed)==(t['body'],t['method'],t['seed']) for t in read(root/'tasks.json')['tasks']):
                raise ValueError('Unknown training job identity')
            options = {}
            if stage=='profile':
                name, = profile
                if name not in ('continuous','split','resumed'):
                    raise ValueError('Unknown short-training mode')
                steps = cfg['gpu_preflight_split_step'] if name=='split' else cfg['gpu_preflight_steps']
                options.update(preflight_steps=steps,preflight_name=name)
                if name=='resumed':
                    saved = training_output(root,body,method,seed,preflight=True,preflight_name='split')
                    record = read(saved/'result.json')
                    options['restore'] = (record['updates'],Path(record['checkpoint']).parent)
            elif profile:
                raise ValueError('Unexpected options for formal training')
            run(root,body,method,seed,gpu=gpu,gpu_index=index,**options)
        else:
            run(root,*args,gpu=cfg['gpu_uuid'],preflight_steps=cfg['gpu_preflight_steps'] if stage=='profile' else None)
    elif stage=='prepare-bank':
        from impls.evaluation.giant_tasks import prepare_bank
        prepare_bank(root)
    elif stage=='prepare-quarter':
        from impls.evaluation.giant_tasks import prepare_quarter_bank
        prepare_quarter_bank(root)
    elif stage=='prepare-stitch-graph':
        from impls.experiments.graph_inputs import prepare_stitch_graph
        prepare_stitch_graph(root,*args)
    elif stage=='allocate':
        from impls.evaluation.giant_tasks import prepare_official
        prepare_official(root)
    elif stage in ('eval','probe'):
        evaluate_job(root,cfg,*args,probe=stage=='probe')
    elif stage=='choose-scales':
        from impls.evaluation.baseline_campaign_report import choose_scales
        write(root/'scale_decisions.json',choose_scales(root))
    elif stage=='report':
        if cfg.get('training_only'):
            from impls.experiments.baseline_stitch_training_audit import write_training_report
            write_training_report(root,read(root/'tasks.json')['tasks'])
        else:
            from impls.evaluation.baseline_campaign_report import report
            report(root)
    else:
        raise ValueError(f'Unknown worker phase {stage}')


def main(action,root,config,job,phase):
    grouped_config = root/'config.json'
    if action != 'prepare' and ((root/'active_request.json').exists()
            or grouped_config.exists() and read(grouped_config).get('schema_version') == 2):
        from impls.experiments.baseline_training import grouped_main, grouped_request
        request,cfg=grouped_request(root)
        if cfg['study_kind']=='graph_evaluation':
            return graph_main(action,request,job=job,phase=phase)
        if action == 'preflight' or action == 'execute' and phase == 'preflight':
            from impls.experiments.baseline_stitch_training_audit import run_training_preflight
            run_training_preflight(cfg,Path(read(request/'request.json')['campaign_root']))
            return
        if phase not in (None,'train'):
            raise ValueError(f'Unsupported training phase: {phase}')
        return grouped_main(action,root,job=job)
    if action=='prepare':
        return register(root,config)
    if action=='status':
        print((root/'status.json').read_text(),end='')
        return
    if action=='worker':
        return worker(root,*json.loads(job))
    cfg=checked_config(root)
    if cfg.get('training_only') and action=='execute' and phase not in ('train','preflight'):
        raise ValueError('The training-only campaign requires --phase train or --phase preflight')
    if action=='execute' and phase=='official-controls':
        return evaluate_official_controls(root,cfg)
    if action=='execute' and phase in ('ready-stitch','ready-stitch-follow'):
        return evaluate_ready_stitch(root,cfg,follow=phase.endswith('-follow'))
    with dispatcher_lock(root):
        try:
            if action=='report':
                return worker(root,'report')
            if action!='execute':
                raise ValueError('Campaign supports prepare, execute, status and report')
            if cfg.get('training_only'):
                return train_seed12_campaign(root,cfg,preflight_only=phase=='preflight')
            if cfg['study_kind']==EXTENSION:
                if phase not in (None,'preflight'):
                    raise ValueError(f'Unsupported three-scale evaluation phase: {phase}')
                source,_ = stage_source(root,'evaluation')
                return complete_scale_extension(root,cfg,source,preflight_only=phase=='preflight')
            if cfg['study_kind']==EXACT_G4:
                if phase not in (None,'preflight'):
                    raise ValueError(f'Unsupported EXACT_G4 evaluation phase: {phase}')
                source,_ = stage_source(root,'evaluation')
                return complete_exact_g4(root,cfg,source,preflight_only=phase=='preflight')
            if cfg['study_kind']=='stitch_baselines' and phase in (None,'train'):
                train_campaign(root,cfg)
            if phase!='train':
                source,_=stage_source(root,'evaluation')
                complete_eval(root,cfg,source)
        except BaseException as error:
            write(root/'status.json',dict(status='interrupted',at=stamp(),error=str(error)))
            raise


def cli(arguments=None):
    """Project entry point for registered baseline and graph evaluation campaigns."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('preview', 'prepare', 'preflight', 'prepare-data', 'execute',
                                           'status', 'report', 'worker', 'verify'))
    parser.add_argument('--config', type=Path, default=REPO / 'configs/giant_stitch_exact_g4.json')
    parser.add_argument('--root', type=Path)
    parser.add_argument('--job')
    parser.add_argument('--phase')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--mode', choices=('resume','fresh','reuse'))
    parser.add_argument('--stop-after-step', type=int)
    args = parser.parse_args(arguments)
    candidate = read(args.config)
    if args.action=='preview':
        from impls.experiments.baseline_training import preview_training
        settings={**candidate}
        if args.seeds is not None:settings['seeds']=args.seeds
        if args.root is not None:settings['run_root']=str(args.root)
        if args.phase is not None or args.mode is not None or args.stop_after_step is not None:raise ValueError('Preview only accepts config/root/seeds')
        print(json.dumps(preview_training(settings),ensure_ascii=False,indent=2))
        return
    if args.action in ('prepare','preflight') and candidate.get('schema_version') == 2:
        from impls.runtime.configuration import resolve
        from impls.experiments.baseline_training import grouped_main
        overrides = {name:value for name,value in [('seeds',args.seeds),('mode',args.mode),
                     ('stop_after_step',args.stop_after_step)] if value is not None}
        cfg = resolve({**candidate,**overrides})
        root = Path(args.root or cfg['run_root']).resolve()
        if args.phase is not None:
            raise ValueError('Specify a phase only with execute')
        if cfg['study_kind']=='graph_evaluation':
            if args.action=='preflight':
                register_graph(root,cfg)
                return graph_main('preflight',root)
            return graph_main(args.action,root,config=cfg)
        if args.action == 'preflight':
            if any(value is not None for value in (args.mode,args.stop_after_step)):
                raise ValueError('The preflight protocol exercises fresh and resumed execution explicitly')
            from impls.experiments.baseline_stitch_training_audit import run_training_preflight
            run_training_preflight(cfg,root)
            return
        return grouped_main(args.action,root,config=cfg)
    if any(value is not None for value in (args.seeds,args.mode,args.stop_after_step)):
        raise ValueError('Submission overrides require prepare with schema_version 2')
    root = Path(args.root or REPO / read(args.config)['run_root']).resolve()
    if (root/'active_request.json').exists() or (root/'request.json').exists():
        return main(args.action,root,args.config,args.job,args.phase)
    configuration = root / 'config.json' if (root / 'config.json').is_file() else args.config
    if read(configuration).get('study_kind') not in (
            'giant_scale', 'stitch_baselines', 'giant_stitch_scale_extension', 'giant_stitch_exact_g4'):
        from impls.legacy.experiments.baseline_study import main as historical_main
        previous = sys.argv
        try:
            sys.argv = [previous[0], *(arguments or previous[1:])]
            return historical_main()
        finally:
            sys.argv = previous
    return main(args.action, root, args.config, args.job, args.phase)
