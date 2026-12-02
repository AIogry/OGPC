"""Registered A–C comparisons of direct and waypoint-conditioned Ant students."""
from pathlib import Path
import shutil
import subprocess

from impls.runtime.artifacts import read, sha, stamp, write


def register(root, repo, settings):
    from impls.legacy.evaluation.point_ant_episodes import allocate

    parent, continuation = [(repo/settings[key]).resolve() for key in ('parent_root','student_root')]
    if any(root.resolve().is_relative_to(p) for p in (parent,continuation)):
        raise ValueError('Use a new output outside both parent directories')
    ledger = {}

    def verify(path, expected=None):
        path = Path(path)
        digest = sha(path)
        if expected is not None and digest != expected:
            raise ValueError(f'Input digest mismatch at {path}')
        ledger[str(path)] = digest

    for source in (parent,continuation):
        protocol = read(source/'protocol.json')
        if read(source/'status.json')['status'] != 'completed':
            raise ValueError(f'Expected completed parent run: {source}')
        verify(source/'status.json')
        verify(source/'protocol.json')
        verify(source/'config.json', protocol['config_sha256'])
        verify(source/'inventory.json', protocol['inventory_sha256'])
        verify(source/'episode_allocation.json', read(source/'dispatch.json')['allocation_sha256']
               if source == parent else protocol['allocation_sha256'])
        verify(source/'dispatch.json')
        manifest = 'source/manifest.json' if source == parent else 'revisions/001/source/manifest.json'
        verify(source/manifest, read(source/'dispatch.json')['source_manifest_sha256'])

    base = read(parent/'config.json')
    cfg = {**base, **settings, 'parent_root':str(parent), 'student_root':str(continuation)}
    base_students = read(continuation/'config.json')
    if Path(base_students['parent_root']).resolve() != parent:
        raise ValueError('Parents are from different lineages')
    for key in ('milestones','training_updates','hidden_dims','learning_rate','batch_size',
                'sampling_seed','training_queries','validation_queries','gpu_uuid','rollout_batch_size'):
        if cfg[key] != base_students[key]:
            raise ValueError(f'Variation in controlled setting: {key}')

    bank = parent/'inputs/ant'
    bank_info = read(bank/'summary.json')
    verify(bank/'summary.json')
    verify(bank_info['raw_data'], bank_info['raw_sha256'])
    for relative, expected in bank_info['files'].items():
        verify(bank/relative, expected)
    records = []
    continuation_inventory = read(continuation/'inventory.json')['selected']
    for seed in cfg['seeds']:
        name = f'coghp__antmaze-giant-navigate-v0__s{seed}'
        record, = [r for r in read(parent/'inventory.json')['selected'] if r['id'] == name]
        if not any(r['id'] == name and r['checkpoint_sha256'] == record['checkpoint_sha256']
                   and r['source_signature'] == record['source_signature'] for r in continuation_inventory):
            raise ValueError(f'Continuation teacher identity differs for {name}')
        verify(record['checkpoint'],record['checkpoint_sha256'])
        flags = Path(record['artifacts'])/'flags.json'
        verify(flags,record['flags_sha256'])
        verify(flags.parent/'reproducibility.json')
        verify(parent/'ant/preflight'/f'coghp__s{seed}'/'summary.json')
        records.append(record)

        labels_folder = parent/'ant/labels'/f'coghp__s{seed}'
        labels = read(labels_folder/'summary.json')
        if (labels['checkpoint_sha256'],labels['bank_sha256'],labels['row_count']) != (
            record['checkpoint_sha256'],bank_info['bank_sha256'],520000):
            raise ValueError(f'Mismatched landmark labels for {name}')
        verify(labels_folder/'summary.json')
        verify(labels_folder/'actions.npy',labels['actions_sha256'])

        student = continuation/'ant/students'/f'coghp__s{seed}'
        checkpoint = student/'checkpoint_300000.json'
        verify(student/'summary.json')
        verify(student/'training_config.json')
        verify(checkpoint)
        verify(checkpoint.with_suffix('.pkl'),read(checkpoint)['sha256'])
        cohort = continuation/'cohorts/ant'/f's{seed}.json'
        for arm,step,digest in (('EXACT_G4',1000000,record['checkpoint_sha256']),
                                ('ACTION_300000',300000,read(checkpoint)['sha256'])):
            path = continuation/'evaluations/ant/coghp'/f's{seed}'/arm/'result.json'
            result = read(path)
            if (result['episodes'],result['loaded_checkpoint_step'],result['loaded_checkpoint_sha256']) != (100,step,digest):
                raise ValueError(f'Mismatched old evaluation {path}')
            verify(path)
            verify(continuation/result['records'],result['records_sha256'])
            verify(result['trajectory'],result['trajectory_sha256'])
            verify(cohort,result['cohort_sha256'])
            if arm=='EXACT_G4':
                verify((continuation/result['records']).parent/'route_commands.npz',result['route_commands_sha256'])

    root.mkdir(parents=True,exist_ok=False)
    shutil.copy2(repo/settings['plan'],root/'plan.md')
    write(root/'config.json',cfg)
    write(root/'inventory.json',{'selected':records})
    write(root/'parent_inputs.json',ledger)
    allocation = allocate(root,ant_first=cfg['preferred_first_episode'],bodies=('ant',),
                          history_roots=(parent.parent,continuation.parent))
    episodes = sorted({e['episode'] for rows in allocation['ant'].values() for e in rows})
    if len(episodes)!=20 or any(len(rows)!=100 for rows in allocation['ant'].values()):
        raise ValueError('Invalid new official cohort')
    write(root/'protocol.json',dict(registered_at=stamp(),source_commit=subprocess.check_output(
        ['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),plan_sha256=sha(root/'plan.md'),
        parent_inputs_sha256=sha(root/'parent_inputs.json'),config_sha256=sha(root/'config.json'),
        inventory_sha256=sha(root/'inventory.json'),allocation_sha256=sha(root/'episode_allocation.json'),
        historical_audit_sha256=sha(root/'episode_usage_before.json'),episode_ids=episodes,
        scope=['A','B','C'],primary=cfg['primary'],secondary=[['F','L'],['N','B']],
        graph_lookahead_m=4.0,radius_m=0.5,budget_steps=1000,formal_episodes=1500,
        new_updates=1800000,diagnostic_sources=['EXACT_G4','ACTION_300000']))
    write(root/'status.json',dict(status='registered',at=stamp()))
    print(f'Registered {root}; new episodes {episodes[0]}–{episodes[-1]}',flush=True)


def dispatch(root, cfg, phase=None):
    from impls.runtime.queue import Job, run_wave, snapshot

    protocol = read(root/'protocol.json')
    for filename, field in [('episode_allocation.json','allocation_sha256'),
                            ('episode_usage_before.json','historical_audit_sha256'),
                            ('parent_inputs.json','parent_inputs_sha256')]:
        if sha(root/filename) != protocol[field]:
            raise ValueError(f'Registered input changed: {filename}')
    seeds = [str(seed) for seed in cfg['seeds']]
    coverage,pair_design = Job(('coverage-reference',)),Job(('prepare-pairs',))
    stages = {'A':[coverage,pair_design,
                   *(Job(('measure-frames',seed),(coverage.name,)) for seed in seeds),
                   *(Job(('measure-pairs',seed),(pair_design.name,)) for seed in seeds)]}
    evaluation_jobs = []
    training_jobs = []
    label_jobs = []
    for seed in seeds:
        labels = Job(('label',seed))
        label_jobs.append(labels)
        training = {arm:Job(('train',seed,arm),(labels.name,) if arm=='B' else ()) for arm in ('L','B')}
        training_jobs.extend(training.values())
        evaluation_jobs.extend(Job(('evaluate',seed,arm),(training[arm].name,) if arm in training else ())
                               for arm in cfg['conditions'])
    stages['B'] = [*label_jobs,*training_jobs,*evaluation_jobs,
                   *(Job(('measure-new-frames',seed),tuple(j.name for j in evaluation_jobs if j.args[1]==seed))
                     for seed in seeds)]
    snapshots = Job(('prepare-snapshots',))
    stages['C'] = [snapshots,*(Job(('branch',seed),(snapshots.name,)) for seed in seeds)]
    stages['report'] = [Job(('report',))]
    if phase and phase not in stages:
        raise ValueError('Choose A, B, C or report')
    for name,jobs in stages.items():
        folder = root/'stages'/name
        complete = folder/'complete.json'
        if complete.exists():
            continue
        if phase and name != phase:
            if list(stages).index(name)<list(stages).index(phase):
                raise ValueError(f'Run and complete stage {name} before {phase}')
            continue
        folder.mkdir(parents=True,exist_ok=True)
        source_root = folder
        if (folder/'active_revision.json').exists():
            revision = read(folder/'active_revision.json')
            source_root = (folder/revision['path']).resolve()
            if not source_root.is_relative_to(folder/'revisions') or not (source_root/'source/manifest.json').is_file():
                raise ValueError('Invalid repair source')
            if sha(source_root/'source/manifest.json')!=revision['source_manifest_sha256']:
                raise ValueError('Repair manifest digest changed')
        source = snapshot(source_root)
        write(folder/'dispatch.json',dict(started_at=stamp(),source=str(source),
            source_manifest_sha256=sha(source/'manifest.json'),plan_sha256=protocol['plan_sha256'],
            jobs=[j.name for j in jobs],python=str(Path(__import__('sys').executable)),
            cpu_workers=cfg['cpu_workers'],physical_gpu_index=cfg['gpu_index'],gpu_uuid=cfg['gpu_uuid']))
        run_wave(root,source,jobs,cfg,f'mechanisms {name}')
        write(complete,dict(at=stamp(),source_manifest_sha256=sha(source/'manifest.json'),jobs=len(jobs)))
        write(root/'status.json',dict(status='completed' if name=='report' else 'stage_completed',
            stage=name,at=stamp(),report='FINDINGS.md' if name=='report' else None))


def worker(root, stage, *args):
    cfg = read(root/'config.json')
    parent = Path(cfg['parent_root'])
    if stage == 'coverage-reference':
        from impls.legacy.evaluation.distillation_frames import coverage_reference
        coverage_reference(root)
    elif stage == 'prepare-pairs':
        from impls.legacy.evaluation.distillation_goal_pairs import prepare_pairs
        prepare_pairs(root)
    elif stage == 'measure-frames':
        from impls.legacy.evaluation.distillation_frames import measure_frames
        measure_frames(root,int(args[0]))
    elif stage == 'measure-pairs':
        from impls.legacy.evaluation.distillation_goal_pairs import measure_pairs
        measure_pairs(root,int(args[0]))
    elif stage == 'label':
        from impls.legacy.utils.point_ant_students import label
        label(root,'ant','coghp',int(args[0]),inputs_root=parent,goal_field='goals')
    elif stage == 'train':
        from impls.legacy.utils.point_ant_students import train
        train(root,'ant','coghp',int(args[0]),condition=args[1])
    elif stage in ('evaluate','measure-new-frames'):
        from impls.legacy.evaluation.distillation_rollouts import evaluate_arm, measure_new_frames
        if stage=='evaluate':
            evaluate_arm(root,int(args[0]),args[1])
        else:
            measure_new_frames(root,int(args[0]))
    elif stage in ('prepare-snapshots','branch'):
        from impls.legacy.evaluation.distillation_branches import prepare_snapshots, branch
        if stage=='prepare-snapshots':
            prepare_snapshots(root)
        else:
            branch(root,int(args[0]))
    elif stage=='report':
        from impls.legacy.evaluation.distillation_report import report
        report(root)
    else:
        raise ValueError(f'Unknown mechanisms stage: {stage}')
