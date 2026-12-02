"""Register the parent identities and paired endpoints of a direct student continuation."""
from pathlib import Path
import shutil
import subprocess

from impls.runtime.artifacts import read, sha, stamp, write


def register(root, repo, settings):
    from impls.legacy.evaluation.point_ant_episodes import allocate

    parent = (repo / settings['parent_root']).resolve()
    if root.resolve().is_relative_to(parent):
        raise ValueError('Continuation requires a run directory outside the parent')
    if read(parent/'status.json')['status'] != 'completed':
        raise ValueError('Expected a completed parent run')
    parent_cfg = read(parent/'config.json')
    cfg = {**parent_cfg, **settings, 'parent_root': str(parent)}
    bank = parent/'inputs/ant'
    inputs = read(bank/'summary.json')
    digests = {}
    def verify(path, expected=None):
        path = Path(path)
        digest = sha(path)
        if expected is not None and digest != expected:
            raise ValueError(f'Parent input digest mismatch at {path}')
        digests[str(path)] = digest

    protocol = read(parent/'protocol.json')
    verify(parent/'config.json', protocol['config_sha256'])
    verify(parent/'inventory.json', protocol['inventory_sha256'])
    verify(parent/'protocol.json')
    verify(parent/'source/manifest.json',read(parent/'dispatch.json')['source_manifest_sha256'])
    verify(parent/'episode_allocation.json',read(parent/'dispatch.json')['allocation_sha256'])
    verify(bank/'summary.json')
    for relative, expected in inputs['files'].items():
        verify(bank/relative,expected)
    records = []
    for seed in cfg['seeds']:
        model = f'coghp__antmaze-giant-navigate-v0__s{seed}'
        record, = [r for r in read(parent/'inventory.json')['selected'] if r['id']==model]
        verify(record['checkpoint'], record['checkpoint_sha256'])
        verify(Path(record['artifacts'])/'flags.json',record['flags_sha256'])
        records.append(record)
        lab = parent/'ant/labels'/f'coghp__s{seed}'
        labels = read(lab/'summary.json')
        if (labels['checkpoint_sha256'],labels['bank_sha256']) != (record['checkpoint_sha256'],inputs['bank_sha256']):
            raise ValueError(f'Wrong parent supervision for {model}')
        verify(lab/'actions.npy',labels['actions_sha256'])
        verify(lab/'summary.json')
        folder = parent/'ant/students'/f'coghp__s{seed}'
        for step in (10000,30000):
            side = folder/f'checkpoint_{step}.json'
            verify(side)
            verify(side.with_suffix('.pkl'),read(side)['sha256'])
        verify(folder/'training_config.json')
        verify(folder/'summary.json')

    root.mkdir(parents=True,exist_ok=False)
    shutil.copy2(repo/settings['plan'],root/'plan.md')
    write(root/'config.json',cfg)
    write(root/'inventory.json',{'selected':records})
    write(root/'parent_inputs.json',digests)
    allocation = allocate(root,ant_first=cfg['preferred_first_episode'],bodies=('ant',),history_roots=(parent.parent,))
    used = set()
    for seed,rows in allocation['ant'].items():
        if len(rows)!=100:
            raise ValueError(f'Invalid official allocation for seed {seed}')
        used.update(r['episode'] for r in rows)
    write(root/'protocol.json',dict(registered_at=stamp(),source_commit=subprocess.check_output(
        ['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),plan_sha256=sha(root/'plan.md'),
        parent_inputs_sha256=sha(root/'parent_inputs.json'),config_sha256=sha(root/'config.json'),
        inventory_sha256=sha(root/'inventory.json'),allocation_sha256=sha(root/'episode_allocation.json'),
        episodes=sorted(used),primary='ACTION_300000 minus ACTION_30000',primary_step=300000,
        additional_updates=810000,official_episodes=1200))
    write(root/'status.json',dict(status='registered',at=stamp()))
    print(f'Registered {root}, episode IDs {min(used)}–{max(used)}',flush=True)


def dispatch(root, source, cfg):
    from impls.runtime.queue import Job, run_wave

    p = read(root/'protocol.json')
    if sha(root/'episode_allocation.json')!=p['allocation_sha256'] or sha(root/'parent_inputs.json')!=p['parent_inputs_sha256']:
        raise ValueError('Registered identities changed')
    write(root/'dispatch.json',dict(at=stamp(),source_manifest_sha256=sha(source/'manifest.json'),
                                    gpu=cfg['gpu_uuid'],cpu_workers=cfg['cpu_workers']))
    jobs = []
    for seed in cfg['seeds']:
        number = str(seed)
        training = Job(('train',number))
        jobs.append(training)
        for arm in cfg['conditions']:
            deps = (training.name,) if arm in ('ACTION_300000','ACTION_100000') else ()
            jobs.append(Job(('evaluate',number,arm),deps))
    run_wave(root, source, jobs, cfg, 'paired continuation')
    run_wave(root, source, [Job(('report',))], cfg, 'report')
    write(root/'status.json',dict(status='completed',at=stamp(),report='FINDINGS.md'))


def worker(root, stage, *args):
    if stage=='train':
        from impls.legacy.utils.point_ant_students import train_continuation
        train_continuation(root,int(args[0]))
    elif stage=='evaluate':
        from impls.legacy.evaluation.point_ant import evaluate_continuation
        evaluate_continuation(root,int(args[0]),args[1])
    elif stage=='report':
        from impls.legacy.evaluation.action_continuation_report import report
        inputs = read(root/'parent_inputs.json')
        for path,digest in inputs.items():
            if sha(path)!=digest:
                raise ValueError(f'Parent input changed: {path}')
        summary = report(root)
        write(root/'analysis/integrity.json',dict(at=stamp(),parent_input_hashes_verified=len(inputs),
            parent_input_ledger_sha256=sha(root/'parent_inputs.json'),
            allocation_sha256=sha(root/'episode_allocation.json'),formal_episodes=summary['episodes'],
            findings_sha256=sha(root/'FINDINGS.md')))
    else:
        raise ValueError(f'Unknown continuation stage {stage}')
