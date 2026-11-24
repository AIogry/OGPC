"""Register and execute the frozen Ant local-policy range protocol."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from impls.experiments.baseline_campaign import stage_source
from impls.experiments.point_ant_dispatch import Job, run_wave, snapshot
from impls.experiments.stitch_action_runner import dispatcher_lock
from impls.utils.baseline_support import read, sha, stamp, write

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / 'configs/ant_local_policy_range.json'
WORKFLOW = 'ant-local-policy-range'


def _registered_weights(cfg):
    from impls.experiments.ant_stitch_transfer import _navigate_dataset, _verified_weight

    archive = Path(cfg['validation_archive'])
    data = _navigate_dataset(archive.parent)
    validation = data['validation']
    if (validation['path'], validation['sha256'], validation['trajectories']) != (
        str(archive), cfg['validation_sha256'],
        cfg['screen_validation_episodes'] + cfg['confirm_validation_episodes'],
    ):
        raise ValueError('Validation archive identity or episode count differs')
    inventory = read(cfg['inventory'])
    if sha(inventory['source']) != inventory['sha256']:
        raise ValueError('Historical baseline inventory changed')
    original = {row['id']: row for row in read(inventory['source'])['selected']}
    chosen = []
    evidence = {}
    for method in cfg['methods']:
        for seed in cfg['policy_seeds']:
            model = f"{method}__{cfg['dataset']}__s{seed}"
            record, = [row for row in inventory['selected'] if row['id'] == model]
            artifacts = Path(record['artifacts'])
            template = {**record, 'template_run_sha256': sha(artifacts.parent / 'run.json'),
                        'template_runtime_sha256': sha(artifacts / 'reproducibility.json')}
            check = _verified_weight(template, original[model], method, seed, cfg['checkpoint_step'], data)
            chosen.append(check['record'])
            evidence[model] = {**check['evidence'], 'local_teacher_source': check['source']}
    return dict(selected=chosen, evidence=evidence, source_inventory=cfg['inventory'],
                source_inventory_sha256=cfg['inventory_sha256'],
                historical_inventory=inventory['source'], historical_inventory_sha256=inventory['sha256'],
                dataset_identity=data)


def register(root, config_path, cfg):
    if root.exists():
        existing = checked_config(root)
        if existing != cfg or sha(root / 'input_config.json') != sha(config_path):
            raise ValueError('Existing run is registered to a different configuration')
        print((root / 'status.json').read_text(), end='')
        return
    command = [sys.executable, str(REPO / 'scripts/ogpc.py'), 'review-plan', cfg['design'], '--output', str(root)]
    for name in ('validation_archive', 'inventory'):
        digest = cfg['validation_sha256' if name == 'validation_archive' else 'inventory_sha256']
        command.extend(('--expect-sha256', cfg[name], digest))
    receipt = subprocess.check_output(command, cwd=REPO, text=True)
    print(receipt, end='')
    weights = _registered_weights(cfg)
    from impls.evaluation.ant_local_range_statistics import statistical_regression

    regression = statistical_regression(cfg)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.ant-local-range-', dir=root.parent) as tmp:
        stage = Path(tmp) / 'registered'
        stage.mkdir()
        shutil.copy2(cfg['design'], stage / 'plan.md')
        shutil.copy2(config_path, stage / 'input_config.json')
        (stage / 'review_plan.log').write_text(receipt)
        write(stage / 'config.json', cfg)
        write(stage / 'weights.json', weights)
        write(stage / 'statistical_regression.json', regression)
        (stage / 'source_git_status.txt').write_text(subprocess.check_output(
            ['git', 'status', '--short'], cwd=REPO, text=True))
        registered = ('plan.md', 'input_config.json', 'config.json', 'weights.json', 'review_plan.log',
                      'statistical_regression.json', 'source_git_status.txt')
        write(stage / 'protocol.json', dict(
            registered_at=stamp(), source_commit=subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
            registered_files={name: sha(stage / name) for name in registered}, checkpoint_step=cfg['checkpoint_step'],
            review_command=command, python=sys.executable, device={'platform': 'cpu', 'cuda_visible_devices': ''},
        ))
        write(stage / 'status.json', dict(at=stamp(), status='registered', verified_checkpoints=len(weights['selected'])))
        stage.rename(root)


def checked_config(root):
    protocol = read(root / 'protocol.json')
    for name, digest in protocol['registered_files'].items():
        if sha(root / name) != digest:
            raise ValueError(f'Registered input differs: {name}')
    return read(root / 'config.json')


def frozen_source(root, stage):
    pointer = root / f'{stage}_source.json'
    if not pointer.exists():
        source, _ = stage_source(root, stage)
        write(pointer, dict(source=str(source.relative_to(root)), manifest_sha256=sha(source / 'manifest.json')))
        return source
    pinned = read(pointer)
    location = root / pinned['source']
    if sha(location / 'manifest.json') != pinned['manifest_sha256']:
        raise ValueError(f'Frozen {stage} source manifest changed')
    return snapshot(location.parent)


def check_bank(root):
    directory = root / 'bank'
    manifest = read(directory / 'manifest.json')
    for name, digest in manifest['files'].items():
        if sha(directory / name) != digest:
            raise ValueError(f'Frozen bank artifact changed: {name}')
    return manifest


def prepare(root, cfg):
    if not (root / 'bank/manifest.json').is_file():
        source = frozen_source(root, 'bank')
        run_wave(root, source, [Job(('bank',))], cfg, 'Freeze Ant range questions and initial physics')
    check_bank(root)


def worker(root, cfg, stage, *args):
    if stage == 'bank':
        from impls.utils.ant_local_range_bank import prepare_bank

        prepare_bank(root, cfg)
    elif stage == 'report':
        from impls.evaluation.ant_local_range_report import report

        report(root, cfg)
    else:
        from impls.experiments.ant_local_range_dispatch import evaluate_job

        evaluate_job(root, cfg, Job((stage, *args)))


def generate_report(root):
    source, attempt = stage_source(root, 'report')
    command = [sys.executable, '-B', '-u', str(source / 'scripts/ogpc.py'), WORKFLOW,
               'worker', '--root', str(root), 'report']
    write(attempt / 'report_command.json', {'command': command, 'at': stamp()})
    with (attempt / 'stdout.log').open('w') as log:
        result = subprocess.run(command, cwd=source, stdout=log, stderr=subprocess.STDOUT)
    write(attempt / 'report_result.json', {'at': stamp(), 'return_code': result.returncode})
    if result.returncode:
        raise RuntimeError(f'Ant range report failed. Inspect {attempt / "stdout.log"}')
    audit = read(root / 'analysis/completion_audit.json')
    write(root / 'status.json', dict(at=stamp(), status=audit['status'],
          audit_sha256=sha(root / 'analysis/completion_audit.json')))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('register', 'prepare', 'preflight', 'execute', 'report', 'status', 'worker'))
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--root', type=Path)
    parser.add_argument('job', nargs='*')
    args = parser.parse_intermixed_args(argv)
    if args.root is None or args.action == 'register':
        base = read(args.config)
        root = (args.root or REPO / base['run_root']).resolve()
    else:
        root = args.root.resolve()
    if args.action == 'register':
        for key in ('design', 'inventory', 'validation_archive'):
            base[key] = str((REPO / base[key]).resolve())
        base.update(run_root=str(root), worker_command=WORKFLOW, gpu_workers=0, gpu_stages=[],
                    status_file='wave_status.json')
        register(root, args.config, base)
        return
    cfg = checked_config(root)
    if args.action == 'worker':
        worker(root, cfg, *args.job)
        return
    if args.action == 'status':
        print((root / 'status.json').read_text(), end='')
        return
    with dispatcher_lock(root):
        if args.action in ('prepare', 'preflight', 'execute'):
            prepare(root, cfg)
            write(root / 'status.json', dict(at=stamp(), status='bank_frozen'))
        if args.action in ('preflight', 'execute'):
            from impls.experiments.ant_local_range_dispatch import dispatch

            dispatch(root, cfg, frozen_source(root, 'evaluation'), preflight_only=args.action == 'preflight')
        if args.action in ('report', 'execute'):
            generate_report(root)
