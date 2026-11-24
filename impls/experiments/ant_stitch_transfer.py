"""Register frozen Navigate teachers and reuse the audited Stitch evaluation bank."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from impls.utils.baseline_support import read, sha, stamp, write
from impls.utils.ogpc_sources import local_teacher_source

REPO = Path(__file__).resolve().parents[2]
NAVIGATE = 'antmaze-giant-navigate-v0'
STITCH = 'antmaze-giant-stitch-v0'
PAIRING_KEYS = (
    'dataset', 'methods', 'model_seed', 'checkpoint_step', 'trajectory_count', 'frame_count',
    'coverages', 'task_seed', 'goal_min_distance', 'goal_max_distance', 'goal_lookahead_steps',
    'segment_max_record_steps', 'segment_min_distance', 'route_hops', 'routes_per_length',
    'entry_steps', 'entry_radius', 'follow_steps', 'success_radius',
)


def _bank_files(reference, cfg):
    protocol = read(reference / 'protocol.json')
    for name in ('config.json', 'data.json'):
        if sha(reference / name) != protocol['registered_files'][name]:
            raise ValueError(f'Reference registration differs: {name}')
    original = read(reference / 'config.json')
    if any(original[key] != cfg[key] for key in PAIRING_KEYS):
        raise ValueError('Transfer changed a registered Stitch evaluation condition')
    original_schedule = read(reference / 'dispatch_plan.json')
    data = read(reference / 'data.json')
    geometry = read(reference / 'geometry/manifest.json')
    questions = read(reference / 'questions/manifest.json')
    if geometry['dataset']['sha256'] != data['train']['sha256']:
        raise ValueError('Bank and evaluation archive differ')
    files = {'data.json': protocol['registered_files']['data.json']}
    for stage, manifest in (('geometry', geometry), ('questions', questions)):
        receipt = reference / stage / 'manifest.json'
        files[f'{stage}/manifest.json'] = sha(receipt)
        files.update({f'{stage}/{name}': value for name, value in manifest['files'].items()})
    question_audit = read(reference / 'questions/audit.json')
    if (not question_audit['passed'] or
        question_audit['manifest_sha256'] != files['questions/manifest.json'] or
        read(reference / 'geometry/audit.json')['status'] != 'passed'):
        raise ValueError('Reference geometry or question-bank audit failed')
    files['questions/audit.json'] = sha(reference / 'questions/audit.json')
    for name, digest in files.items():
        if sha(reference / name) != digest or original_schedule['input_sha256'].get(name, digest) != digest:
            raise ValueError(f'Reference bank identity differs: {name}')
    for name, digest in questions['inputs'].items():
        if files[f'geometry/{name}'] != digest:
            raise ValueError(f'Question bank uses changed geometry: {name}')
    return data, files, protocol['parent_training_plan_sha256']


def _navigate_dataset(directory):
    data = {}
    for split, marker in (('train', ''), ('validation', '-val')):
        path = directory / f'{NAVIGATE}{marker}.npz'
        with ZipFile(path) as raw:
            shapes = {}
            for key in ('observations', 'actions'):
                with raw.open(f'{key}.npy') as stream:
                    version = np.lib.format.read_magic(stream)
                    header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                              else np.lib.format.read_array_header_2_0)
                    shapes[key] = list(header(stream)[0])
        with np.load(path, allow_pickle=False) as raw:
            terminals = raw['terminals'].reshape(-1).astype(bool)
        rows, episodes = len(terminals), int(terminals.sum())
        if (not rows or not terminals[-1] or not episodes or
            shapes != {'observations': [rows, 29], 'actions': [rows, 8]}):
            raise ValueError(f'Invalid Navigate archive layout: {path}')
        data[split] = dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size,
                           rows=rows, trajectories=episodes, transitions=rows - episodes, **shapes)
    return data


def _verified_weight(template, reference, method, seed, steps, data):
    folder = Path(template['artifacts'])
    checkpoint = folder / f'params_{steps}.pkl'
    sidecar = f'checkpoint_{steps}.json'
    expected_id = f'{method}__{NAVIGATE}__s{seed}'
    if (template['id'], template['method'], template['env'], template['seed'], template['status'],
        Path(template['checkpoint'])) != (expected_id, method, NAVIGATE, seed, 'completed', checkpoint):
        raise ValueError(f'Unexpected Navigate template identity: {method}')
    if any(template[key] != value for key, value in reference.items()):
        raise ValueError(f'Parent Navigate template differs from original inventory: {method}')
    evidence = {name: sha(folder / name) for name in (
        'flags.json', 'reproducibility.json', '../run.json', 'completion.json',
        'checkpoint_metadata.json', sidecar)}
    if (evidence['flags.json'], evidence['reproducibility.json'], evidence['../run.json']) != (
        template['flags_sha256'], template['template_runtime_sha256'], template['template_run_sha256']):
        raise ValueError(f'Original Navigate flags or run metadata changed: {method}')
    flags = read(folder / 'flags.json')
    runtime = read(folder / 'reproducibility.json')
    run = read(folder.parent / 'run.json')
    completion = read(folder / 'completion.json')
    metadata = read(folder / 'checkpoint_metadata.json')
    side = read(folder / sidecar)
    identity = dict(config=flags['agent'], environment=NAVIGATE, seed=seed)
    config_sha = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    expected_meta = dict(schema_version=1, **identity, configuration_signature=config_sha,
                         git_commit=flags['experiment_git_commit'], code_signature=template['source_signature'])
    if metadata != expected_meta or side['metadata'] != metadata or completion['metadata'] != metadata:
        raise ValueError(f'Navigate checkpoint metadata differ: {method}')
    if (flags['env_name'], flags['seed'], flags['train_steps'], flags['agent']['agent_name'],
        flags['experiment_code_signature'], flags['checkpoint_signature_required']) != (
        NAVIGATE, seed, steps, method, metadata['code_signature'], True):
        raise ValueError(f'Navigate training parameters differ: {method}')
    if (run['status'], run['returncode'], run['method'], run['environment'], run['seed'],
        run['source_signature'], completion['status'], completion['final_step']) != (
        'completed', 0, method, NAVIGATE, seed, metadata['code_signature'], 'completed', steps):
        raise ValueError(f'Navigate completion receipt differs: {method}')
    if (side['file'], side['step'], side['bytes'], side['sha256'], sha(checkpoint)) != (
        checkpoint.name, steps, checkpoint.stat().st_size, template['checkpoint_sha256'], template['checkpoint_sha256']):
        raise ValueError(f'Navigate checkpoint bytes differ: {method}')
    directory = Path(data['train']['path']).parent
    sizes = dict(train_rows=data['train']['rows'], validation_rows=data['validation']['rows'],
                 train_valid_transitions=data['train']['transitions'])
    if (Path(flags['dataset_dir']), Path(runtime['dataset_dir']), runtime['seed'], runtime['data_sizes']) != (
        directory, directory, seed, sizes):
        raise ValueError(f'Navigate training archive does not match recorded layout: {method}')
    if template.get('dataset_identity') and any(
        template['dataset_identity'][part]['sha256'] != data[part]['sha256'] for part in data
    ):
        raise ValueError(f'Navigate historical training archive digest differs: {method}')
    source = local_teacher_source(template)
    return {'status': 'verified', 'record': {**template, 'updates': steps}, 'source': str(source),
            'evidence': evidence}


def _preflight_files(reference, verified, validation_sha):
    directory = reference / 'preflight/navigate'
    index_path = directory / 'engineering_summary.json'
    index = read(index_path)
    if (not index['all_nine_engineering_audits_passed'] or index['platform'] != 'cpu' or
        not index['direct_native_first_actions']['all_bitwise_equal'] or
        not index['environment_domain_replay']['states_and_contact_digests_bitwise_equal']):
        raise ValueError('Navigate engineering evidence is incomplete')
    for method, weight in verified.items():
        record = weight['record']
        folder = directory / method
        summary_path, audit_path = folder / 'summary.json', folder / 'audit.json'
        summary, audit = read(summary_path), read(audit_path)
        benchmark = index['checkpoint_benchmarks'][method]
        if (sha(summary_path), sha(audit_path)) != (benchmark['summary_sha256'], benchmark['audit_sha256']):
            raise ValueError(f'Navigate engineering summary or audit differs: {method}')
        if (summary['model_id'], summary['checkpoint_sha256'], summary['flags_sha256'],
            summary['source_signature'], summary['dataset_sha256'], summary['platform'],
            summary['temperature'], summary['preflight']) != (
            record['id'], record['checkpoint_sha256'], record['flags_sha256'],
            record['source_signature'], validation_sha, 'cpu', 0., True):
            raise ValueError(f'Navigate engineering run uses a different policy or archive: {method}')
        actions_path = folder / 'scalar_native_action_audit.json'
        actions = read(actions_path)
        if (not audit['passed'] or audit['all_native_goals_dim'] != 29 or not audit['all_actions_in_bounds'] or
            summary['input_identity']['validation_bank_sha256'] != index['validation_bank_sha256'] or
            sha(folder / 'validation_cases.json') != index['validation_bank_sha256'] or
            summary['records_sha256'] != sha(folder / 'records.json') or
            summary['trajectory_sha256'] != sha(folder / 'trajectories.npz') or
            sha(actions_path) != index['direct_native_first_actions']['method_ledger_sha256'][method] or
            actions['checked'] != actions['bitwise_equal'] or actions['checkpoint_sha256'] != record['checkpoint_sha256']):
            raise ValueError(f'Navigate engineering replay differs: {method}')
    for method, digest in index['environment_domain_replay']['ledger_sha256'].items():
        if sha(directory / method / 'stitch_environment_audit.json') != digest:
            raise ValueError(f'Navigate simulation cross-domain evidence differs: {method}')
    return {str(p.relative_to(reference)): sha(p) for p in sorted(directory.rglob('*'))
            if p.is_file() and p.suffix != '.lock'}


def refresh_transfer_weights(root, cfg):
    """Recheck all checkpoint artifacts against the frozen transfer registration."""
    register = read(root / 'navigate_registration.json')
    if sha(root / 'navigate_registration.json') != read(root / 'protocol.json')['registered_files']['navigate_registration.json']:
        raise ValueError('Navigate registration changed')
    data = register['training_dataset']
    for part, item in data.items():
        if sha(item['path']) != item['sha256']:
            raise ValueError(f'Navigate registered {part} archive changed')
    weights = {}
    for method in cfg['methods']:
        try:
            template = register['templates'][method]
            original = register['original_inventory_records'][method]
            weights[method] = _verified_weight(template, original, method, cfg['model_seed'],
                                               cfg['checkpoint_step'], data)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            weights[method] = dict(status='invalid_navigate_registration', reason=str(exc))
    previous = root / 'weights.json'
    if previous.is_file():
        for method, old in read(previous)['methods'].items():
            if old['status'] == 'verified' and weights[method].get('record') != old['record']:
                raise ValueError(f'Navigate model identity changed after verification: {method}')
    receipt = dict(at=stamp(), weight_training_dataset=NAVIGATE, evaluation_dataset=STITCH,
                   provenance=register['provenance'], training_dataset=data,
                   historical_data_identity=register['historical_data_identity'], methods=weights)
    write(previous, receipt)
    return receipt


def register_transfer(root, cfg):
    """Build an independent, atomically published run from frozen cohort inputs."""
    reference = Path(cfg['reference_run']).resolve()
    if cfg['dataset'] != STITCH or cfg['weight_training_dataset'] != NAVIGATE:
        raise ValueError('Navigate transfer requires separate Navigate training and Stitch evaluation domains')
    if root == reference or root.is_relative_to(reference) or root.exists():
        raise ValueError(f'Transfer requires a new independent run root: {root}')
    data, bank, expected_plan_sha = _bank_files(reference, cfg)
    parent = Path(cfg['parent_root']) / 'training_plan.json'
    if sha(parent) != expected_plan_sha:
        raise ValueError('Parent training plan differs from original registration')
    parent_plan = read(parent)
    origin_path = Path(parent_plan['origin'])
    if sha(origin_path) != parent_plan['origin_sha256']:
        raise ValueError('Parent Navigate inventory differs from original registration')
    origin = read(origin_path)
    templates = {m: parent_plan['templates'][f'ant/{m}'] for m in cfg['methods']}
    originals = {m: next(r for r in origin['selected'] if r['id'] == templates[m]['id']) for m in templates}
    training = _navigate_dataset(Path(cfg['raw_directory']))
    verified = {
        m: _verified_weight(t, originals[m], m, cfg['model_seed'], cfg['checkpoint_step'], training)
        for m, t in templates.items()
    }
    preflight = _preflight_files(reference, verified, data['validation']['sha256'])
    provenance = {'reference_run': str(reference), 'reference_protocol_sha256': sha(reference / 'protocol.json'),
                  'parent_training_plan': str(parent), 'parent_training_plan_sha256': expected_plan_sha,
                  'original_inventory': str(origin_path), 'original_inventory_sha256': parent_plan['origin_sha256']}
    old_hash_coverage = {m: bool(t.get('dataset_identity')) for m, t in templates.items()}
    registration = dict(provenance=provenance, training_dataset=training, templates=templates,
                        original_inventory_records=originals, historical_data_identity=old_hash_coverage)
    command = [sys.executable, str(REPO / 'scripts/ogpc.py'), 'review-plan', cfg['design'],
               '--output', str(root)]
    for item in [*data.values(), *training.values()]:
        command.extend(('--expect-sha256', item['path'], item['sha256']))
    review = subprocess.run(command, cwd=REPO, text=True, stdout=subprocess.PIPE)
    print(review.stdout, end='')
    review.check_returncode()
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.navigate-transfer-', dir=root.parent) as temp:
        staging = Path(temp) / 'registered'
        staging.mkdir()
        for name, digest in {**bank, **preflight}.items():
            dest = staging / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(reference / name, dest)
            if sha(dest) != digest:
                raise ValueError(f'Transfer copy differs from frozen reference: {name}')
        write(staging / 'config.json', cfg)
        write(staging / 'navigate_registration.json', registration)
        shutil.copy2(cfg['design'], staging / 'plan.md')
        shutil.copy2(cfg['execution_prompt'], staging / 'execution_prompt.md')
        (staging / 'review_plan.log').write_text(review.stdout)
        pinned = {name: sha(staging / name) for name in (
            'config.json', 'data.json', 'plan.md', 'execution_prompt.md', 'review_plan.log',
            'navigate_registration.json', 'geometry/manifest.json', 'questions/manifest.json',
            'questions/audit.json', 'preflight/navigate/engineering_summary.json')}
        write(staging / 'protocol.json', {
            'registered_at': stamp(),
            'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
            'python': sys.executable,
            'device': {'platform': 'cpu', 'cuda_visible_devices': ''},
            'review_command': command,
            'provenance': provenance,
            'registered_files': pinned,
            'reused_evidence_sha256': {**bank, **preflight},
        })
        write(staging / 'weights.json', dict(at=stamp(), weight_training_dataset=NAVIGATE,
              evaluation_dataset=STITCH, provenance=provenance, training_dataset=training,
              historical_data_identity=old_hash_coverage, methods=verified))
        write(staging / 'status.json', dict(at=stamp(), stage='registered', verified_methods=list(verified)))
        if root.exists():
            raise FileExistsError(root)
        staging.rename(root)
    return cfg
