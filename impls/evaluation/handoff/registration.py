"""Shared identities and allocation of paired handoff evaluations."""
from collections import Counter
import json
from impls.runtime.artifacts import read, sha, write

def inputs(root):
    radii = read(root / 'geometry/radii.json')
    levels = {int(level['level_id']): level['radius_sq'] for level in radii['levels']}
    files = ('geometry/manifest.json', 'geometry/radii.json', 'geometry/skeleton.json',
             'questions/manifest.json', 'questions/audit.json', 'questions/edges.jsonl',
             'questions/routes.jsonl', 'config.json', 'data.json')
    identities = {name: sha(root / name) for name in files}
    rows = {}
    for kind in ('edges', 'routes'):
        with (root / 'questions' / f'{kind}.jsonl').open() as f:
            records = [json.loads(line) for line in f]
        rows[kind] = records
    eligible = {}
    for record in rows['edges'] + rows['routes']:
        radius_ids = record['radius_ids']
        if radius_ids:
            question_id = record['question_id']
            if question_id in eligible or sorted(set(radius_ids)) != radius_ids or set(radius_ids) - levels.keys():
                raise ValueError(f'Invalid radius memberships or duplicate ID: {question_id}')
            eligible[question_id] = record
    return levels, identities, rows, eligible


def schedule(root, cfg):
    levels, identities, rows, eligible = inputs(root)
    by_radius = {level: [] for level in levels}
    for question_id, record in eligible.items():
        by_radius[min(record['radius_ids'])].append(question_id)
    size = cfg['shard_questions']
    shards = {
        str(level): [ids[i:i + size] for i in range(0, len(ids), size)]
        for level, ids in by_radius.items()
    }
    memberships = {
        kind: Counter(level for item in records for level in item['radius_ids'])
        for kind, records in rows.items()
    }
    spec = {
        'input_sha256': identities,
        'shards': shards,
        'memberships': {kind: {str(level): counts[level] for level in levels}
                        for kind, counts in memberships.items()},
        'unique_questions': len(eligible),
        'formal_condition_rows': 2 * len(eligible) * len(cfg['methods']),
        'radius_reused_condition_rows': (
            2 * (sum(sum(c.values()) for c in memberships.values()) - len(eligible)) * len(cfg['methods'])),
    }
    path = root / 'dispatch_plan.json'
    if path.is_file():
        if read(path) != spec:
            raise ValueError('Frozen dispatch plan changed')
    else:
        write(path, spec)
    return spec


def limits(cfg):
    return {name: cfg[name] for name in ('entry_steps', 'entry_radius', 'follow_steps', 'success_radius')}


def shard_output(root, method, level, index):
    return root / 'rollouts' / method / f'radius_{level}' / f'shard_{int(index):04d}'


def model_preflight(root, record):
    domain = {'antmaze-giant-stitch-v0': 'stitch', 'antmaze-giant-navigate-v0': 'navigate'}[record['env']]
    return root / 'preflight' / domain / record['method']


def formal_identity(root, model, method, level, index, hashes, data, source_digest):
    if model['method'] != method:
        raise ValueError('Model method does not match its assigned rollout')
    preflight = model_preflight(root, model)
    return dict(
        frozen_files=hashes, checkpoint_sha256=model['checkpoint_sha256'],
        source_signature=model['source_signature'], flags_sha256=model['flags_sha256'],
        dataset_sha256=data['train']['sha256'], worker_source_sha256=source_digest,
        preflight_sha256=sha(preflight / 'summary.json'),
        preflight_audit_sha256=sha(preflight / 'audit.json'),
        radius_id=int(level), shard_index=int(index),
    )


def checked_output(folder, record, dataset_sha256, *, input_identity=None):
    summary = read(folder / 'summary.json')
    for field in ('checkpoint_sha256', 'source_signature', 'flags_sha256'):
        if summary[field] != record[field]:
            raise ValueError(f'Output {field} differs from registered model')
    if (summary['weight_training_dataset'] != record['env'] or summary['method'] != record['method'] or
        summary['dataset_sha256'] != dataset_sha256 or summary['platform'] != 'cpu' or
        summary['records_sha256'] != sha(folder / 'records.json') or
        summary['trajectory_sha256'] != sha(folder / 'trajectories.npz')):
        raise ValueError('Dataset, backend or saved traces differ from registered output')
    if input_identity is not None and summary['input_identity'] != input_identity:
        raise ValueError('Formal shard inputs differ from the frozen identity')
    if input_identity is None:
        if (not summary['preflight'] or
            summary['input_identity']['validation_bank_sha256'] != sha(folder / 'validation_cases.json') or
            not read(folder / 'audit.json')['passed']):
            raise ValueError('Formal preflight did not pass on its registered cases')
    return summary
