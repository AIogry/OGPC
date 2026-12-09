"""Execute the versioned Giant-Stitch local metric protocol."""
import argparse
from pathlib import Path

import numpy as np

from impls.evaluation.local_metric.bank import Records, QuerySampler, calibration_plan, episode_partitions
from impls.evaluation.local_metric.rollout import run, save_traces
from impls.runtime.artifacts import baseline_artifact, read, sha, status, write


REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / 'configs/local_metric/giant_stitch_local_metric.json'
CAMPAIGN = Path('OGPC/impls/exp/baseline/giant_stitch_baselines_seed0_20261123')
HISTORICAL_POINT_GCIVL = Path(
    'historical/CoGHP/impls/exp/baseline/action_g4_pointmaze_giant_stitch_20261118/teacher/artifacts')
INTEGER_FIELDS = (
    'actor_seed', 'metric_seed', 'sampling_seed', 'primary_budget', 'pilot_anchors',
    'pilot_targets', 'calibration_anchors', 'evaluation_anchors', 'cross_targets',
    'top_k', 'batch_rollout', 'sampling_stride', 'metric_updates', 'metric_batch',
    'metric_latent', 'iqe_group', 'ddl_max_gap', 'bootstrap_replicates',
)


def resolve(path):
    cfg = read(path)
    expected = set(read(CONFIG))
    if set(cfg) != expected or cfg['schema_version'] != 2:
        raise ValueError(f'Invalid schema or configuration fields: {sorted(set(cfg) ^ expected)}')
    for field in INTEGER_FIELDS:
        if type(cfg[field]) is not int or cfg[field] < int(not field.endswith('seed')):
            raise ValueError(f'{field} must be a valid integer')
    if cfg['actor_seed'] != 0 or cfg['cross_targets'] != 6 or cfg['top_k'] != 2:
        raise ValueError('Expected the registered seed 0 and Precision@2 of six candidates')
    if cfg['primary_budget'] not in cfg['budgets'] or sorted(set(cfg['budgets'])) != cfg['budgets']:
        raise ValueError('Invalid rollout budgets')
    if sorted(set(cfg['radii_m'])) != cfg['radii_m'] or min(cfg['radii_m']) <= 0:
        raise ValueError('Invalid reachability radii')
    if cfg['metric_latent'] % cfg['iqe_group'] or max(cfg['metric_checkpoints']) > cfg['metric_updates']:
        raise ValueError('Invalid IQE shape or checkpoint schedule')
    return cfg


def paths(datasets, body):
    name = f'{body}maze-giant-stitch-v0'
    return datasets / (name + '.npz'), datasets / (name + '-val.npz')


def actor_record(inputs, body, method, seed):
    env = f'{body}maze-giant-stitch-v0'
    inventory = inputs if inputs.is_file() else inputs / CAMPAIGN / 'stitch_inventory.json'
    records = read(inventory)['selected']
    record, = (r for r in records if (r['env'], r['method'], r['seed']) == (env, method, seed))
    if inputs.is_file():
        directory = baseline_artifact(record['artifacts'])
    else:
        directory = inputs / CAMPAIGN / 'teachers' / body / method / 'attempt_000/artifacts'
        if (body, method) == ('point', 'gcivl'):
            directory = inputs / HISTORICAL_POINT_GCIVL
    checkpoint = directory / 'params_1000000.pkl'
    flags = read(directory / 'flags.json')
    if (flags['env_name'], flags['agent']['agent_name'], flags['seed']) != (env, method, seed):
        raise ValueError(f'Policy config identity differs: {directory}')
    if sha(checkpoint) != record['checkpoint_sha256'] or sha(directory / 'flags.json') != record['flags_sha256']:
        raise ValueError(f'Policy integrity differs from the frozen inventory: {directory}')
    return {**record, 'artifacts': str(directory), 'checkpoint': str(checkpoint)}


def open_policy(record, platform):
    from impls.agents.frozen import Policy
    return Policy(record, platform=platform)


def verify_data(record, train, val):
    checks = {}
    for key, path in [('train', train), ('validation', val)]:
        digest = sha(path)
        if digest != record['dataset_identity'][key]['sha256']:
            raise ValueError(f'Training provenance differs: {path}')
        checks[key] = {'path': str(path), 'sha256': digest}
    return checks


def pilot(cfg, datasets, inputs, output, body, platform, smoke=False):
    record = actor_record(inputs, body, 'gcbc', cfg['actor_seed'])
    train, val = paths(datasets, body)
    data_identity = verify_data(record, train, val)
    data = Records.load(train)
    policy = open_policy(record, platform)
    name = 'smoke' if smoke else 'pilot'
    phases = episode_partitions(len(data.end), cfg['sampling_seed'])
    sampler = QuerySampler(data, policy.env, phases['pilot'], cfg['sampling_seed'], cfg['sampling_stride'])
    try:
        queries, bank = sampler.sample(2 if smoke else cfg['pilot_anchors'],
                                      4 if smoke else cfg['pilot_targets'], max(cfg['radii_m']),
                                      cfg['pilot_bounds_m'][body], 'pilot')
        write(output / 'queries.json', queries)
        write(output / 'identity.json', dict(config=cfg, data=data_identity, actor=record, body=body))
        budget = cfg['primary_budget']
        traces, seconds = run(policy, data, queries, budget, cfg['batch_rollout'], output)
    finally:
        policy.env.close()
    save_traces(output / 'trajectories.npz', traces)
    from impls.evaluation.local_metric.report import pilot_audit
    result = pilot_audit(output, queries, traces, cfg, seconds)
    write(output / 'audit.json', result)
    if not result['valid']:
        raise ValueError('Pilot trace and independent recomputation disagree')
    if not smoke:
        plan = calibration_plan(queries, traces, cfg['radii_m'],
                                speed_delta=cfg['movement_pair_speed_delta'][body])
        if not result['continued_after_native_hit']:
            raise ValueError('Pilot has no observed trace continuing after native success')
        write(output / 'calibration_plan.json', plan)
    status(output, 'completed', stage=name, **bank, **result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('check', 'smoke', 'pilot', 'prepare', 'train', 'evaluate', 'report'))
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--datasets', type=Path)
    parser.add_argument('--inputs', type=Path, help='Frozen actor inventory JSON, or historical backup root')
    parser.add_argument('--root', type=Path)
    parser.add_argument('--body', choices=('point', 'ant', 'humanoid'), default='ant')
    parser.add_argument('--method')
    parser.add_argument('--platform', choices=('cpu', 'gpu'), default='gpu')
    args = parser.parse_args(argv)
    cfg = resolve(args.config)
    if args.phase == 'check':
        print(f"Validated {len(cfg['bodies']) * len(cfg['methods'])} actor conditions")
        return
    if not all((args.datasets, args.inputs, args.root)):
        parser.error('--root, --datasets and --inputs are required for execution')
    if args.body not in cfg['bodies'] or args.method and args.method not in cfg['methods']:
        parser.error('Requested body or method is absent from the registered configuration')
    if args.phase in ('pilot', 'smoke'):
        output = args.root / args.body / args.phase
        pilot(cfg, args.datasets, args.inputs, output, args.body, args.platform, args.phase == 'smoke')
    else:
        from impls.experiments.local_metric.execution import execute
        execute(args, cfg)
