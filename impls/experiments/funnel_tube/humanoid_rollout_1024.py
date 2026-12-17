"""Extend the signed Job 5388 Humanoid rollout bank on the CPU."""
import argparse
from pathlib import Path

import numpy as np

from impls.evaluation.local_metric.bank import Records
from impls.evaluation.local_metric.report import first_hit
from impls.evaluation.local_metric.rollout import load_traces, run
from impls.experiments.local_metric.study import open_policy
from impls.runtime.artifacts import read, sha, status, write


METHODS = ('gcbc', 'gciql', 'gcivl')
RADII = (0.2, 0.5)
PREFIX = 256
HORIZON = 1024
ENV = 'humanoidmaze-giant-stitch-v0'


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f'Input hash changed: {path}')


def arrival_record(query, trace, historical):
    length = len(trace['errors']) - 1
    if (query['query'] != trace['query'] or any(historical[k] != v for k, v in query.items())
            or not 0 <= length <= HORIZON or (trace['stop'] == 'budget' and length != HORIZON)):
        raise ValueError(f'Rollout identity or horizon differs at query {query["query"]}')
    result = dict(query, observed_steps=length, stop=trace['stop'])
    for radius in RADII:
        key = f'{radius:g}'
        old = historical['hits'][key]
        prefix = first_hit(trace['errors'], radius, PREFIX)
        extended = first_hit(trace['errors'], radius, HORIZON)
        result.update({
            f'steps_{key}m_5388': old, f'steps_{key}m_at_256': prefix,
            f'steps_{key}m': extended, f'reached_{key}m': extended is not None,
            f'reached_{key}m_at_256': prefix is not None,
            f'reached_{key}m_at_1024': extended is not None,
            f'parity_{key}m_outcome': (prefix is None) == (old is None),
            f'parity_{key}m_first_step': prefix == old,
        })
    return result


def evaluate(args):
    folder = args.rollouts / 'humanoid'
    request = read(folder / 'request.json')
    config = request['config']
    batch = config['rollout_batch_size']
    bank = read(folder / 'queries.json')
    if (request['smoke'] or config['rollout_steps'] != PREFIX
            or tuple(config['radii_m']) != RADII or batch != 16
            or [row['query'] for row in bank] != list(range(800))):
        raise ValueError('Expected the formal Job 5388 Humanoid request and bank')
    directory = folder / args.method
    files = read(directory / 'completion.json')
    for name in ('queries.json', 'comparison.json', 'trajectories.npz', 'trajectories.json'):
        checked(directory / name, files[name])
    historical = read(directory / 'queries.json')
    historical_traces = load_traces(directory / 'trajectories.npz')
    for query, row, trace in zip(bank, historical, historical_traces, strict=True):
        if (any(row[k] != v for k, v in query.items()) or row['query'] != trace['query']
                or row['observed_steps'] != len(trace['errors']) - 1
                or any(first_hit(trace['errors'], r, PREFIX) != row['hits'][f'{r:g}'] for r in RADII)):
            raise ValueError(f'Historical trace differs from signed record for query {query["query"]}')
    val = args.datasets / f'{ENV}-val.npz'
    checked(val, request['data']['validation'])
    validation = Records.load(val)
    unique = np.unique([(row['anchor'], row['target']) for row in bank])
    frames = Records(validation.observation[unique], validation.qpos[unique],
                     validation.qvel[unique], validation.end, validation.episode[unique])
    del validation
    compact = [dict(row, anchor=int(np.searchsorted(unique, row['anchor'])),
                    target=int(np.searchsorted(unique, row['target']))) for row in bank]
    with np.load(directory / 'trajectories.npz', allow_pickle=False) as old_states:
        offsets = old_states['offsets'][:-1]
        starts = [row['anchor'] for row in compact]
        np.testing.assert_array_equal(old_states['qpos'][offsets], frames.qpos[starts])
        np.testing.assert_array_equal(old_states['qvel'][offsets], frames.qvel[starts])

    record = request['actors'][args.method]
    if (record['method'], record['env'], record['seed'], record['updates']) != (
            args.method, ENV, 0, 1_000_000):
        raise ValueError('Unexpected frozen actor in Job 5388 request')
    checked(Path(record['checkpoint']), record['checkpoint_sha256'])
    checked(Path(record['artifacts']) / 'flags.json', record['flags_sha256'])
    output = args.output / args.method
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'completion.json').exists():
        raise FileExistsError(f'Completed rollout exists: {output}')
    policy = open_policy(record, 'cpu')
    rows, errors, seconds = [], [], 0.
    try:
        # Each chunk starts at a historical batch boundary and uses the same padded batch shape.
        for lo in range(0, len(bank), batch * 10):
            traces, elapsed = run(policy, frames, compact[lo:lo + batch * 10], HORIZON, batch, output)
            seconds += elapsed
            for query, trace, old, old_trace in zip(
                    bank[lo:lo + len(traces)], traces, historical[lo:lo + len(traces)],
                    historical_traces[lo:lo + len(traces)], strict=True):
                row = arrival_record(query, trace, old)
                n = min(len(old_trace['errors']), len(trace['errors']), PREFIX + 1)
                row['prefix_max_abs_error_difference_m'] = float(
                    np.max(np.abs(trace['errors'][:n] - old_trace['errors'][:n])))
                rows.append(row)
                errors.append(trace['errors'])
            status(output, 'extended_rollout', done=len(rows), total=len(bank), seconds=seconds)
    finally:
        policy.env.close()
    if len(rows) != len(bank):
        raise ValueError('Incomplete extended rollout bank')
    temporary = output / 'errors.tmp.npz'
    np.savez_compressed(temporary, errors=np.concatenate(errors),
                        offsets=np.cumsum([0] + [len(e) for e in errors]))
    temporary.replace(output / 'errors.npz')
    write(output / 'arrivals.json', rows)
    write(output / 'inputs.json', dict(
        bank_sha256=sha(folder / 'queries.json'), request_sha256=sha(folder / 'request.json'),
        validation_sha256=request['data']['validation'], historical_files=files,
        actor=record, platform='cpu', jax=policy.jax.__version__, method=args.method,
        prefix=PREFIX, horizon=HORIZON, batch_size=batch, rollout_seconds=seconds))
    write(output / 'completion.json', {name: sha(output / name)
                                       for name in ('arrivals.json', 'errors.npz', 'inputs.json')})
    status(output, 'completed', queries=len(rows), rollout_seconds=seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('datasets', 'rollouts', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--method', choices=METHODS, required=True)
    evaluate(parser.parse_args())


if __name__ == '__main__':
    main()
