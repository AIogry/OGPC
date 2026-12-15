"""Run one paired body/policy cell using the exact 8095 rollout machinery."""
import argparse
import os
from pathlib import Path
import time

import numpy as np

from impls.agents.frozen import Policy
from impls.evaluation import rollouts
from impls.runtime.artifacts import read, sha, status, write
from .controller import ARMS, Controller
from .metric import BODIES, EVAL_SEED, LIMITS, METHODS, SOURCE, Kernel, restore_metric

MATCH_FIELDS = ('task', 'episode', 'env_seed', 'actor_seed')
PORT = 'iqe_port_graph'
NATIVE = 'native'


def exact_float_array(actual, reference):
    a = np.asarray(actual, dtype='<f8')
    b = np.asarray(reference, dtype='<f8')
    return a.shape == b.shape and a.tobytes() == b.tobytes()


def match_episode(actual, reference):
    if any(actual[field] != reference[field] for field in MATCH_FIELDS):
        raise ValueError(f'Episode key or seed mismatch: {actual["task"]}/{actual["episode"]}')
    for field in ('initial_state', 'goal'):
        if not exact_float_array(actual[field], reference[field]):
            raise ValueError(f'Float-exact {field} mismatch: {actual["task"]}/{actual["episode"]}')


def load_baseline(body, method, *, baseline, training):
    cell = baseline / body / method
    request, policy = (read(cell / name) for name in ('request.json', 'policy.json'))
    source_request = training / body / 'request.json'
    source = read(source_request)
    record = source['actors'][method]
    checkpoint = Path(record['checkpoint'])
    artifacts = Path(record['artifacts'])
    sidecar = read(artifacts / 'checkpoint_1000000.json')
    if (request['slurm_job'] != '8095' or read(cell / 'status.json')['status'] != 'completed'
            or policy['eval_seed'] != EVAL_SEED or policy['official_limit'] != LIMITS[body]
            or policy['tested_limit'] != LIMITS[body] or source['smoke']
            or request['mujoco_gl'] != 'egl' or request['config']['rollout_batch_size'] != 10
            or request['config']['episodes_per_task'] != 10 or request['config']['policy_seed'] != 0
            or sha(source_request) != policy['source_request_sha256']
            or record != policy['record'] or record['status'] != 'completed'
            or record['method'] != method or record['env'] != f'{body}maze-giant-stitch-v0'
            or record['seed'] != 0 or record['updates'] != 1000000 or checkpoint.parent != artifacts
            or record['checkpoint_sha256'] != sidecar['sha256']
            or sha(artifacts / 'flags.json') != record['flags_sha256']):
        raise ValueError(f'Frozen 8095 actor identity failed: {body}/{method}')
    digest = sha(checkpoint)
    if digest != record['checkpoint_sha256']:
        raise ValueError(f'Actor checkpoint SHA-256 mismatch: {checkpoint}')
    paths = dict(schedule=cell / 'episodes.json',
                 native=cell / NATIVE / 'records.json', port=cell / PORT / 'records.json')
    hashes = {key: sha(path) for key, path in paths.items()}
    tasks, native, port = (read(paths[key]) for key in ('schedule', 'native', 'port'))
    if [(row['task'], row['episode']) for row in tasks] != [
            (task, episode) for task in range(1, 6) for episode in range(10)]:
        raise ValueError(f'8095 schedule is incomplete: {body}/{method}')
    for task, a, b in zip(tasks, native, port, strict=True):
        if any(a[key] != value or b[key] != value for key, value in task.items()):
            raise ValueError(f'8095 seeds disagree: {body}/{method}/{task}')
        match_episode(a, b)
        if not all(0 < row['steps'] <= LIMITS[body] for row in (a, b)):
            raise ValueError(f'8095 step limits disagree: {body}/{method}/{task}')
    return record, request['config'], tasks, native, port, dict(
        files=paths, sha256=hashes, checkpoint=checkpoint, checkpoint_sha256=digest,
        source_request=source_request, source_request_sha256=sha(source_request))


def load_keypoints(root, body, *, baseline, training, aqm_networks):
    directory = root / 'keypoints' / body
    meta = read(directory / 'calibration.json')
    archive = directory / 'keypoints.npz'
    if sha(archive) != meta['keypoints_sha256']:
        raise ValueError(f'Frozen keypoints changed: {archive}')
    checkpoint = training / body / 'metric/iqe-1000000.msgpack'
    expected = read(baseline / body / 'gcbc/inputs.json')['sha256']
    for key, path in (('checkpoint', checkpoint), ('official_aqm', aqm_networks)):
        if sha(path) != expected[key] or meta['sha256'][key] != expected[key]:
            raise ValueError(f'Frozen IQE SHA-256 mismatch: {path}')
    with np.load(archive, allow_pickle=False) as data:
        rows, observations, phi, alpha, distances = (
            data[key] for key in ('rows', 'observations', 'phi', 'alpha', 'distances'))
    encode, receipt = restore_metric(checkpoint, observations, aqm_networks)
    witness_phi, witness_alpha = encode(observations[:24])
    np.testing.assert_allclose(witness_phi, phi[:24], rtol=1e-5, atol=1e-4)
    np.testing.assert_array_equal(witness_alpha, alpha)
    return encode, observations, phi, alpha, distances, dict(
        count=len(rows), R=meta['selected_R'], keypoint_sha256=sha(archive),
        calibration_sha256=sha(directory / 'calibration.json'), encoder=receipt)


def run(args, output):
    started = time.monotonic()
    record, config, tasks, native, port, baseline_identity = load_baseline(
        args.body, args.method, baseline=args.baseline, training=args.training)
    policy = Policy(record, platform='cpu')
    try:
        limit = LIMITS[args.body]
        official = policy.env.spec.max_episode_steps
        if (policy.reproducibility['eval_seed'] != EVAL_SEED or official != limit
                or config['bodies'][args.body]['max_steps'] != limit
                or policy.env.unwrapped.num_tasks != 5
                or not policy.source.is_relative_to(SOURCE / 'vendor/teachers/navigation')):
            raise ValueError('Wrong official rollout protocol')
        if rollouts.make_tasks(policy, 10) != tasks:
            raise ValueError('Re-derived episode seeds disagree with 8095')
        if args.preflight:
            tasks, native, port, limit = tasks[:2], native[:2], port[:2], 30
        lookup = {(r['task'], r['episode']): r for r in native}

        def verify_reset(_env, state, info, job):
            # Frozen rollouts serialize observation histories in float32 and goals
            # at the environment's original precision. Use the same representations.
            match_episode(dict(job, initial_state=np.asarray(state, dtype=np.float32),
                               goal=info['goal']), lookup[job['task'], job['episode']])
            return state, info, {}

        encode, obs, phi, alpha, distances, keypoints_identity = load_keypoints(
            args.root, args.body, baseline=args.baseline, training=args.training,
            aqm_networks=args.aqm_networks)
        kernel = Kernel(args.kernel)
        write(output / 'episodes.json', tasks)
        if not args.preflight and sha(output / 'episodes.json') != baseline_identity['sha256']['schedule']:
            raise ValueError('Formal episode schedule is not byte-identical')
        write(output / 'inputs.json', dict(baseline=baseline_identity, keypoints=keypoints_identity,
                                         eval_seed=EVAL_SEED, tested_limit=limit, official_limit=official,
                                         slurm_job=os.environ['SLURM_JOB_ID'],
                                         policy_source=policy.source, temperature=0.,
                                         rollout_batch_size=config['rollout_batch_size']))
        pairs = [dict(job, initial_state=a['initial_state'], goal=a['goal'],
                      native={k: a[k] for k in ('success', 'steps')},
                      iqe_port_graph={k: b[k] for k in ('success', 'steps')})
                 for job, a, b in zip(tasks, native, port, strict=True)]
        for arm in ARMS:
            status(output, 'rolling_out', arm=arm)
            controller = Controller(arm, kernel, encode, obs, phi, alpha, distances,
                                    config['rollout_batch_size'])
            directory = output / arm
            directory.mkdir()
            rollouts.run(policy, directory, config, variant='generalization', task_rows=tasks,
                         step_limit=limit, initializer=verify_reset, goal_provider=controller,
                         audit_native_reproduction=False)
            rows = read(directory / 'records.json')
            diagnostics = controller.save_diagnostics(directory / 'controller_steps.npz', rows)
            for pair, row, diag in zip(pairs, rows, diagnostics, strict=True):
                match_episode(row, pair)
                if not 0 < row['steps'] <= limit:
                    raise ValueError('Rollout exceeded official step budget')
                pair[arm] = dict(success=row['success'], steps=row['steps'], **diag)
            del controller
        for pair in pairs:
            for field in ('delta', 'directed_edges', 'reachable_fraction', 'start_reaches_goal'):
                if pair[ARMS[0]][field] != pair[ARMS[1]][field]:
                    raise ValueError('AQM arms disagree on the initial graph')
    finally:
        policy.env.close()
    write(output / 'pairs.json', pairs)
    status(output, 'completed', paired_episodes=len(pairs), matched_rollouts=len(pairs) * len(ARMS),
           seconds=time.monotonic() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--kernel', type=Path, required=True)
    parser.add_argument('--body', choices=BODIES, required=True)
    parser.add_argument('--method', choices=METHODS, required=True)
    for name in ('baseline', 'training', 'aqm-networks'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if (os.environ.get('JAX_PLATFORMS') != 'cpu' or os.environ.get('SLURM_JOB_GPUS')
            or os.environ.get('SLURM_STEP_GPUS') or os.environ.get('CUDA_VISIBLE_DEVICES') != ''
            or not os.environ.get('SLURM_JOB_ID')):
        parser.error('Use a CPU-only Slurm allocation')
    if args.preflight and args.method != 'gcbc':
        parser.error('The preflight is locked to GCBC')
    root = args.root / 'preflight' if args.preflight else args.root
    output = root / args.body / args.method
    output.mkdir(parents=True, exist_ok=False)
    try:
        run(args, output)
    except Exception as exc:
        status(output, 'failed', error=str(exc))
        raise


if __name__ == '__main__':
    main()
