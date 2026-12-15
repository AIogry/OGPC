"""Run one paired CPU Giant-Stitch frozen-policy / IQE port graph evaluation."""
import argparse
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from impls.agents.frozen import Policy
from impls.controllers.port_graph import PortGraphController
from impls.data.episodes import load_stitch_observations
from impls.evaluation import rollouts
from impls.experiments.metric_test.scoring import restore
from impls.experiments.trajectory_audit.preprocess_run import DEFAULT as P0_CONFIG
from impls.graphs.port_graph import PortGraph
from impls.graphs.port_graph_iqe import IQEPortMetric
from impls.runtime.artifacts import read, sha, status, write


ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / 'configs/graph_evaluation/giant_stitch_iqe_port_graph_eval.json'
OFFICIAL_LIMITS = dict(point=1000, ant=1000, humanoid=4000)


def _controller(args, settings, scratch, output):
    body = args.body
    graph_dir = args.graphs / body
    graph_path = args.graphs / settings['graph']
    archive = args.datasets / f'{body}maze-giant-stitch-v0.npz'
    checkpoint = args.training / body / 'metric/iqe-1000000.msgpack'
    index_path = graph_dir / 'iqe_feature_index.npz'
    features_path = graph_dir / 'iqe_features.npy'
    files = dict(graph=graph_path, archive=archive, checkpoint=checkpoint,
                 official_aqm=args.aqm_networks, index=index_path, features=features_path)
    if 'seam_mask' in settings:
        files['seam_mask'] = args.graphs / settings['seam_mask']
    hashes = {key: sha(path) for key, path in files.items()}
    graph_summary = read(graph_path.with_name('summary.json'))
    identity = read(graph_dir / 'inputs.json')['sha256']
    if (hashes['graph'] != graph_summary['graph_sha256']
            or any(hashes[key] != identity[key] for key in ('archive', 'checkpoint', 'official_aqm'))):
        raise ValueError('Inputs disagree with frozen graph provenance')

    graph = PortGraph.load(graph_path)
    if graph.eps_seam != settings['eps_seam']:
        raise ValueError('Graph epsilon disagrees with the evaluation config')
    mask = None
    if 'seam_mask' in files:
        with np.load(files['seam_mask'], allow_pickle=False) as seam_data:
            mask = seam_data['symmetric_keep']
        np.testing.assert_array_equal(mask, graph.edges[graph.seam_mask]['c_iqe'] <= graph.eps_seam)
    observations, starts, ends = load_stitch_observations(archive, body)
    if any(not starts[f.episode] <= f.first <= f.last <= ends[f.episode] for f in graph.fragments):
        raise ValueError('Fragment crosses a train episode boundary')
    frame_rows = graph.train_rows
    observations = observations[frame_rows]

    with np.load(index_path, allow_pickle=False) as index:
        rows, alpha, pivot_rows = (index[key] for key in ('train_rows', 'alpha', 'pivot_train_rows'))
    cached = np.load(features_path, mmap_mode='r', allow_pickle=False)
    if len(rows) != len(cached) or (np.diff(rows) <= 0).any():
        raise ValueError('Invalid IQE feature index')
    frames = np.searchsorted(rows, frame_rows)
    pivots = np.searchsorted(rows, pivot_rows)
    np.testing.assert_array_equal(rows[frames], frame_rows)
    np.testing.assert_array_equal(rows[pivots], pivot_rows)
    encode, encoder = restore(checkpoint, args.aqm_networks, read(P0_CONFIG)['checkpoint'], observations)
    witnesses = np.linspace(0, len(frames) - 1, 24, dtype=int)
    witness_features, witness_alpha = encode(observations[witnesses])
    np.testing.assert_allclose(witness_features, cached[frames[witnesses]], rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(witness_alpha, alpha)
    metric = IQEPortMetric(scratch, alpha, cached[pivots])
    controller = PortGraphController(
        graph, metric, encode, observations, cached[frames], seam_keep=mask,
        beta=settings['beta'], lookahead_iqe=settings['lookahead_iqe'],
        replan_interval=settings['replan_interval'], workers=args.workers, attachment_pivots=16)
    write(output / 'inputs.json', dict(paths=files, sha256=hashes, encoder=encoder,
                                     fragments=len(graph.fragments), frames=len(frames),
                                     seams=int(graph.seam_mask.sum()),
                                     kept_seams=int(mask.sum() if mask is not None else graph.seam_mask.sum())))
    return controller


def _pair_records(output, controller, tasks, limit):
    native = read(output / 'native/records.json')
    guided = read(output / 'iqe_port_graph/records.json')
    pairs = []
    for index, (task, a, b) in enumerate(zip(tasks, native, guided, strict=True)):
        if (any(a[key] != value or b[key] != value for key, value in task.items())
                or any(a[key] != b[key] for key in ('initial_state', 'goal'))
                or not all(0 < row['steps'] <= limit for row in (a, b))):
            raise ValueError(f'Paired episode input or budget mismatch at row {index}')
        pair = dict(task)
        for name, record in (('native', a), ('iqe_port_graph', b)):
            pair[name] = {key: record[key] for key in ('success', 'steps')}
        pair['iqe_port_graph'].update(controller.diagnostics(index))
        pairs.append(pair)
    write(output / 'pairs.json', pairs)
    return pairs


def _summarize(pairs):
    summary = dict(pairs=len(pairs))
    for arm in ('native', 'iqe_port_graph'):
        rows = [pair[arm] for pair in pairs]
        steps = [r['steps'] for r in rows if r['success']]
        summary[arm] = dict(successes=len(steps), success_rate=len(steps) / len(rows),
                            mean_steps_on_success=np.mean(steps) if steps else None)
        if arm == 'iqe_port_graph':
            summary[arm].update({field: sum(r[field] for r in rows) for field in (
                'replans', 'strict_plans', 'fallback_plans', 'failed_plans',
                'off_path_replans', 'used_fallback')})
            summary[arm]['mean_subgoal_iqe'] = np.average(
                [r['mean_subgoal_iqe'] for r in rows], weights=[r['steps'] for r in rows])
    summary['paired_outcomes'] = {
        label: sum(p['native']['success'] == a and p['iqe_port_graph']['success'] == b for p in pairs)
        for label, a, b in (('both', True, True), ('native_only', True, False),
                            ('graph_only', False, True), ('neither', False, False))}
    return summary


def run(args, config, output):
    started = time.monotonic()
    settings = config['bodies'][args.body]
    record_path = args.training / args.body / 'request.json'
    source = read(record_path)
    record = source['actors'][args.method]
    checkpoint, artifacts = Path(record['checkpoint']), Path(record['artifacts'])
    if (source['smoke'] or record['method'] != args.method or record['status'] != 'completed'
            or record['env'] != f'{args.body}maze-giant-stitch-v0'
            or record['seed'] != config['policy_seed'] or record['updates'] != config['checkpoint_step']
            or not artifacts.resolve().is_relative_to(args.policy_inputs.resolve())
            or checkpoint.parent != artifacts
            or read(checkpoint.with_name(f"checkpoint_{record['updates']}.json"))['sha256'] != record['checkpoint_sha256']
            or sha(artifacts / 'flags.json') != record['flags_sha256']):
        raise ValueError('Frozen policy does not match the staged 5388 identity')
    status(output, 'restoring', body=args.body, method=args.method)
    policy = Policy(record, platform='cpu')
    try:
        official = policy.env.spec.max_episode_steps
        if settings['max_steps'] != official or official != OFFICIAL_LIMITS[args.body]:
            raise ValueError(f'Unexpected official step limit {official} for {args.body}')
        if policy.env.unwrapped.num_tasks != 5:
            raise ValueError('Expected the five official Giant tasks')
        tasks = rollouts.make_tasks(policy, config['episodes_per_task'])
        limit = official
        if args.preflight:
            tasks = tasks[:2]
            limit = args.preflight
        write(output / 'policy.json', dict(record=record, source_request=record_path,
                                         source_request_sha256=sha(record_path),
                                         eval_seed=policy.reproducibility['eval_seed'],
                                         devices=[str(d) for d in policy.jax.devices()],
                                         official_limit=official, tested_limit=limit))
        write(output / 'episodes.json', tasks)
        with tempfile.TemporaryDirectory(prefix='ogpc-iqe-port-eval-') as scratch:
            status(output, 'loading_graph')
            controller = _controller(args, settings, scratch, output)
            try:
                arms = {}
                for arm, variant in (('native', 'native'), ('iqe_port_graph', 'generalization')):
                    status(output, 'rolling_out', arm=arm)
                    directory = output / arm
                    directory.mkdir()
                    arms[arm] = rollouts.run(
                        policy, directory, config, variant=variant, task_rows=tasks, step_limit=limit,
                        goal_provider=controller if arm == 'iqe_port_graph' else None,
                        audit_native_reproduction=False)
                pairs = _pair_records(output, controller, tasks, limit)
            finally:
                controller.close()
    finally:
        policy.env.close()
    write(output / 'summary.json', dict(
        body=args.body, method=args.method, overall=_summarize(pairs),
        by_task={str(t): _summarize([r for r in pairs if r['task'] == t])
                 for t in sorted({r['task'] for r in pairs})},
        arm_seconds={arm: summary['seconds'] for arm, summary in arms.items()},
        runtime_seconds=time.monotonic() - started))
    status(output, 'completed', pairs=len(pairs), runtime_seconds=time.monotonic() - started)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT)
    for name in ('graphs', 'datasets', 'training', 'policy-inputs', 'aqm-networks', 'root'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--body', choices=tuple(OFFICIAL_LIMITS), required=True)
    parser.add_argument('--method', choices=('gcbc', 'gciql', 'gcivl'), required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--preflight', type=int, metavar='STEPS', help='Smoke-test two paired episodes')
    args = parser.parse_args(argv)
    affinity = sorted(os.sched_getaffinity(0))
    if (os.environ.get('JAX_PLATFORMS') != 'cpu' or os.environ.get('SLURM_JOB_GPUS')
            or os.environ.get('SLURM_STEP_GPUS') or not 0 < args.workers <= len(affinity)):
        parser.error('A CPU-only runtime is required')
    config = read(args.config)
    if (config['schema_version'] != 1 or config['episodes_per_task'] != 10
            or args.method not in config['methods'] or config['rollout_batch_size'] < 1
            or args.preflight is not None and not 0 < args.preflight <= OFFICIAL_LIMITS[args.body]):
        parser.error('Invalid Giant-Stitch evaluation configuration')
    output = args.root / args.body / args.method
    output.mkdir(parents=True, exist_ok=False)
    write(output / 'request.json', dict(argv=argv, config=config, config_sha256=sha(args.config),
                                       source_root=ROOT, cpus=affinity, workers=args.workers,
                                       slurm_job=os.environ.get('SLURM_JOB_ID'),
                                       mujoco_gl=os.environ.get('MUJOCO_GL')))
    try:
        run(args, config, output)
    except Exception as exc:
        status(output, 'failed', error=str(exc))
        raise
