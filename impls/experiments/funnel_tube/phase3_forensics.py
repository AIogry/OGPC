"""Replay Phase 3 observations with the frozen Phase 2 failure classifier."""

import argparse
import ast
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace

import numpy as np

from impls.experiments.navigation import iqe_port_eval
from impls.runtime.artifacts import read, write

from impls.experiments.funnel_tube.funnel_controller import FunnelController
from impls.experiments.funnel_tube.phase3_eval import ARMS, graph_root
from impls.experiments.funnel_tube.phase3_sweep import BODIES, METHODS


def load_classifier(path):
    script = path.read_text()
    _, marker, python = script.partition("<<'PY'\n")
    if not marker:
        raise ValueError('Missing Phase 2 classifier')
    source, _, _ = python.rpartition('\nPY')
    tree = ast.parse(source, filename=str(path))
    call = tree.body.pop()
    if not (isinstance(call, ast.Expr) and isinstance(call.value, ast.Call)
            and isinstance(call.value.func, ast.Name) and call.value.func.id == 'main'):
        raise ValueError('Unexpected Phase 2 classifier entry point')
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'ROOT'
                                             for target in node.targets))]
    scope = {'__name__': 'phase2_classifier', 'ROOT': path.parent}
    exec(compile(tree, str(path), 'exec'), scope)
    return scope['episode']


def funnel_replay(replay):
    class FunnelReplay(replay, FunnelController):
        def prepare(self, *args, **kwargs):
            super().prepare(*args, **kwargs)
            graph = self.query.graph
            self.fragment_offsets = {fragment.fragment_id: offset for fragment, offset in
                                     zip(graph.fragments, graph.frame_offsets[:-1], strict=True)}

        def logged_query(self, starts, goals, **kwargs):
            plan = super().logged_query(starts, goals, **kwargs)
            if plan.cost is None:
                return plan
            offsets = self.fragment_offsets
            a, b = plan.start_frame, plan.goal_frame
            annotated = replace(plan,
                                start_used_fallback=bool(starts[offsets[a[0]] + a[1]] > self.epsilon),
                                goal_used_fallback=bool(goals[offsets[b[0]] + b[1]] > self.epsilon))
            self.local.attempts[-1] = starts, goals, annotated
            return annotated

    return FunnelReplay


def replay_arm(args, arm, history, classify, thresholds, old, legacy, grid, *, arms=ARMS):
    target = args.root / 'closed-loop' / arm / args.body / args.method
    output = args.root / 'forensics' / arm / args.body / args.method / 'causes.json'
    if output.is_file():
        return
    weight, offpath = arms[arm]
    rollout_args = SimpleNamespace(body=args.body, graphs=graph_root(args.root, args.method, weight),
                                   datasets=args.datasets, training=args.training,
                                   aqm_networks=args.aqm_networks, workers=3)
    config = read(args.root / 'effective-config.json')
    settings = config['bodies'][args.body]
    records = read(target / 'iqe_port_graph/records.json')
    pairs = read(target / 'pairs.json')
    expected = np.array([r['steps'] for r in records])
    goals = np.asarray([r['goal'] for r in records])
    with np.load(target / 'iqe_port_graph/trajectories.npz', allow_pickle=False) as data:
        observations, offsets = data['observations'], data['observation_offsets']
        steps, actions = data['action_offsets'], data['actions']
    replay_cls = legacy['Replay']
    factory = replay_cls if offpath is None else partial(
        funnel_replay(replay_cls),
        r_attach=BODIES[args.body][2], offpath_mult=offpath, tangent_delta=3, scc_guard=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='ogpc-phase3-forensic-') as scratch:
        prior = iqe_port_eval.PortGraphController
        iqe_port_eval.PortGraphController = factory
        try:
            controller = iqe_port_eval._controller(rollout_args, settings, scratch, output.parent)
        finally:
            iqe_port_eval.PortGraphController = prior
        graph = controller.query.graph
        stage = np.asarray([int(f.rare) for f in graph.fragments])
        controller.prepare(len(records), grid, stage, {}, [False] * len(records),
                           settings['max_steps'], expected)
        try:
            batch = config['rollout_batch_size']
            for start in range(0, len(records), batch):
                ids = np.arange(start, start + batch)
                for t in range(expected[ids].max()):
                    live = ids[expected[ids] > t]
                    controller(observations[offsets[live] + t], goals[live], live, np.full(len(live), t))
        finally:
            controller.close()
        parity = []
        for i, pair in enumerate(pairs):
            observed, reference = controller.diagnostics(i), pair['iqe_port_graph']
            assert all(observed[name] == reference[name] for name in legacy['COUNTS']), (arm, i)
            assert observed.get('reverse_attachments') == reference.get('reverse_attachments'), (arm, i)
            error = abs(observed['mean_subgoal_iqe'] - reference['mean_subgoal_iqe'])
            assert error < 1e-8, (arm, i, error)
            parity.append(dict(diff={}, iqe_error=error))
        flat = np.concatenate([np.asarray(rows, float) for rows in controller.step_rows])
        ledger = {key: flat[:, i] for i, key in enumerate(legacy['STEP'])}
        height = np.empty(0) if args.body == 'point' else observations[:, 2 if args.body == 'ant' else 23]
        ledger.update(offsets=offsets, step_offsets=steps, trace_xy=observations[:, :2].astype(float),
                      height=height, action_norm=legacy['norm'](actions), packed_xy=controller.xy,
                      train_rows=graph.train_rows, fragment=controller.gframe, grid=grid.cells)
        meta = dict(records=records, plans=controller.plans, settings=settings, stage=stage,
                    quality={}, parity=parity)
        failures = []
        for i, record in enumerate(records):
            if record['success']:
                continue
            event, _ = classify(meta, ledger, i, 'funnel', args.body, args.method, thresholds)
            assert all(record[k] == old[i][k] for k in legacy['KEY'])
            detail = event['event']
            if (event['reason'] == 'unresolved_tracking_or_progress'
                    and detail['first_plan_t'] is not None and detail['first_plan_t'] >= 100
                    and detail['ample_terminal_progress'] and old[i]['success']
                    and event['metrics']['steps'] - detail['first_plan_t'] < old[i]['steps']):
                event['bucket'], event['reason'] = 1, 'delayed_first_route'
            failures.append({key: event[key] for key in ('task', 'episode', 'env_seed', 'actor_seed',
                                                         'bucket', 'reason', 'factors')})
    write(output, dict(episodes=len(records), max_replay_iqe_error=max(p['iqe_error'] for p in parity),
                       phase2_thresholds=thresholds,
                       phase2_classifier=history / 'aggregate.slurm', counts=Counter(f['bucket'] for f in failures),
                       failures=failures))
    print(f'{arm} {args.body}/{args.method}: classified {len(failures)} failures', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'history', 'old', 'datasets', 'training', 'aqm-networks'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--body', choices=BODIES, required=True)
    parser.add_argument('--method', choices=METHODS, required=True)
    args = parser.parse_args()
    history = args.history
    classifier = load_classifier(history / 'aggregate.slurm')
    legacy = runpy.run_path(str(history / 'impls/experiments/funnel_tube/phase2_forensics.py'))
    grid, _ = legacy['source_grid']()
    thresholds = read(history / 'aggregate.json')['thresholds'][args.body]
    old = read(args.old / args.body / args.method / 'iqe_port_graph/records.json')
    for arm in ARMS:
        replay_arm(args, arm, history, classifier, thresholds, old, legacy, grid)


if __name__ == '__main__':
    main()
