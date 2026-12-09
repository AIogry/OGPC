"""Compare historical and maintained policy loaders using immutable checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from impls.runtime.artifacts import read, sha, write, use_local_diagnostics


def state_digest(value):
    digest = hashlib.sha256()

    def visit(item):
        if item is None:
            digest.update(b'none')
        elif isinstance(item, dict):
            for key in sorted(item):
                digest.update(str(key).encode())
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            for element in item:
                visit(element)
        else:
            array = np.asarray(item)
            digest.update(str((array.dtype, array.shape)).encode())
            digest.update(array.tobytes())

    visit(value)
    return digest.hexdigest()


def probe(root, model, implementation):
    import flax.serialization
    import jax

    record = next(row for row in read(root / 'inventory.json')['selected'] if row['id'] == model)
    if implementation == 'reference':
        use_local_diagnostics()
        from diagnostics.adapter import Policy
    else:
        from impls.agents.frozen import Policy
    policy = Policy(record, platform='cpu')
    states, goals, keys = [], [], []
    physics, rollout_actions = [], []
    try:
        for task in range(1, 6):
            state, info = policy.env.reset(seed=2026120200 + task, options={'task_id': task})
            states.append(state.copy())
            goals.append(info['goal'].copy())
            keys.append(np.asarray(jax.random.PRNGKey(task)))
            for step in range(3):
                action = policy.actions(state[None], info['goal'][None], np.asarray(keys[-1])[None])[0]
                state, _, terminated, truncated, _ = policy.env.step(action)
                rollout_actions.append(action)
                physics.append(np.concatenate((policy.env.unwrapped.data.qpos.copy(),
                                               policy.env.unwrapped.data.qvel.copy())))
                if terminated or truncated:
                    break
        observations = np.asarray(states)
        targets = np.asarray(goals)
        random_keys = np.asarray(keys)
        # Cover same-state, final-goal and cross-task commands on the same body.
        commands = np.concatenate((targets, observations, np.roll(targets, 1, axis=0)))
        queries = np.tile(observations, (3, 1))
        query_keys = np.tile(random_keys, (3, 1))
        actions = policy.actions(queries, commands, query_keys)
        scalar_actions = np.concatenate([policy.actions(s[None], g[None], k[None])
                                         for s, g, k in zip(queries, commands, query_keys)])
        digest = state_digest(flax.serialization.to_state_dict(jax.device_get(policy.agent)))
        output = root / implementation / model
        output.mkdir(parents=True, exist_ok=True)
        np.savez(output / 'outputs.npz', states=queries, goals=commands, keys=query_keys,
                 actions=actions, scalar_actions=scalar_actions, physics=np.asarray(physics),
                 rollout_actions=np.asarray(rollout_actions))
        write(output / 'result.json', dict(model=model, checkpoint_sha256=sha(record['checkpoint']),
              complete_state_sha256=digest, queries=len(queries), physical_steps=len(physics),
              output_sha256=sha(output / 'outputs.npz'), implementation=implementation))
    finally:
        policy.env.close()


def compare(root, model):
    paths = [root / name / model for name in ('reference', 'candidate')]
    records = [read(path / 'result.json') for path in paths]
    for field in ('checkpoint_sha256', 'complete_state_sha256', 'queries', 'physical_steps'):
        if records[0][field] != records[1][field]:
            raise ValueError(f'{model}: {field} changed')
    with np.load(paths[0] / 'outputs.npz') as before, np.load(paths[1] / 'outputs.npz') as after:
        if before.files != after.files:
            raise ValueError(f'{model}: output fields differ')
        for field in before.files:
            if not np.array_equal(before[field], after[field]):
                raise ValueError(f'{model}: {field} differs')
    return dict(model=model, passed=True, **{key: records[0][key] for key in
                ('checkpoint_sha256', 'complete_state_sha256', 'queries', 'physical_steps')})


def replay_model(root, model):
    from impls.agents.frozen import Policy
    from impls.evaluation.graph_eval.tasks import _cohort, _simulate
    from impls.experiments.graph_inputs import load_stitch_graph

    original = Path(read(root / 'protocol.json')['graph_parent']).resolve()
    record = next(row for row in read(original / 'inventory.json')['selected'] if row['id'] == model)
    parent = Path(read(original / 'config.json')['stitch_root']).resolve()
    body, cases, metadata, _ = _cohort(parent, record, 'official')
    graph = load_stitch_graph(original, body.removesuffix('maze'))
    use_local_diagnostics()
    policy = Policy(record, platform='cpu')
    outcomes = []
    try:
        for condition, source, bank, routes in [('NATIVE', parent, 'official', None),
                                                 ('EXACT_G4', original, 'exact_g4', graph)]:
            output = root / 'closed_loop' / model / condition
            output.mkdir(parents=True, exist_ok=True)
            rows = _simulate(policy, 'official', cases[:1], metadata, output, 1, routes)
            receipt = read(source / 'evaluations' / model / bank / 'result.json')
            ledger = source / receipt['records']
            old_rows = read(ledger)
            old = old_rows[0]
            if any(old[key] != rows[0][key] for key in ('task', 'episode', 'success', 'steps', 'goal', 'first_action')):
                raise ValueError(f'{model}/{condition}: replay outcome changed')
            with np.load(ledger.parent / 'trajectories.npz') as expected, np.load(output / 'trajectories.npz') as actual:
                for field, offsets in [('actions', 'action_offsets'), ('physical_xy', 'observation_offsets')]:
                    a, b = expected[offsets][:2]
                    if not np.array_equal(expected[field][a:b], actual[field]):
                        raise ValueError(f'{model}/{condition}: {field} changed during replay')
            outcomes.append(dict(condition=condition, task=old['task'], episode=old['episode'],
                                 success=old['success'], steps=old['steps'], passed=True,
                                 reference_records_sha256=sha(ledger),
                                 trajectory_sha256=sha(output / 'trajectories.npz')))
            write(output / 'records.json', rows)
        write(root / 'closed_loop' / model / 'audit.json', dict(model=model, passed=True, conditions=outcomes))
    finally:
        policy.env.close()


def run(root, workers):
    models = [row['id'] for row in read(root / 'inventory.json')['selected']]
    environment = dict(os.environ, JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='',
                       OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       MUJOCO_GL='egl', PYTHONDONTWRITEBYTECODE='1')
    cores = sorted(os.sched_getaffinity(0))

    def evaluate(index_model):
        index, model = index_model
        for implementation in ('reference', 'candidate'):
            output = root / implementation / model
            output.mkdir(parents=True, exist_ok=True)
            if (output / 'result.json').exists():
                result = read(output / 'result.json')
                if sha(output / 'outputs.npz') != result['output_sha256']:
                    raise ValueError(f'Probe outputs changed at {output}')
                continue
            command = ['taskset', '-c', str(cores[index % workers]), sys.executable, '-m',
                       'impls.legacy.evaluation.checkpoint_compatibility', 'probe', '--root', str(root),
                       '--model', model, '--implementation', implementation]
            with (output / 'process.log').open('w') as log:
                subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = compare(root, model)
        write(root / 'comparisons' / (model + '.json'), result)
        print(json.dumps(result), flush=True)
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(evaluate, enumerate(models)))
    write(root / 'checkpoint_audit.json', dict(passed=True, models=len(results), results=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('probe', 'run', 'replay-model'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--model')
    parser.add_argument('--implementation', choices=('reference', 'candidate'))
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if args.action == 'probe':
        probe(args.root.resolve(), args.model, args.implementation)
    elif args.action == 'replay-model':
        replay_model(args.root.resolve(), args.model)
    else:
        run(args.root.resolve(), args.workers)


if __name__ == '__main__':
    main()
