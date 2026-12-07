"""Execute one recorded-state reachability query per actor and target."""
from contextlib import ExitStack
import time

import numpy as np

from impls.runtime.artifacts import read, status, write


def restore(env, records, row):
    env.reset(seed=row['env_seed'], options={'task_id': 1})
    raw = env.unwrapped
    anchor, target = row['anchor'], row['target']
    raw.set_state(records.qpos[anchor].astype(float), records.qvel[anchor].astype(float))
    raw.set_goal(goal_xy=records.qpos[target, :2].astype(float))
    state = np.asarray(raw.get_ob(), np.float32)
    target_observation = records.observation[target]
    if not np.array_equal(raw.data.qpos, records.qpos[anchor]) or not np.array_equal(raw.data.qvel, records.qvel[anchor]):
        raise ValueError('Restored joint position or velocity differs from the record')
    if not np.array_equal(raw.get_xy(), records.qpos[anchor, :2]) or not np.array_equal(raw.cur_goal_xy, target_observation[:2]):
        raise ValueError('Restored physical start or goal differs from the record')
    delta = float(np.max(np.abs(state - records.observation[anchor])))
    if not np.allclose(state, records.observation[anchor], rtol=2.e-4, atol=2.e-4):
        raise ValueError(f'Observation readback differs at row {anchor}: max difference {delta:g}')
    return state, target_observation, delta


def run(policy, records, queries, budget, batch_size, output):
    import jax

    started = time.monotonic()
    trajectories = []
    split = jax.jit(jax.vmap(jax.random.split))
    with ExitStack() as cleanup:
        envs = []
        for _ in range(batch_size):
            env = policy.ogbench.make_env_and_datasets(
                policy.record['env'], env_only=True, terminate_at_goal=False)
            cleanup.callback(env.close)
            env.unwrapped.mujoco_renderer.close()
            if env.unwrapped._terminate_at_goal:
                raise ValueError('Position-only termination is still enabled')
            envs.append(env)
        for offset in range(0, len(queries), batch_size):
            group = queries[offset:offset + batch_size]
            n = len(group)
            padded = group + [group[-1]] * (batch_size - n)
            initial, targets, deltas = zip(*(restore(env, records, row) for env, row in zip(envs, padded)))
            states, targets = np.array(initial), np.asarray(targets)
            keys = np.stack([np.asarray(jax.random.PRNGKey(row['action_seed'])) for row in padded])
            live = np.arange(batch_size) < n
            reasons = ['budget'] * n
            official = [[] for _ in group]
            xy = [[env.unwrapped.get_xy().copy()] for env in envs[:n]]
            obs = [[st.copy()] for st in states[:n]]
            qpos = [[env.unwrapped.data.qpos.copy()] for env in envs[:n]]
            qvel = [[env.unwrapped.data.qvel.copy()] for env in envs[:n]]
            for step in range(1, budget + 1):
                pair = np.asarray(split(keys))
                keys = pair[:, 0]
                actions = policy.actions(states, targets, pair[:, 1])
                if not np.isfinite(actions[live]).all():
                    raise ValueError('Frozen actor produced a nonfinite action')
                for j in np.flatnonzero(live):
                    env = envs[j]
                    nxt, _, terminal, truncated, info = env.step(actions[j])
                    if not np.isfinite(nxt).all():
                        raise ValueError('Simulator produced a nonfinite observation')
                    states[j] = nxt
                    raw = env.unwrapped
                    xy[j].append(raw.get_xy().copy())
                    obs[j].append(states[j].copy())
                    qpos[j].append(raw.data.qpos.copy())
                    qvel[j].append(raw.data.qvel.copy())
                    if info.get('success'):
                        official[j].append(step)
                    if terminal or truncated:
                        live[j] = False
                        reasons[j] = 'environment_termination' if terminal else 'environment_truncation'
                if not live.any():
                    break
            for j, row in enumerate(group):
                points = np.asarray(xy[j])
                errors = np.linalg.norm(points - targets[j, :2], axis=1)
                if not np.isfinite(errors).all():
                    raise ValueError('Nonfinite recorded position')
                trajectories.append(dict(query=row['query'], errors=errors, xy=points,
                                         observations=np.asarray(obs[j]), qpos=np.asarray(qpos[j]),
                                         qvel=np.asarray(qvel[j]), native_hits=official[j],
                                         stop=reasons[j], initial_observation_delta=deltas[j]))
            if offset == 0 or offset + n == len(queries) or offset % (batch_size * 10) == 0:
                status(output, 'rolling_out', done=offset + n, total=len(queries),
                       seconds=time.monotonic() - started)
    return trajectories, time.monotonic() - started


def save_traces(path, trajectories):
    offsets = np.cumsum([0] + [len(trace['errors']) for trace in trajectories])
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, offsets=offsets,
                        **{key: np.concatenate([t[key] for t in trajectories]) for key in
                           ('xy', 'errors', 'observations', 'qpos', 'qvel')})
    temporary.replace(path)
    write(path.with_suffix('.json'), [
        {key: trace[key] for key in ('query', 'native_hits', 'stop', 'initial_observation_delta')}
        for trace in trajectories])


def load_traces(path):
    metadata = read(path.with_suffix('.json'))
    with np.load(path, allow_pickle=False) as data:
        errors = data['errors']
        xy = data['xy']
        offsets = data['offsets']
    return [dict(row, errors=errors[a:b], xy=xy[a:b])
            for row, a, b in zip(metadata, offsets[:-1], offsets[1:], strict=True)]
