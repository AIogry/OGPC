"""Directed AQM graph initialization and per-step waypoint selection."""
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

ARMS = ('aqm_static', 'aqm_timeout_pruning')
COUNTERS = ('timeouts', 'prune_events', 'edges_removed', 'vertices_isolated',
            'fw_recomputes', 'goal_timeout_reselect', 'disconnections', 'direct_to_goal')


def cutoff(distances, xp=np):
    diagonal = xp.eye(distances.shape[0], dtype=bool)
    return 2. * xp.max(xp.min(xp.where(diagonal, xp.inf, distances), axis=1))


def graph_weights(distances, delta):
    weights = np.where(distances <= delta, distances, np.inf)
    np.fill_diagonal(weights, 0.)
    return weights


@dataclass(frozen=True)
class Decision:
    index: int
    distance: float
    disconnected: bool
    direct: bool


class Plan:
    def __init__(self, distances, shortest_paths, *, timeout=False):
        self.delta = float(cutoff(distances))
        self.weights = graph_weights(distances, self.delta)
        self.shortest_paths = shortest_paths
        self.scores = shortest_paths(self.weights)
        self.goal_idx = len(distances) - 1
        self.timeout = timeout
        self.isolated = np.zeros(len(distances), dtype=bool)
        self.counters = dict.fromkeys(COUNTERS, 0)
        self.target_idx = -1
        self.prev_idx = 0
        self.current_time = 0
        self.time_limit = 0.

    def _prune(self):
        prev, target = self.prev_idx, self.target_idx
        finite_before = np.isfinite(self.weights).sum()
        # The diagonal stays zero, including if a goal timeout follows a goal command.
        if prev >= 0 and prev != target:
            self.weights[prev, target] = self.weights[target, prev] = np.inf
        if target != self.goal_idx:
            self.weights[target, :] = self.weights[:, target] = np.inf
            self.weights[target, target] = 0.
            self.isolated[target] = True
            self.counters['vertices_isolated'] += 1
        self.scores = self.shortest_paths(self.weights)
        self.counters['edges_removed'] += int(finite_before - np.isfinite(self.weights).sum())
        for key in ('timeouts', 'prune_events', 'fw_recomputes'):
            self.counters[key] += 1

    def step(self, distances):
        timed_out = self.timeout and self.target_idx != -1 and self.current_time > self.time_limit
        if timed_out:
            self._prune()
        scores = np.where(distances <= self.delta, distances + self.scores[:, -1], np.inf)
        disconnected = bool(np.isposinf(scores).all())
        index = int(np.argmin(scores))
        if disconnected and self.isolated[index]:
            # Static uses the upstream first-index tie. Pruning excludes isolated nodes even
            # under an all-infinite tie, leaving the first surviving node as the command.
            index = int(np.argmax(~self.isolated))
        distance = float(distances[index])
        direct = index == self.goal_idx
        self.counters['disconnections'] += disconnected
        self.counters['direct_to_goal'] += direct
        if self.timeout:
            if index != self.target_idx:
                if not timed_out and self.target_idx != -1:
                    self.prev_idx = self.target_idx
                self.target_idx = index
                self.current_time = 0
                self.time_limit = 2. * distance
            elif timed_out:
                if not direct:
                    raise RuntimeError('An isolated non-goal was selected again')
                self.current_time = 0
                self.time_limit = 2. * distance
                self.counters['goal_timeout_reselect'] += 1
            else:
                self.current_time += 1
        return Decision(index, distance, disconnected, direct)


class Controller:
    def __init__(self, arm, kernel, encode, observations, phi, alpha, distances, batch_size):
        self.timeout = arm == 'aqm_timeout_pruning'
        self.kernel = kernel
        self.encode = encode
        self.observations = observations
        self.phi = phi
        self.alpha = alpha
        self.distances = distances
        self.batch_size = batch_size
        self.episodes = {}

    def _encode_padded(self, rows):
        padding = self.batch_size - len(rows)
        padded = np.pad(np.asarray(rows, dtype=np.float32), ((0, padding), (0, 0)))
        encoded, _ = self.encode(padded)
        return np.asarray(encoded)[:len(rows)]

    def _initialize(self, state, goal, state_phi, goal_phi):
        endpoints = [0, len(self.phi) + 1]
        features = np.concatenate((state_phi[None], self.phi, goal_phi[None]))
        nodes = np.concatenate((state[None], self.observations, goal[None]))
        distances = np.empty((len(nodes), len(nodes)), dtype=np.float64)
        distances[1:-1, 1:-1] = self.distances
        extremes = features[endpoints]
        distances[endpoints] = self.kernel.pairwise(extremes, features, alpha=self.alpha)
        distances[:, endpoints] = self.kernel.pairwise(features, extremes, alpha=self.alpha)
        plan = Plan(distances, self.kernel.shortest_paths, timeout=self.timeout)
        finite = np.isfinite(plan.weights)
        return dict(nodes=nodes, phi=features, plan=plan, steps=[],
                    graph=dict(delta=plan.delta, directed_edges=int(finite.sum() - len(nodes)),
                               reachable_fraction=float(np.isfinite(plan.scores).mean()),
                               start_reaches_goal=bool(np.isfinite(plan.scores[0, -1]))))

    def __call__(self, states, goals, indices, elapsed):
        begin = perf_counter_ns()
        features = self._encode_padded(states)
        fresh = np.flatnonzero(elapsed == 0)
        if len(fresh):
            goal_features = self._encode_padded(goals[fresh])
            for pos, goal_phi in zip(fresh, goal_features, strict=True):
                self.episodes[int(indices[pos])] = self._initialize(
                    states[pos], goals[pos], features[pos], goal_phi)
        targets = []
        step_rows = []
        for index, row in zip(indices, features, strict=True):
            episode = self.episodes[int(index)]
            distances = self.kernel.pairwise(row[None], episode['phi'], alpha=self.alpha)[0]
            choice = episode['plan'].step(distances)
            targets.append(episode['nodes'][choice.index])
            step_rows.append((episode['steps'], choice))
        mean_ns = (perf_counter_ns() - begin) / len(indices)
        for rows, decision in step_rows:
            rows.append((decision.index, decision.distance, mean_ns,
                         decision.disconnected, decision.direct))
        return np.stack(targets)

    def save_diagnostics(self, path, records):
        steps = []
        offsets = [0]
        diagnostics = []
        dtype = [('waypoint_index', 'i4'), ('waypoint_iqe', 'f8'), ('planner_ns', 'f8'),
                 ('disconnected', '?'), ('direct_to_goal', '?')]
        if len(self.episodes) != len(records):
            raise ValueError('Missing controller episodes')
        for i, row in enumerate(records):
            episode = self.episodes[i]
            log = np.array(episode['steps'], dtype=dtype)
            if len(log) != row['steps']:
                raise ValueError(f'Controller step count mismatch at episode {i}')
            steps.append(log)
            offsets.append(offsets[-1] + len(log))
            diagnostics.append(dict(episode['plan'].counters, **episode['graph'],
                                    waypoint_iqe_sum=float(log['waypoint_iqe'].sum()),
                                    planner_ns_sum=float(log['planner_ns'].sum())))
        np.savez_compressed(path, steps=np.concatenate(steps), offsets=offsets)
        return diagnostics
