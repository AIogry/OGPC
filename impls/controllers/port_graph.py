"""Closed-loop waypoint selection from directed IQE distances and recorded frames."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from impls.graphs.port_graph import PortGraph, PortGraphQuery, PortPath
from impls.graphs.port_graph_iqe import IQEPortMetric


def unfold_path(graph: PortGraph, path: PortPath, goal_costs):
    """Return packed observation rows and their directed arc, with a final goal slot."""
    if path.cost is None:
        raise ValueError('Cannot unfold an unreachable plan')
    offsets = graph.frame_offsets
    by_id = {frag.fragment_id: i for i, frag in enumerate(graph.fragments)}

    def packed(location):
        fragment_id, frame = location
        return int(offsets[by_id[fragment_id]] + frame)

    cursor = packed(path.start_frame)
    rows = [cursor]
    arc = [0.]
    def port_row(port_id):
        fragment, frame = graph.ports[port_id]
        return int(offsets[fragment] + frame)

    def extend(end):
        rows.extend(range(cursor + 1, end + 1))
        arc.extend(arc[-1] + (graph.arc[cursor + 1:end + 1] - graph.arc[cursor]))

    if path.port_ids:
        end = port_row(path.port_ids[0])
        extend(end)
        cursor = end
        for edge_index in path.edge_indices:
            edge = graph.edges[edge_index]
            end = port_row(edge['target'])
            if edge['step_delta']:
                extend(end)
            else:
                rows.append(end)
                arc.append(arc[-1] + edge['d_iqe'])
            cursor = end
    end = packed(path.goal_frame)
    extend(end)
    return np.asarray(rows, dtype=np.intp), np.asarray([*arc, arc[-1] + goal_costs[end]])


@dataclass
class _Episode:
    goal_feature: np.ndarray
    goal_costs: np.ndarray
    rows: np.ndarray | None = None
    arc: np.ndarray | None = None
    cursor: int = 0
    replans: int = 0
    strict_plans: int = 0
    fallback_plans: int = 0
    failed_plans: int = 0
    off_path_replans: int = 0
    subgoal_iqe_sum: float = 0.
    steps: int = 0


class PortGraphController:
    """Goal provider for rollouts using the frozen encoder and full observations.

    Frame observations and embeddings are both packed in graph.train_rows order.
    The cursor searches only forward through one lookahead arc (inclusive of the
    first frame at or beyond it). The graph's seam penalty ranks plans only.
    """

    def __init__(self, graph: PortGraph, metric: IQEPortMetric, encode, observations,
                 features, *, beta, lookahead_iqe, replan_interval, seam_keep=None,
                 workers=1, attachment_pivots=0):
        self.query = PortGraphQuery(graph, seam_keep)
        self.metric, self.encode = metric, encode
        self.observations = np.asarray(observations)
        self.features = np.ascontiguousarray(features, dtype=np.float32)
        if (not len(graph.arc) or self.observations.ndim != 2
                or len(self.observations) != len(graph.arc)
                or self.features.ndim != 3 or len(self.features) != len(graph.arc)):
            raise ValueError('Frame observations and embeddings must match the port graph')
        if (not np.isfinite(beta) or beta < 0 or not np.isfinite(lookahead_iqe)
                or lookahead_iqe <= 0 or replan_interval < 1 or workers < 1 or attachment_pivots < 0):
            raise ValueError('Invalid port graph controller settings')
        self.beta, self.lookahead_iqe = beta, lookahead_iqe
        self.replan_interval = replan_interval
        self.workers = workers
        self.episodes = {}
        self._executor = None
        self._pivots = None
        if attachment_pivots:
            self._pivots = metric.pivots[:attachment_pivots]
            # Directed landmark triangle bounds leave all strict candidates and
            # the exact nearest fallback available to PortGraphQuery.
            self._frame_projection = np.stack(
                [metric.query_costs(pivot, self.features) for pivot in self._pivots])
            self._bound_margin = 128 * metric.width * np.finfo(np.float64).eps * max(
                1., abs(float(self.features.min())), abs(float(self.features.max())))

    def _encode(self, observations):
        features, _ = self.encode(np.asarray(observations, dtype=np.float32))
        return np.asarray(features)

    def _attachment_costs(self, feature, reverse=False):
        direction = int(reverse)
        if self._pivots is None:
            return self.metric.query_costs(feature, self.features)[direction]
        outgoing, incoming = self.metric.query_costs(feature, self._pivots)
        margin = max(self._bound_margin, 128 * self.metric.width * np.finfo(np.float64).eps
                     * float(np.abs(feature).max()))
        eps = self.query.graph.eps_seam
        costs = np.full(len(self.features), np.inf)

        def bounds(i, ids):
            to_frames, from_frames = self._frame_projection[i]
            a = to_frames[ids] - incoming[i]
            b = outgoing[i] - from_frames[ids]
            return np.maximum(-a, -b) if reverse else np.maximum(a, b)

        def shortlist(ids, threshold):
            for i in range(len(self._pivots)):
                ids = ids[bounds(i, ids) <= threshold + margin]
                if not len(ids):
                    break
            return ids

        def score(rows):
            for start in range(0, len(rows), 4096):
                chunk = rows[start:start + 4096]
                costs[chunk] = self.metric.query_costs(feature, self.features[chunk])[direction]

        score(shortlist(np.arange(len(costs)), eps))
        if costs.min() > eps:
            lower = np.maximum(bounds(0, slice(None)),
                               bounds(len(self._pivots) - 1, slice(None)))
            k = min(16, len(costs))
            score(np.argpartition(lower, k - 1)[:k])
            score(shortlist(np.flatnonzero(np.isinf(costs)), costs.min()))
        return costs

    def _plan(self, episode, feature):
        starts = self._attachment_costs(feature)
        costs = (starts, episode.goal_costs)
        plan = self.query.query(*costs, seam_penalty=self.beta)
        if plan.cost is None:
            plan = self.query.query(*costs, mode='fallback', seam_penalty=self.beta)
        episode.cursor = 0
        if plan.cost is None:
            episode.failed_plans += 1
            episode.rows = episode.arc = None
            return
        if plan.start_used_fallback or plan.goal_used_fallback:
            episode.fallback_plans += 1
        else:
            episode.strict_plans += 1
        episode.rows, episode.arc = unfold_path(self.query.graph, plan, episode.goal_costs)

    def _lookahead_index(self, episode):
        arc = episode.arc
        if arc[-1] - arc[episode.cursor] <= self.lookahead_iqe:
            return len(arc) - 1
        return int(np.searchsorted(arc, arc[episode.cursor] + self.lookahead_iqe))

    def _progress(self, episode, feature):
        first = episode.cursor
        end = self._lookahead_index(episode)
        frames = self.features[episode.rows[first:end + 1]]
        if end == len(episode.rows):
            frames = np.concatenate((frames, episode.goal_feature[None]))
        distances, _ = self.metric.query_costs(feature, frames)
        best = int(distances.argmin())
        if distances[best] > 1.5 * self.query.graph.eps_seam:
            return True
        episode.cursor += best
        return False

    def _command(self, feature, goal, index, step, goal_feature):
        if step == 0:
            goal_costs = self._attachment_costs(goal_feature, reverse=True)
            episode = self.episodes[index] = _Episode(goal_feature, goal_costs)
        else:
            episode = self.episodes[index]
        off_path = episode.rows is not None and self._progress(episode, feature)
        if step % self.replan_interval == 0 or off_path:
            episode.replans += int(step != 0)
            episode.off_path_replans += int(off_path)
            self._plan(episode, feature)
            if episode.rows is not None:
                self._progress(episode, feature)
        final_distance = self.metric.query_costs(feature, episode.goal_feature[None])[0][0]
        command, distance = goal, final_distance
        if episode.rows is not None and final_distance > self.lookahead_iqe:
            subgoal = self._lookahead_index(episode)
            if subgoal < len(episode.rows):
                row = episode.rows[subgoal]
                command = self.observations[row]
                distance = self.metric.query_costs(feature, self.features[row:row + 1])[0][0]
        episode.steps += 1
        episode.subgoal_iqe_sum += distance
        return command

    def __call__(self, states, goals, indices, steps):
        if not len(states):
            return goals.copy()
        features = self._encode(states)
        fresh = steps == 0
        goal_features = iter(self._encode(goals[fresh])) if fresh.any() else iter(())
        inputs = [(feature, goal, index, step, next(goal_features) if step == 0 else None)
                  for feature, goal, index, step in zip(features, goals, indices, steps)]
        if self.workers > 1 and len(inputs) > 1:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=self.workers)
            return np.asarray(list(self._executor.map(lambda args: self._command(*args), inputs)))
        return np.asarray([self._command(*args) for args in inputs])

    def close(self):
        if self._executor is not None:
            self._executor.shutdown()
            self._executor = None

    def diagnostics(self, index):
        episode = self.episodes[index]
        return dict(replans=episode.replans, strict_plans=episode.strict_plans,
                    fallback_plans=episode.fallback_plans, failed_plans=episode.failed_plans,
                    off_path_replans=episode.off_path_replans,
                    used_fallback=bool(episode.fallback_plans),
                    mean_subgoal_iqe=episode.subgoal_iqe_sum / episode.steps)
