"""Funnel-consistent attachment for the frozen IQE waypoint controller."""

from collections import deque
from dataclasses import replace

import numpy as np

from impls.controllers.port_graph import PortGraphController, unfold_path

from .atlas import AtlasQuery
from .extractor import local_targets


def tangent_filter(metric, previous, current, targets, epsilon):
    motion = metric.query_costs(previous, current[None])[0][0]
    if motion <= .5 * epsilon or not len(targets):
        return np.ones(len(targets), bool)
    before = metric.query_costs(previous, targets)[0]
    now = metric.query_costs(current, targets)[0]
    return before >= now


class FunnelController(PortGraphController):
    def __init__(self, graph, metric, encode, observations, features, *, r_attach,
                 offpath_mult, tangent_delta=3, scc_guard=True, **kwargs):
        if (not np.isfinite(r_attach) or r_attach < graph.eps_seam
                or not np.isfinite(offpath_mult) or offpath_mult <= 0
                or tangent_delta < 1):
            raise ValueError('Invalid funnel attachment settings')
        super().__init__(graph, metric, encode, observations, features, **kwargs)
        self.epsilon = graph.eps_seam
        self.r_attach = r_attach
        self.offpath = offpath_mult * self.epsilon
        self.tangent_delta = tangent_delta
        # The inherited pivot shortlist uses the query graph radius.
        self.query = AtlasQuery(replace(graph, eps_seam=r_attach), kwargs.get('seam_keep'),
                                scc_guard=scc_guard)
        spans = np.column_stack((graph.frame_offsets[:-1], graph.frame_offsets[1:]))
        self.axis_goals = local_targets(graph.arc, spans, self.lookahead_iqe)
        self.history = {}

    def _command(self, feature, goal, index, step, goal_feature):
        if step == 0:
            self.history[index] = deque(maxlen=self.tangent_delta + 1)
        history = self.history[index]
        history.append(feature.copy())
        if step == 0:
            # The base command creates the episode and calls _plan immediately.
            return super()._command(feature, goal, index, step, goal_feature)
        episode = self.episodes[index]
        episode.previous_feature = history[0] if len(history) == history.maxlen else None
        return super()._command(feature, goal, index, step, goal_feature)

    def _plan(self, episode, feature):
        starts = self._attachment_costs(feature)
        goals = episode.goal_costs
        previous = getattr(episode, 'previous_feature', None)
        if previous is not None:
            candidates = np.flatnonzero(starts <= self.r_attach)
            forward = tangent_filter(self.metric, previous, feature,
                                     self.features[self.axis_goals[candidates]], self.epsilon)
            starts[candidates[~forward]] = np.inf
            episode.reverse_attachments = getattr(episode, 'reverse_attachments', 0) + int((~forward).sum())

        narrow_start = np.where(starts <= self.epsilon, starts, np.inf)
        narrow_goal = np.where(goals <= self.epsilon, goals, np.inf)
        core = self.query.core
        has_narrow_core = (np.isfinite(narrow_start[core.start_mask]).any()
                           and np.isfinite(narrow_goal[core.goal_mask]).any())
        plan = None
        if has_narrow_core or not self.query.scc_guard:
            plan = self.query.query(narrow_start, narrow_goal, seam_penalty=self.beta)
        if plan is None or plan.cost is None:
            plan = self.query.query(starts, goals, seam_penalty=self.beta)
        episode.cursor = 0
        if plan.cost is None:
            episode.failed_plans += 1
            episode.rows = episode.arc = None
            return
        rows, arc = unfold_path(self.query.graph, plan, goals)
        if starts[rows[0]] > self.epsilon or goals[rows[-1]] > self.epsilon:
            episode.fallback_plans += 1
        else:
            episode.strict_plans += 1
        episode.rows, episode.arc = rows, arc

    def _progress(self, episode, feature):
        first, end = episode.cursor, self._lookahead_index(episode)
        frames = self.features[episode.rows[first:end + 1]]
        if end == len(episode.rows):
            frames = np.concatenate((frames, episode.goal_feature[None]))
        distances = self.metric.query_costs(feature, frames)[0]
        best = int(distances.argmin())
        if distances[best] > self.offpath:
            return True
        episode.cursor += best
        return False

    def diagnostics(self, index):
        return dict(super().diagnostics(index), reverse_attachments=getattr(
            self.episodes[index], 'reverse_attachments', 0))
