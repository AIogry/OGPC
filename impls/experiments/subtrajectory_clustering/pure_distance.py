"""Coverage-driven clustering using only IQE distances, episodes, and frame indices."""
from dataclasses import dataclass
from heapq import heappop, heappush
from math import fsum, isfinite, log

import numpy as np

from impls.experiments.trajectory_audit.preprocess_audit import EPS

ARMS = ('area_max', 'longest_first')


@dataclass(frozen=True, order=True)
class Span:
    segment: int
    episode: int
    first: int
    last: int

    def __len__(self):
        return self.last - self.first + 1


@dataclass(frozen=True)
class Rules:
    eps: float
    lookahead: int
    min_center_frames: int
    min_center_net: float
    gap_bridge: int
    min_support: int
    length_ratio_alpha: float
    member_min_eta: float
    soft_coverage_target: float
    max_clusters: int
    medoid_candidates: int


def true_runs(mask):
    borders = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return zip(borders[::2], borders[1::2])


def cotravel_intervals(membership, gap):
    """Bridge small gaps separately on each target's source-anchor timeline."""
    targets, frames = np.nonzero(membership)
    if not len(targets):
        return np.empty((0, 3), dtype=np.int32)
    cuts = np.flatnonzero((np.diff(targets) != 0) | (np.diff(frames) > gap + 1))
    starts, ends = np.r_[0, cuts + 1], np.r_[cuts, len(targets) - 1]
    return np.column_stack((targets[starts], frames[starts], frames[ends])).astype(np.int32)


def episode_support(intervals, episodes, frames):
    """Count independent episodes that have a single interval spanning each [i, j]."""
    if not len(intervals):
        return np.zeros((frames, frames), dtype=np.int32)
    unique, index = np.unique(episodes[intervals[:, 0]], return_inverse=True)
    furthest = np.full((frames, len(unique)), -1, dtype=np.int32)
    np.maximum.at(furthest, (intervals[:, 1], index), intervals[:, 2])
    np.maximum.accumulate(furthest, axis=0, out=furthest)
    support = np.empty((frames, frames), dtype=np.int32)
    for i, row in enumerate(furthest):
        bins = np.bincount(row + 1, minlength=frames + 1)
        support[i] = bins[:0:-1].cumsum()[::-1]
    return support


class SeedQueue:
    """Maintain the longest eligible contiguous seed span from each source segment."""

    def __init__(self, spans, covered, rare, metric, rules):
        self.spans, self.metric, self.rules = spans, metric, rules
        self.covered, self.rare = covered, rare
        self.starts = np.array([span.first for span in spans], dtype=np.int32)
        self.ends = np.array([span.last for span in spans], dtype=np.int32)
        self.versions = np.zeros(len(spans), dtype=np.int64)
        self.heap = []
        for segment in range(len(spans)):
            self.refresh(segment)

    def refresh(self, segment):
        p = self.spans[segment]
        self.versions[segment] += 1
        region = slice(p.first, p.last + 1)
        runs = sorted(true_runs(~(self.covered[region] | self.rare[region])),
                      key=lambda bounds: (bounds[0] - bounds[1], bounds[0]))
        for lo, hi in runs:
            if hi - lo < self.rules.min_center_frames:
                break
            first, last = p.first + int(lo), p.first + int(hi) - 1
            if self.metric.net(first, last) >= self.rules.min_center_net:
                heappush(self.heap, (first - last - 1, segment, first, last, self.versions[segment]))
                break

    def affected(self, spans):
        ids = set()
        for span in spans:
            first = int(self.ends.searchsorted(span.first, side='left'))
            stop = int(self.starts.searchsorted(span.last, side='right'))
            ids.update(range(first, stop))
        for segment in sorted(ids):
            self.refresh(segment)

    def pop(self):
        while self.heap:
            _, segment, first, last, version = heappop(self.heap)
            if version == self.versions[segment]:
                return Span(segment, self.spans[segment].episode, first, last)
        return None


def choose_medoid(metric, seed, members, seed_costs, rules):
    """Score up to 32 alternatives against every member, enforcing the lock on every pair."""
    order = sorted(range(1, len(members)), key=lambda k: (seed_costs[k], members[k]))
    hardest = [*reversed(order), 0]

    def evaluate(index):
        costs = [0.] * len(members)
        for k in hardest:
            if k == index:
                continue
            value = seed_costs[index] if k == 0 else metric.frechet(members[index], members[k], rules.eps)
            if value > rules.eps:
                return None
            costs[k] = value
        return costs

    best, costs = 0, seed_costs
    shortlist = order[:rules.medoid_candidates]
    feasible = 1
    for index, candidate in zip(shortlist, metric.executor.map(evaluate, shortlist)):
        if candidate is not None:
            feasible += 1
            if fsum(candidate) < fsum(costs):
                best, costs = index, candidate
    return dict(seed=seed, center=members[best], members=members, seed_distances=seed_costs,
                center_distances=costs, medoid_replaced=best != 0, seed_radius=max(seed_costs),
                center_radius=max(costs), medoid_candidates=len(shortlist) + 1, medoid_feasible=feasible)


class Clustering:
    def __init__(self, metric, spans, rules):
        self.metric, self.spans, self.rules = metric, spans, rules
        self.episodes = np.array([span.episode for span in spans], dtype=np.int32)
        self.cotravel_cache = {}

    def proposal(self, eligible, covered, arm):
        segment = eligible.segment
        p = self.spans[segment]
        evaluated = 0
        if segment not in self.cotravel_cache:
            membership, evaluated = self.metric.cotravel(p, len(self.spans), self.rules.eps, self.rules.lookahead)
            self.cotravel_cache[segment] = cotravel_intervals(membership, self.rules.gap_bridge)
        intervals = self.cotravel_cache[segment]
        if not len(intervals):
            return None, 0, evaluated
        support = episode_support(intervals, self.episodes, len(p))
        uncovered = np.r_[np.int32(0), (~covered[p.first:p.last + 1]).cumsum(dtype=np.int32)]
        first, last, travelers = self.metric.choose(
            p.first, support, uncovered, eligible.first - p.first, eligible.last - p.first, self.rules, arm)
        if first < 0:
            return None, 0, evaluated
        return Span(segment, eligible.episode, p.first + first, p.first + last), travelers, evaluated

    def members(self, center):
        windows, evaluated = self.metric.trimmed_matches(center, self.rules, EPS)
        candidates = [Span(segment, self.spans[segment].episode, int(first), int(last))
                      for segment, first, last in windows]
        center_arc = self.metric.length(center.first, center.last)

        def rank(span):
            distance = self.metric.frechet(center, span, self.rules.eps)
            if not isfinite(distance):
                raise RuntimeError('P4 emitted a window outside the Fréchet radius')
            ratio = self.metric.length(span.first, span.last) / center_arc
            return distance, abs(log(ratio)), span

        best = {}
        for decision in self.metric.executor.map(rank, candidates):
            episode = decision[2].episode
            if episode not in best or decision < best[episode]:
                best[episode] = decision
        ordered = [best[episode] for episode in sorted(best)]
        return [center, *(item[2] for item in ordered)], [0., *(item[0] for item in ordered)], evaluated

    def run(self, arm, progress):
        covered = np.zeros(len(self.metric.features), dtype=bool)
        rare = np.zeros_like(covered)
        queue = SeedQueue(self.spans, covered, rare, self.metric, self.rules)
        clusters, rejected = [], []
        covered_count = trials = proposal_costs = p4_costs = 0
        stop = 'no_eligible_uncovered_spans'
        while True:
            if covered_count / len(covered) >= self.rules.soft_coverage_target:
                stop = 'soft_coverage_target'
                break
            if len(clusters) >= self.rules.max_clusters:
                stop = 'max_clusters'
                break
            eligible = queue.pop()
            if eligible is None:
                break
            trials += 1
            center, support, count = self.proposal(eligible, covered, arm)
            proposal_costs += count
            members, costs = [], []
            if center is not None:
                members, costs, count = self.members(center)
                p4_costs += count
            if len(members) < self.rules.min_support:
                rare[eligible.first:eligible.last + 1] = True
                rejected.append(dict(span=eligible, proposal=center, cotravel_support=support, p4_support=len(members)))
                queue.affected([eligible])
            else:
                group = choose_medoid(self.metric, center, members, costs, self.rules)
                group.update(eligible_span=eligible, cotravel_support=support)
                for member in members:
                    region = covered[member.first:member.last + 1]
                    covered_count += len(region) - np.count_nonzero(region)
                    region[:] = True
                clusters.append(group)
                queue.affected(members)
            if trials == 1 or trials % 25 == 0:
                progress(trials, len(clusters), covered_count / len(covered), len(rejected))
        rare &= ~covered
        spans = [Span(p.segment, p.episode, p.first + int(a), p.first + int(b) - 1)
                 for p in self.spans for a, b in true_runs(rare[p.first:p.last + 1])]
        return dict(clusters=clusters, rejected=rejected, rare_spans=spans, covered=covered, rare=rare,
                    stop=stop, trials=trials, cotravel_exact_costs=proposal_costs, p4_exact_costs=p4_costs)
