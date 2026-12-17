"""Extract one-dimensional policy funnel tubes from packed HQ trajectory spans."""

from dataclasses import dataclass
import heapq
import time

import numpy as np

from .lyapunov import action_residual, lookahead


@dataclass(frozen=True)
class Thresholds:
    epsilon: float
    horizon: float
    radius: float
    gamma: float
    bandwidth: float | None = None
    minimum: float | None = None


def intervals(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def failure_blocks(passed, arc, horizon):
    runs = intervals(~passed)
    return runs[arc[runs[:, 1]] - arc[runs[:, 0]] >= horizon]


def continue_axis(lo, hi, span, cuts, arc, distance):
    """Extend a half-open residual within its Self-Lyapunov component."""
    if distance == 0:
        return lo, hi
    first, stop = span
    left = np.searchsorted(cuts, lo, side='right')
    right = np.searchsorted(cuts, hi - 1, side='right')
    first = cuts[left - 1] if left else first
    stop = cuts[right] if right < len(cuts) else stop
    begin = first + np.searchsorted(arc[first:lo], arc[lo] - distance)
    end = hi + np.searchsorted(arc[hi:stop], arc[hi - 1] + distance, side='right')
    return int(begin), int(end)


def local_targets(arc, spans, horizon):
    goals = np.empty(len(arc), np.int32)
    for lo, hi in spans:
        goals[lo:hi] = lo + lookahead(arc[lo:hi], horizon, clamp=True)
    return goals


def prep_rollback(arc, covered, members, exits, segment_starts, horizon, safe):
    """Expose the earliest safe lead-in for each exit, within its covered prefix."""
    unsafe = exits[~safe(exits)]
    windows = []
    for end, bound in zip(unsafe, segment_starts[unsafe], strict=True):
        first = end
        while first > bound and members[first - 1] and arc[end] - arc[first - 1] <= horizon:
            first -= 1
        if first < end:
            windows.append((first, end))
    if not windows:
        return np.empty(0, np.int32), len(unsafe), 0
    rows = np.concatenate([np.arange(a, b, dtype=np.int32) for a, b in windows])
    safe_rows = safe(rows)
    offset, rolled = 0, []
    for first, end in windows:
        length = end - first
        admissible = np.flatnonzero(safe_rows[offset:offset + length])
        # If no switching witness exists, preserve the whole bounded approach.
        begin = int(first + admissible[0]) if len(admissible) else first
        rolled.extend(range(begin, end))
        offset += length
    covered[rolled] = False
    return np.array(rolled, np.int32), len(unsafe), len(windows)


class Residuals:
    """Refresh candidates only for spans touched by coverage changes."""

    def __init__(self, spans, arc, passed, covered, metric, features, thresholds):
        self.spans = spans
        self.arc = arc
        self.covered = covered
        self.metric = metric
        self.features = features
        self.thresholds = thresholds
        self.near_skeleton = None
        self.heap = []
        self.revision = np.zeros(len(spans), dtype=np.int64)
        self.pass_prefix = np.r_[0, passed.cumsum()]
        self.cuts = []
        for lo, hi in spans:
            blocks = failure_blocks(passed[lo:hi - 1], arc[lo:hi], thresholds.horizon)
            cuts = np.unique(lo + blocks.ravel() + 1)
            self.cuts.append(cuts[cuts < hi])
        self.refresh(range(len(spans)))

    def start_bridges(self):
        self.near_skeleton = np.zeros_like(self.covered)
        self.heap.clear()
        self.refresh(range(len(self.spans)))

    def refresh(self, segments):
        bridges = self.near_skeleton is not None
        minimum = self.thresholds.epsilon if bridges else self.thresholds.horizon
        candidates = []
        for segment in segments:
            lo, hi = self.spans[segment]
            self.revision[segment] += 1
            parents = intervals(~self.covered[lo:hi]) + lo
            cuts = self.cuts[segment]
            for first, stop in parents:
                interior = cuts[(cuts > first) & (cuts < stop)]
                ends = np.r_[first, interior, stop]
                for a, b in zip(ends[:-1], ends[1:]):
                    if self.arc[b - 1] - self.arc[a] >= minimum and (
                            not bridges or not self.near_skeleton[a:b].all()):
                        candidates.append((segment, a, b))
        best_by_segment = {}
        for lo in range(0, len(candidates), 4096):
            segment, first, stop = np.asarray(candidates[lo:lo + 4096], dtype=np.int64).T
            net = self.metric.paired(self.features[first], self.features[stop - 1])[0]
            quality = (self.pass_prefix[stop - 1] - self.pass_prefix[first]) / np.maximum(1, stop - first - 1)
            priority = -net * quality
            eligible = (net >= minimum) & ((net < self.thresholds.horizon) if bridges else True)
            for i in np.flatnonzero(eligible):
                span = int(segment[i])
                rank = (priority[i], -net[i], int(first[i]), int(stop[i]), span, self.revision[span])
                if span not in best_by_segment or rank < best_by_segment[span]:
                    best_by_segment[span] = rank
        for best in best_by_segment.values():
            heapq.heappush(self.heap, best)

    def pop(self):
        while self.heap:
            _, _, lo, hi, segment, revision = heapq.heappop(self.heap)
            if revision == self.revision[segment]:
                return segment, lo, hi
        return None

    def pop_bridge(self, index, skeleton):
        seed = self.pop()
        if seed is None:
            return None, -1
        selected = np.flatnonzero(skeleton)
        if not len(selected):
            return seed, seed[1]
        with index.row_index(selected) as tree:
            while seed is not None:
                segment, lo, hi = seed
                rows = lo + np.flatnonzero(~self.near_skeleton[lo:hi])
                for start in range(0, len(rows), 4096):
                    batch = rows[start:start + 4096]
                    near = index.neighbors(batch, self.thresholds.radius, 1, tube=tree)[:, 0] >= 0
                    self.near_skeleton[batch[near]] = True
                    if not near.all():
                        return seed, int(batch[np.flatnonzero(~near)[0]])
                self.refresh([segment])
                seed = self.pop()
        return None, -1


class OperatorScores:
    def __init__(self, metric, features, thresholds, index, neighbor_cache, action_error=None):
        self.metric = metric
        self.features = features
        self.thresholds = thresholds
        self.index = index
        self.cache = neighbor_cache
        self.action_error = action_error
        self.pairs = 0
        self.actor_pairs = 0

    def progress(self, source, goal):
        if self.index is not None:
            return self.index.progress(source, goal)
        output = np.empty(len(source))
        for lo in range(0, len(source), 4096):
            ix = slice(lo, lo + 4096)
            a, b = source[ix], goal[ix]
            target = self.features[b]
            output[ix] = (self.metric.paired(self.features[a], target)[0]
                          - self.metric.paired(self.features[a + 1], target)[0])
        return output

    def score(self, source, goals, neighbors=None, *, include_top=False, positive_top=False):
        if neighbors is None:
            unique = np.unique(source)
            missing = unique[self.cache[unique, 0] == -2]
            if len(missing):
                self.cache[missing] = self.index.neighbors(missing, self.thresholds.epsilon, self.cache.shape[1])
            neighbors = self.cache[source]
        valid = neighbors >= 0
        row_ids, _ = np.nonzero(valid)
        rows = neighbors[valid]
        goal_ids = goals[row_ids]
        self.pairs += len(rows)
        progress = self.progress(rows, goal_ids)
        if self.action_error is None:
            weights = np.ones(len(rows))
        else:
            # Neighbor lists for consecutive queries frequently reuse the same (row, target).
            pair_key = rows.astype(np.int64) * len(self.features) + goal_ids
            keys, inverse = np.unique(pair_key, return_inverse=True)
            error = self.action_error(keys // len(self.features), keys % len(self.features))
            self.actor_pairs += len(keys)
            weights = np.exp(-error[inverse] / self.thresholds.bandwidth)
        count = valid.sum(axis=1)
        mass = np.bincount(row_ids, weights=weights, minlength=len(source))
        total = np.bincount(row_ids, weights=weights * progress, minlength=len(source))
        mean = np.divide(mass, count, out=np.zeros(len(source)), where=count > 0)
        average = np.divide(total, mass + (1e-8 if self.action_error else 0.),
                            out=np.full(len(source), np.nan), where=count > 0)
        if include_top or positive_top:
            top = np.zeros(len(source))
            if positive_top:
                positive = progress > 0.
                np.maximum.at(top, row_ids[positive], weights[positive])
            else:
                np.maximum.at(top, row_ids, weights)
                top[count == 0] = np.nan
            return average, mean, count, top
        return average, mean, count

    def accepting(self, values, *, switching=False):
        progress, mean, count = values
        gamma = self.thresholds.gamma
        if self.action_error is None:
            return (count > 0) & (progress > (0. if switching else gamma))
        return (count > 0) & (progress > gamma) & (mean >= self.thresholds.minimum)

    def self_pass(self, source, goals):
        progress = self.progress(source, goals)
        keep = progress > self.thresholds.gamma
        residual = np.full(len(source), np.nan)
        if self.action_error is not None:
            residual[keep] = self.action_error(source[keep], goals[keep])
            keep &= np.exp(-residual / self.thresholds.bandwidth) >= self.thresholds.minimum
        return keep

    def subsume(self, source, goals):
        flow = self.progress(source, goals)
        possible = np.flatnonzero(flow > self.thresholds.gamma)
        kept, scores = [], []
        for lo in range(0, len(possible), 2048):
            ids = possible[lo:lo + 2048]
            result = self.score(source[ids], goals[ids])
            accept = self.accepting(result)
            kept.append(ids[accept])
            scores.append(result[0][accept])
        return (np.concatenate(kept), np.concatenate(scores), flow, len(possible)) if kept else (
            possible, np.empty(0), flow, 0)


def handoff_mask(operator, index, tube, source, goals, tube_length):
    """Try sources in exact (symmetric IQE, backbone row) order."""
    if not len(source):
        return np.empty(0, bool)
    epsilon = operator.thresholds.epsilon
    candidates = index.neighbors(source, epsilon, min(4, tube_length), tube=tube)
    if operator.action_error is None:
        return candidates[:, 0] >= 0

    def qualify(rows, target, n):
        indices, _ = np.nonzero(rows >= 0)
        goals = target[indices]
        sources = rows[rows >= 0]
        accepted = np.zeros(n, bool)
        for lo in range(0, len(sources), 2048):
            hi = lo + 2048
            result = operator.score(sources[lo:hi], goals[lo:hi])
            accepted[indices[lo:hi][operator.accepting(result, switching=True)]] = True
        return accepted

    accepted = qualify(candidates[:, :1], goals, len(source))
    pending = np.flatnonzero(~accepted & (candidates[:, 0] >= 0))
    if len(pending):
        accepted[pending] = qualify(candidates[pending, 1:], goals[pending], len(pending))
    pending = np.flatnonzero(~accepted & (candidates[:, -1] >= 0))
    if tube_length <= candidates.shape[1]:
        return accepted
    for lo in range(0, len(pending), 256):
        ids = pending[lo:lo + 256]
        remainder = index.neighbors(source[ids], epsilon, tube_length, tube=tube)[:, candidates.shape[1]:]
        accepted[ids] = qualify(remainder, goals[ids], len(ids))
    return accepted


def extract(metric, features, spans, arc, index, operator, *, log=print, extension=0.):
    n = len(features)
    t = operator.thresholds
    segment_ids = np.repeat(np.arange(len(spans), dtype=np.int32), spans[:, 1] - spans[:, 0])
    segment_starts = spans[segment_ids, 0]
    segment_ends = spans[segment_ids, 1]
    goals = local_targets(arc, spans, t.horizon)
    directed_step = np.zeros(n)
    directed_step[index.rows] = arc[index.rows + 1] - arc[index.rows]
    flow_impossible = directed_step <= t.gamma - index.margin
    initial_pass = np.zeros(n, bool)
    for lo in range(0, len(index.rows), 4096):
        rows = index.rows[lo:lo + 4096]
        initial_pass[rows] = operator.self_pass(rows, goals[rows])
    covered = np.zeros(n, bool)
    owners = np.full(n, -1, np.int32)
    projections = np.full(n, -1, np.int32)
    projection_cost = np.full(n, np.nan, np.float32)
    absorbed_progress = np.full(n, np.nan, np.float32)
    selected_pass = np.zeros(n, bool)
    skeleton = np.zeros(n, bool)
    retained_backbone = []
    seed_intervals = []
    bridge_witness = []
    parity = []
    stats = dict(proximity_candidates=0, flow_passed=0, exits=0, unsafe_exits=0,
                 rollback_events=0, rollback_frames=0)
    queue = Residuals(spans, arc, initial_pass, covered, metric, features, t)
    start = time.monotonic()
    rng = np.random.default_rng(20261216)
    for tube_id in range(n):
        witness = -1
        seed = queue.pop() if queue.near_skeleton is None else None
        if seed is None:
            if queue.near_skeleton is None:
                queue.start_bridges()
            seed, witness = queue.pop_bridge(index, skeleton)
        if seed is None:
            break
        segment, lo, hi = seed
        seed_intervals.append((lo, hi))
        lo, hi = continue_axis(lo, hi, spans[segment], queue.cuts[segment], arc, extension)
        backbone = np.arange(lo, hi, dtype=np.int32)
        aim = lo + lookahead(arc[lo:hi], t.horizon, clamp=True)
        selected_pass[backbone[:-1]] = operator.self_pass(backbone[:-1], aim[:-1])
        covered[backbone] = True
        skeleton[backbone] = True
        owners[backbone] = tube_id
        if extension:
            projections[backbone] = -1
            projection_cost[backbone] = absorbed_progress[backbone] = np.nan
        with index.tube(lo, hi) as tube:
            # Directed triangle inequality bounds progress toward any sliding target.
            source, projected, cost = index.project_uncovered(tube, covered | flow_impossible, t.radius)
            target = aim[projected - lo]
            picked, scores, flow, n_flow = operator.subsume(source, target)
            stats['proximity_candidates'] += len(source)
            stats['flow_passed'] += n_flow
            if n_flow and len(parity) < 48:
                flow_rows = np.flatnonzero(flow > t.gamma)
                for row in rng.choice(flow_rows, size=min(len(flow_rows), 4, 48 - len(parity)), replace=False):
                    s, g = source[row:row + 1], target[row:row + 1]
                    capped = operator.score(s, g)
                    full_ids = index.exact_neighbors(s[0], t.epsilon)
                    full = operator.score(s, g, full_ids[None])
                    np.testing.assert_array_equal(operator.cache[s[0]][operator.cache[s[0]] >= 0],
                                                  full_ids[:operator.cache.shape[1]])
                    direct = np.maximum(*metric.query_costs(features[s[0]], features[backbone]))
                    assert projected[row] == lo + int(direct.argmin())
                    np.testing.assert_allclose(cost[row], direct.min(), atol=1e-12, rtol=1e-12)
                    parity.append(dict(source=int(s[0]), goal=int(g[0]), full_neighbors=len(full_ids),
                                       capped_progress=float(capped[0][0]), full_progress=float(full[0][0]),
                                       capped_keep=bool(operator.accepting(capped)[0]),
                                       full_keep=bool(operator.accepting(full)[0])))
            absorbed = source[picked]
            owners[absorbed] = tube_id
            projections[absorbed] = projected[picked]
            projection_cost[absorbed] = cost[picked]
            absorbed_progress[absorbed] = scores
            covered[absorbed] = True
            # A suffix starts on the first genuine within-span uncovered state.
            exits = absorbed[(absorbed + 2 < segment_ends[absorbed]) & ~covered[absorbed + 1]] + 1
            stats['exits'] += len(exits)
            if len(exits):
                def safe(rows):
                    return handoff_mask(operator, index, tube, rows, goals[rows], len(backbone))

                rolled, unsafe, events = prep_rollback(arc, covered, (owners == tube_id) & (projections >= 0),
                                                       exits, segment_starts, t.horizon, safe)
                stats['unsafe_exits'] += unsafe
                stats['rollback_events'] += events
                stats['rollback_frames'] += len(rolled)
                owners[rolled] = projections[rolled] = -1
                projection_cost[rolled] = absorbed_progress[rolled] = np.nan
        retained_backbone.append((segment, lo, hi, witness >= 0))
        bridge_witness.append(witness)
        queue.refresh(np.unique(np.r_[segment, segment_ids[absorbed]]))
        if tube_id < 5 or (tube_id + 1) % 50 == 0:
            log(f'{tube_id + 1} tubes, {int(covered.sum())}/{n} covered, {time.monotonic() - start:.1f}s',
                flush=True)
    stats.update(covered=int(covered.sum()), absorbed=int((projections >= 0).sum()),
                 initial_pass=int(initial_pass.sum()), operator_pairs=operator.pairs,
                 actor_pairs=operator.actor_pairs, extraction_seconds=time.monotonic() - start)
    tubes = dict(backbones=np.array(retained_backbone, np.int64).reshape(-1, 4), owners=owners,
                bridge_witness=np.asarray(bridge_witness, np.int32),
                projections=projections, projection_cost=projection_cost,
                absorbed_progress=absorbed_progress, selected_pass=selected_pass)
    if extension:
        tubes['seed_intervals'] = np.asarray(seed_intervals, np.int32).reshape(-1, 2)
    return tubes, stats, parity


def actor_error(mean, observations, behavior):
    """Adapt the Phase 0b padded deterministic actor to paired packed row IDs."""
    def error(source, goal):
        if not len(source):
            return np.empty(0)
        return action_residual(mean(observations[source], observations[goal]), behavior[source])
    return error

