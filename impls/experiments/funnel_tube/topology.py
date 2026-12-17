"""Geometry-only proposal and label audit for the frozen Giant-Stitch map."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from impls.graphs.trajectory_audit.geometry import arc, directions
from .lyapunov import project


BUCKETS = ('same_corridor_parallel', 'cross_wall_adjacent', 'same_corridor_reverse',
           'junction_branch_diverging')
ALIGN = np.cos(np.deg2rad(30.))


@dataclass(frozen=True)
class Witness:
    query: int
    backbone: int
    projection: int
    goal: int
    projection_cost: float
    bucket: str


class GeometryLabels:
    def __init__(self, grid, xy, spans):
        self.grid = grid
        self.xy = np.asarray(xy, np.float64)
        self.cells = grid.cells_of(self.xy)
        self.heading = np.full_like(self.xy, np.nan)
        self.exit_row = np.full(len(xy), -1, dtype=np.int64)
        axes = np.full(grid.cells.shape, -1, dtype=np.int8)
        junction = np.zeros(grid.cells.shape, bool)
        for cell in grid.open:
            neighbors = grid.neighbors(cell)
            if len(neighbors) == 2 and np.array_equal(np.add(*neighbors), np.multiply(cell, 2)):
                axes[cell] = int(np.argmax(np.abs(np.subtract(*neighbors)))) ^ 1
            junction[cell] = len(neighbors) >= 3
        self.open = np.asarray([grid.valid(tuple(cell)) for cell in self.cells])
        self.axis = np.full(len(xy), -1, dtype=np.int8)
        self.axis[self.open] = axes[tuple(self.cells[self.open].T)]
        for first, stop in spans:
            rows = slice(first, stop)
            distance = arc(self.xy[rows])
            self.heading[rows] = directions(self.xy[rows], distance, distance, halfwidth=.5)
            changes = np.flatnonzero(np.any(np.diff(self.cells[rows], axis=0), axis=1)) + first + 1
            for a, b in zip(np.r_[first, changes], changes):
                cell, next_cell = tuple(self.cells[a]), tuple(self.cells[b])
                if (self.open[a] and self.open[b] and junction[cell]
                        and next_cell in grid.neighbors(cell) and grid.clear(self.xy[b-1], self.xy[b])):
                    self.exit_row[a:b] = b

    def propose(self, query, candidates, targets, active):
        """Compute possible labels in bulk. Reuse exact wall checks across scales."""
        count = len(candidates)
        labels = {scale: np.full(count, -1, dtype=np.int8) for scale in targets}
        if not self.open[query] or not count:
            return labels
        delta = self.xy[query] - self.xy[candidates]
        nearby = self.open[candidates] & (np.linalg.norm(delta, axis=1) <= 4.5)
        cell = self.cells[candidates]
        same_junction = (cell == self.cells[query]).all(axis=1)
        q_exit = self.exit_row[query]
        exits = self.exit_row[candidates]
        branch = nearby & same_junction & (q_exit >= 0) & (exits >= 0)
        with_exit = np.flatnonzero(branch)
        if len(with_exit):
            branch[with_exit] = np.any(self.cells[exits[with_exit]] != self.cells[q_exit], axis=1)
        axis = self.axis[query]
        parallel = np.zeros(count, bool)
        reverse = np.zeros(count, bool)
        if axis >= 0:
            row_axis = axis ^ 1
            eligible = (nearby & (self.axis[candidates] == axis)
                        & (cell[:, axis] == self.cells[query, axis])
                        & (np.abs(cell[:, row_axis] - self.cells[query, row_axis]) <= 1))
            u, v = self.heading[query, axis], self.heading[candidates, axis]
            eligible &= (abs(u) >= ALIGN) & (np.abs(v) >= ALIGN)
            lateral = np.abs(delta[:, row_axis])
            parallel = eligible & (u * v > 0) & (lateral >= .5) & (lateral <= 3.)
            reverse = eligible & (u * v < 0)
        wall_needed = any(1 in wanted for wanted in active.values())
        inspect = np.flatnonzero(nearby if wall_needed else (parallel | reverse | branch))
        if not len(inspect):
            return labels
        reasons = self.grid.pair_reasons(np.broadcast_to(self.xy[query], (len(inspect), 2)),
                                        self.xy[candidates[inspect]])
        wall, clear = np.zeros(count, bool), np.zeros(count, bool)
        wall[inspect] = reasons == 'wall'
        clear[inspect] = np.equal(reasons, None)
        for scale, array in labels.items():
            wanted = active[scale]
            if 0 in wanted:
                array[parallel & clear] = 0
            if 2 in wanted:
                array[reverse & clear] = 2
            if 1 in wanted:
                array[wall] = 1
            target = targets[scale]
            if 3 in wanted and q_exit >= 0 and q_exit <= target[query]:
                array[branch & clear & (exits <= target[candidates])] = 3
        return labels

    def classify(self, q, p, q_goal, p_goal):
        """Re-audit the chosen metric projection using the exact traversed map."""
        if not (self.open[q] and self.open[p]):
            return None
        delta = self.xy[q] - self.xy[p]
        if np.linalg.norm(delta) > 4.5:
            return None
        reason = self.grid.traverse(self.xy[q], self.xy[p])[1]
        if reason == 'wall':
            return BUCKETS[1]
        if reason is not None:
            return None
        c, d = self.cells[q], self.cells[p]
        a, b = self.exit_row[[q, p]]
        if (np.array_equal(c, d) and 0 <= a <= q_goal and 0 <= b <= p_goal
                and not np.array_equal(self.cells[a], self.cells[b])
                and self.reaches_exit(q, a) and self.reaches_exit(p, b)):
            return BUCKETS[3]
        axis = self.axis[q]
        if axis < 0 or self.axis[p] != axis or c[axis] != d[axis] or abs(c[axis ^ 1] - d[axis ^ 1]) > 1:
            return None
        u, v = self.heading[[q, p], axis]
        if abs(u) < ALIGN or abs(v) < ALIGN or not np.isfinite([u, v]).all():
            return None
        lateral = abs(delta[axis ^ 1])
        if .5 <= lateral <= 3. and u * v > 0:
            return BUCKETS[0]
        return BUCKETS[2] if u * v < 0 else None

    def reaches_exit(self, start, exit_row):
        rows = self.xy[start:exit_row + 1]
        return all(reason is None for reason in self.grid.pair_reasons(rows[:-1], rows[1:]))


def audit_pairs(grid, metric, features, xy, spans, episodes, arc_targets, rng, count):
    """Select distinct geometry witnesses and audit labels again at the IQE projection."""
    geom = GeometryLabels(grid, xy, spans)
    rows = np.concatenate([np.arange(a, b - 1, 3) for a, b in spans])
    span_id = np.full(len(xy), -1, dtype=np.int32)
    for i, (a, b) in enumerate(spans):
        span_id[a:b] = i
    tree = cKDTree(geom.xy[rows])
    result = {scale: {bucket: [] for bucket in BUCKETS} for scale in arc_targets}
    proposals = {scale: {bucket: 0 for bucket in BUCKETS} for scale in arc_targets}
    inspected = {scale: {bucket: 0 for bucket in BUCKETS} for scale in arc_targets}
    scale_order = tuple(arc_targets)
    order = rng.permutation(rows)
    for step, query in enumerate(order):
        active = {scale: {i for i, name in enumerate(BUCKETS) if len(result[scale][name]) < count}
                  for scale in scale_order}
        if not any(active.values()):
            break
        if step and step % 5000 == 0:
            print(f'Topology candidates {step}/{len(rows)} · {inspected}', flush=True)
        if (all(codes <= {3} for codes in active.values())
                and (geom.exit_row[query] < 0 or all(
                    geom.exit_row[query] > arc_targets[scale][query] for scale in scale_order if active[scale]))):
            continue
        candidates = rows[tree.query_ball_point(geom.xy[query], 4.5)]
        candidates = candidates[episodes[span_id[candidates]] != episodes[span_id[query]]]
        if not len(candidates):
            continue
        labels = geom.propose(query, candidates, arc_targets, active)
        labeled = np.any([values >= 0 for values in labels.values()], axis=0)
        intersects = np.any([values == 1 for values in labels.values()], axis=0)
        perm = rng.permutation(len(candidates))
        ordered = np.r_[perm[labeled[perm] & intersects[perm]], perm[labeled[perm] & ~intersects[perm]]]
        seen = {scale: set() for scale in scale_order}
        projection_cache = {}
        for i in ordered:
            backbone = int(span_id[candidates[i]])
            for scale in scale_order:
                code = labels[scale][i]
                if code not in active[scale] or (backbone, code) in seen[scale]:
                    continue
                seen[scale].add((backbone, code))
                proposed = BUCKETS[code]
                target = arc_targets[scale]
                proposals[scale][proposed] += 1
                if backbone not in projection_cache:
                    first, stop = spans[backbone]
                    local, cost = project(metric, features[query], features[first:stop])
                    projection_cache[backbone] = first + local, cost
                projection, cost = projection_cache[backbone]
                actual = geom.classify(query, projection, target[query], target[projection])
                if actual != proposed:
                    continue
                inspected[scale][actual] += 1
                result[scale][actual].append(Witness(int(query), backbone, projection,
                                                     int(target[projection]), cost, actual))
                active[scale].remove(code)
            if not any(active.values()):
                break
    return result, proposals, inspected

