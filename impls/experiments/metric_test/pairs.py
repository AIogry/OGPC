"""Find matched logged endpoint pairs with a common source and opposing wall labels."""
import numpy as np
from scipy.spatial import cKDTree

from impls.metrics.xy import distance


def sample_pairs(xy, starts, ends, grid, config, cap, rng):
    minimum, maximum = config['xy_range_m']
    rows = np.arange(ends[-1] + 1)
    rows = rng.choice(rows, min(len(rows), config['row_pool']), replace=False)
    points = np.asarray(xy[rows], dtype=np.float64)
    cells = grid.cells_of(points)
    inside = (cells >= 0).all(axis=1) & (cells < grid.cells.shape).all(axis=1)
    rows, points, cells = rows[inside], points[inside], cells[inside]
    legal = grid.cells[cells[:, 0], cells[:, 1]] == 0
    rows, points, cells = rows[legal], points[legal], cells[legal]
    tree = cKDTree(points)
    centers = cells[:, ::-1] * grid.unit - grid.offset
    offset = points - centers
    shifts = np.where(offset >= 0, 1, -1)
    # A wall-separated chord shorter than one grid cell must take a diagonal
    # shortcut around a corner. Keep sources whose opposite diagonal is open.
    near_corner = np.all(grid.unit / 2 - np.abs(offset) <= maximum, axis=1)
    sources = np.flatnonzero(near_corner)
    rr, cc = cells[sources].T
    dx, dy = shifts[sources].T
    cells_map = grid.cells
    corner = (cells_map[rr + dy, cc + dx] == 0) & ((cells_map[rr + dy, cc] == 1) | (cells_map[rr, cc + dx] == 1))
    sources = sources[corner][:config['source_limit']]
    matches = []
    used = set()
    for source in sources:
        near = np.asarray(tree.query_ball_point(points[source], maximum), dtype=int)
        lengths = distance(points[source], points[near])
        beyond = lengths >= minimum
        near, lengths = near[beyond], lengths[beyond]
        if not len(near):
            continue
        reasons = grid.pair_reasons(np.broadcast_to(points[source], points[near].shape), points[near])
        wall, open_corridor = np.flatnonzero(reasons == 'wall'), np.flatnonzero(np.equal(reasons, None))
        if not len(open_corridor):
            continue
        for w in rng.permutation(wall):
            wall_key = tuple(sorted((rows[source], rows[near[w]])))
            if wall_key in used:
                continue
            gap = np.abs(lengths[open_corridor] - lengths[w])
            order = open_corridor[np.argsort(gap, kind='stable')]
            for o in order:
                if abs(lengths[o] - lengths[w]) > config['match_tolerance_m']:
                    break
                open_key = tuple(sorted((rows[source], rows[near[o]])))
                if open_key in used:
                    continue
                used.update((wall_key, open_key))
                matches.append(dict(source=int(rows[source]), wall=int(rows[near[w]]), open=int(rows[near[o]]),
                                    match_gap_xy_m=float(abs(lengths[w] - lengths[o]))))
                break
            else:
                continue
            if wall_key in used:
                break
        if len(matches) >= cap:
            break
    return matches
