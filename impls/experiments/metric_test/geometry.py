"""Select within-episode ground truth using raw coordinates and the Giant wall grid."""
import numpy as np

from impls.graphs.trajectory_audit.geometry import arc
from impls.metrics.xy import distance


BUCKETS = ('straight', 'dwell_jitter', 'obstacle_turn', 'backtrack', 'in_place_reorient')


def quaternion_yaw(quaternions):
    """Convert MuJoCo wxyz free-root quaternions to yaw about world Z."""
    q = np.asarray(quaternions, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1)
    if not np.isfinite(q).all() or (norm <= 0).any():
        raise ValueError('Invalid free-root quaternion')
    w, x, y, z = (q / norm[..., None]).T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def yaw_change(first, last):
    return np.abs(np.degrees((last - first + np.pi) % (2 * np.pi) - np.pi))


def efficiency(displacement, length):
    return np.divide(displacement, length, out=np.zeros_like(length, dtype=float), where=length > 0)


def diameter(path):
    return float(distance(path[:, None], path).max())


def label(bucket, path, cumulative, endpoint_yaw, chord, cells, rules):
    """Return geometric audit evidence, or None when the candidate fails."""
    steps = len(path) - 1
    net = float(distance(path[0], path[-1]))
    eta = float(efficiency(net, cumulative[-1]))
    evidence = dict(steps=steps, net_xy_m=net, path_xy_m=cumulative[-1], eta_xy=eta,
                    yaw_change_deg=endpoint_yaw, wall_cross=chord == 'wall',
                    chord_status=chord or 'open')

    if bucket == 'straight':
        if net < rules['straight_net_m'] or eta < rules['straight_eta'] or chord is not None:
            return None
        direction = (path[-1] - path[0]) / net
        perpendicular = (path - path[0]) @ np.array([-direction[1], direction[0]])
        maximum = float(np.abs(perpendicular).max())
        return dict(evidence, max_perpendicular_m=maximum) if maximum <= rules['straight_perp_m'] else None

    if bucket in ('dwell_jitter', 'in_place_reorient'):
        if bucket == 'dwell_jitter':
            yaw_ok = endpoint_yaw is None or endpoint_yaw <= rules['dwell_max_yaw_deg']
            min_steps = rules['dwell_min_steps']
        else:
            yaw_ok = endpoint_yaw is not None and endpoint_yaw >= rules['reorient_min_yaw_deg']
            min_steps = rules['reorient_min_steps']
        if not yaw_ok or steps < min_steps or chord is not None:
            return None
        span = diameter(path)
        return dict(evidence, diameter_xy_m=span) if span <= rules['stationary_diameter_m'] else None

    if bucket == 'obstacle_turn':
        low, high = rules['turn_eta_range']
        if chord != 'wall' or not low <= eta <= high:
            return None
        if len(cells) != len(set(cells)):
            return None
        windows = (steps + rules['turn_window_steps'] - 1) // rules['turn_window_steps']
        anchors = np.linspace(0, steps, windows + 1, dtype=int)
        lengths = np.diff(cumulative[anchors])
        local = np.where(lengths <= 1e-12, 1.0, efficiency(distance(path[anchors[1:]], path[anchors[:-1]]), lengths))
        if local.min() < rules['local_eta']:
            return None
        return dict(evidence, min_window_eta_xy=float(local.min()), traversed_cells=cells)

    if bucket == 'backtrack' and net <= rules['backtrack_net_m']:
        from_start = distance(path, path[0])
        far = int(from_start.argmax())
        if not 0 < far < steps:
            return None
        out_eta = float(efficiency(from_start[far], cumulative[far]))
        return_eta = float(efficiency(distance(path[far], path[-1]), cumulative[-1] - cumulative[far]))
        if min(out_eta, return_eta) < rules['local_eta']:
            return None
        span = diameter(path)
        if span >= rules['backtrack_diameter_m']:
            return dict(evidence, diameter_xy_m=span, far_offset=far,
                        outbound_eta_xy=out_eta, return_eta_xy=return_eta)
    return None


def sample_segments(xy, starts, ends, yaw, grid, config, cap, rng):
    """Shuffle episodes and candidate windows. Prefer one per episode and bucket."""
    buckets = {key: [] for key in BUCKETS if key != 'in_place_reorient' or yaw is not None}
    extras = {key: [] for key in buckets}
    rules = config['geometry']
    spans = np.asarray(config['segment_spans_steps'])
    inspected = 0
    for episode in rng.permutation(len(starts)):
        active = [key for key, values in buckets.items() if len(values) < cap]
        if not active:
            break
        inspected += 1
        first, last = map(int, (starts[episode], ends[episode]))
        path = np.asarray(xy[first:last + 1], dtype=np.float64)
        if len(path) <= spans[0] or not np.isfinite(path).all():
            continue
        progress = arc(path)
        cells = grid.cells_of(path)
        changed = np.flatnonzero(np.any(np.diff(cells, axis=0), axis=1))
        legal = np.array([grid.valid(tuple(cell)) for cell in cells])
        bad = ~legal[:-1] | ~legal[1:]
        reasons = grid.pair_reasons(path[changed], path[changed + 1])
        bad[changed] |= np.not_equal(reasons, None)
        invalid = np.r_[0, np.cumsum(bad)]

        i, span_index = np.where(np.arange(len(path))[:, None] + spans < len(path))
        j = i + spans[span_index]
        ok = (invalid[i] == invalid[j]) & legal[i] & legal[j]
        i, j = i[ok], j[ok]
        net = distance(path[i], path[j])
        length = progress[j] - progress[i]
        eta = efficiency(net, length)
        angle = yaw_change(yaw[first + i], yaw[first + j]) if yaw is not None else None
        stationary = net <= rules['stationary_diameter_m']
        keep = {
            'straight': (net >= rules['straight_net_m']) & (eta >= rules['straight_eta']),
            'dwell_jitter': stationary & (j - i >= rules['dwell_min_steps']),
            'obstacle_turn': (eta >= rules['turn_eta_range'][0]) & (eta <= rules['turn_eta_range'][1])
                             & (np.abs(cells[i] - cells[j]).sum(axis=1) >= 2),
            'backtrack': (net <= rules['backtrack_net_m'])
                         & (length >= 2 * rules['backtrack_diameter_m'] - net),
        }
        if angle is not None:
            keep['dwell_jitter'] &= angle <= rules['dwell_max_yaw_deg']
            keep['in_place_reorient'] = stationary & (angle >= rules['reorient_min_yaw_deg']) & (j - i >= rules['reorient_min_steps'])
        for bucket in active:
            selected = []
            for index in rng.permutation(np.flatnonzero(keep[bucket])):
                a, b = int(i[index]), int(j[index])
                if any(a <= stop and start <= b for start, stop in selected):
                    continue
                segment = path[a:b + 1]
                if bucket in ('dwell_jitter', 'in_place_reorient') and np.ptp(segment, axis=0).max() > rules['stationary_diameter_m']:
                    continue
                chord = grid.traverse(segment[0], segment[-1])[1]
                # Consecutive legal edges imply adjacent sampled cells or a legal intermediate cell.
                traversed = [tuple(cells[a])]
                if bucket == 'obstacle_turn' and chord == 'wall':
                    for point in changed[np.searchsorted(changed, a):np.searchsorted(changed, b)]:
                        intervals, _ = grid.traverse(path[point], path[point + 1])
                        for cell in [*(interval[0] for interval in intervals), tuple(cells[point + 1])]:
                            if cell != traversed[-1]:
                                traversed.append(cell)
                evidence = label(bucket, segment, progress[a:b + 1] - progress[a],
                                 None if angle is None else float(angle[index]), chord, traversed, rules)
                if evidence is None:
                    continue
                selected.append((a, b))
                record = dict(episode=int(episode), start=first + a, end=first + b, **evidence)
                target = buckets[bucket] if len(selected) == 1 else extras[bucket]
                target.append(record)
                if len(buckets[bucket]) >= cap or len(extras[bucket]) >= cap or len(selected) >= config['per_episode_cap']:
                    break
    for key, values in buckets.items():
        values.extend(extras[key][:cap - len(values)])
    return buckets, inspected
