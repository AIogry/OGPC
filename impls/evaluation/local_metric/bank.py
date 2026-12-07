"""Sample reproducible Giant Stitch queries from recorded states."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from impls.data.episodes import episode_layout
from impls.evaluation.geometry import MazeGraph


@dataclass
class Records:
    observation: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    end: np.ndarray
    episode: np.ndarray

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as source:
            _, end, episode = episode_layout(source['terminals'])
            data = cls(source['observations'], source['qpos'], source['qvel'], end, episode)
        if not all(len(field) == len(episode) and np.isfinite(field).all()
                   for field in (data.observation, data.qpos, data.qvel)):
            raise ValueError(f'Incomplete or nonfinite recorded state in {path}')
        if not np.array_equal(data.observation[:, :2], data.qpos[:, :2]):
            raise ValueError('Recorded physical and observation XY differ')
        return data


def episode_partitions(count, seed):
    order = np.random.default_rng(seed).permutation(count)
    return dict(zip(('pilot', 'calibration', 'evaluation'), np.array_split(order, [count // 8, count // 4])))


class QuerySampler:
    def __init__(self, records, env, episodes, seed, stride):
        self.data = records
        self.rng = np.random.default_rng(seed)
        self.graph = MazeGraph(env)
        self.xy = records.qpos[:, :2]
        self.anchor_episodes = episodes
        frames = np.arange(0, len(records.episode), stride)
        self.pool = frames[np.isin(records.episode[frames], episodes)]
        self.tree = cKDTree(self.xy[self.pool])
        self.used_episodes = set()

    def candidates(self, starts, low, high):
        anchor = starts[0]
        pool = self.pool[self.tree.query_ball_point(self.xy[anchor], high)]
        delta = self.xy[pool] - self.xy[anchor]
        distances = np.linalg.norm(delta, axis=1)
        mask = (distances > low) & ~np.isin(self.data.episode[pool], self.data.episode[starts])
        for other in starts[1:]:
            spread = np.linalg.norm(self.xy[pool] - self.xy[other], axis=1)
            mask &= (spread > low) & (spread <= high)
        pool, delta, distances = pool[mask], delta[mask], distances[mask]
        if len(pool) > 768:
            index = self.rng.choice(len(pool), 768, replace=False)
            pool, delta, distances = pool[index], delta[index], distances[index]
        fractions = np.linspace(0, 1, max(9, int(high * 10) + 1))
        points = self.xy[anchor] + delta[:, None, :] * fractions[None, :, None]
        cells = np.floor((points + self.graph.offset + self.graph.unit / 2) / self.graph.unit).astype(int)
        x, y = cells[..., 0], cells[..., 1]
        valid = (y >= 0) & (y < self.graph.maze.shape[0]) & (x >= 0) & (x < self.graph.maze.shape[1])
        free = np.zeros_like(valid)
        free[valid] = self.graph.maze[y[valid], x[valid]] == 0
        return pool, distances, ~free.all(axis=1)

    def pair(self, anchor, low_speed_difference):
        if low_speed_difference is None:
            return None
        pool = self.pool[self.tree.query_ball_point(self.xy[anchor], .45)]
        dv = np.linalg.norm(self.data.qvel[pool, :2] - self.data.qvel[anchor, :2], axis=1)
        eligible = [int(row) for row in pool[dv >= low_speed_difference]
                    if self.data.episode[row] != self.data.episode[anchor]
                    and self.data.episode[row] not in self.used_episodes
                    and row + 32 <= self.data.end[self.data.episode[row]]
                    and self.graph.cell(self.xy[row]) == self.graph.cell(self.xy[anchor])]
        return int(self.rng.choice(eligible)) if eligible else None

    def new_start(self, episode):
        lo = 0 if episode == 0 else self.data.end[episode - 1] + 1
        hi = self.data.end[episode] - 32
        return int(self.rng.integers(lo, hi + 1)) if lo <= hi else None

    def sample(self, count, target_count, minimum, high, phase, plan=None):
        """Pilot balances broad bands; formal banks prioritize measured difficulty."""
        pilot = phase == 'pilot'
        rows = []
        skipped = 0
        paired = 0
        plan = plan or {}
        requested_pairs = 0 if pilot else count // 4
        for episode in self.rng.permutation(self.anchor_episodes):
            if len(rows) // (target_count + (0 if pilot else 2)) >= count:
                break
            if episode in self.used_episodes:
                continue
            anchor = self.new_start(episode)
            if anchor is None or not self.graph.free(self.graph.cell(self.xy[anchor])):
                continue
            remaining = count - len(rows) // (target_count + (0 if pilot else 2))
            match = self.pair(anchor, plan.get('speed_delta')) if remaining >= 2 and paired < requested_pairs else None
            anchors = [anchor] if match is None else [anchor, match]
            pool, distance, blocked = self.candidates(anchors, minimum, high)
            bands = np.digitize(distance, plan.get('edges', [2., 4., 7.]))
            categories = [(int(b), bool(w)) for b, w in zip(bands, blocked)]
            eligible = {key: [] for key in set(categories)}
            for position, key in enumerate(categories):
                eligible[key].append(position)
            priority = [tuple(x) for x in plan.get('priority', ())]
            available = list(sorted(eligible))
            self.rng.shuffle(available)
            order = [k for k in priority if k in eligible]
            if not pilot:
                self.rng.shuffle(order)
                blocked_keys = [k for k in available if k[1]]
                clear_keys = [k for k in available if not k[1]]
                order += blocked_keys[:1] + clear_keys[:1]
            order += [k for k in available if k not in order]
            indices = []
            for index in range(target_count):
                keys = order if pilot or index >= 4 else order[:3]
                keys = keys + order
                chosen = None
                for key in keys[index % len(keys):] + keys[:index % len(keys)] if keys else ():
                    bucket = eligible[key]
                    while bucket:
                        candidate = bucket.pop(int(self.rng.integers(len(bucket))))
                        if all(np.linalg.norm(self.xy[pool[candidate]] - self.xy[pool[old]]) > .25
                               for old in indices):
                            chosen = candidate
                            break
                    if chosen is not None:
                        break
                if chosen is None:
                    break
                indices.append(chosen)
            if len(indices) != target_count:
                skipped += 1
                continue
            group = len(rows)
            if match is not None:
                paired += 1
            for start in anchors:
                self.used_episodes.add(int(self.data.episode[start]))
                common = dict(anchor=start, anchor_episode=int(self.data.episode[start]),
                              group=group, movement_pair=match is not None, phase=phase)
                for idx in indices:
                    goal = int(pool[idx])
                    rows.append(dict(common, target=goal, target_episode=int(self.data.episode[goal]),
                                     cross=True, wall=bool(blocked[idx]), band=int(bands[idx]),
                                     xy_distance=float(np.linalg.norm(self.xy[start] - self.xy[goal]))))
                if not pilot:
                    for offset in (8, 32):
                        goal = start + offset
                        rows.append(dict(common, target=goal, target_episode=int(self.data.episode[goal]),
                                         cross=False, wall=None, band=None, offset=offset,
                                         xy_distance=float(np.linalg.norm(self.xy[start] - self.xy[goal]))))
        expected = count * (target_count + (0 if pilot else 2))
        if len(rows) != expected:
            raise ValueError(f'{phase}: collected {len(rows)} of {expected} queries, rejected {skipped} anchors')
        for index, row in enumerate(rows):
            row.update(query=index, env_seed=int(self.rng.integers(2**31)),
                       action_seed=int(self.rng.integers(2**31)))
        return rows, {'incomplete_candidate_anchors': skipped, 'movement_pairs': paired}


def calibration_plan(rows, traces, radii, *, speed_delta):
    counts = {}
    for row, trace in zip(rows, traces, strict=True):
        key = row['band'], row['wall']
        observed = counts.setdefault(key, [0] * len(radii) + [0])
        best = float(np.min(trace['errors']))
        for idx, radius in enumerate(radii):
            observed[idx] += int(best <= radius)
        observed[-1] += 1
    groups = [{'band': band, 'wall': wall, 'n': total[-1],
               'success_rates': [n / total[-1] for n in total[:-1]]}
              for (band, wall), total in sorted(counts.items())]
    priority = [[group['band'], group['wall']] for group in groups if group['n'] >= 8
                and any(.2 <= rate <= .8 for rate in group['success_rates'])]
    if not priority:
        raise ValueError('Pilot found no supported discrimination stratum at the configured radii')
    return dict(priority=priority, groups=groups, speed_delta=speed_delta)
