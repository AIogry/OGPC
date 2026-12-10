"""Full local state-goal grids and comparisons against observed first-hit times."""
from collections import defaultdict
from itertools import combinations, zip_longest

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr


def make_queries(records, config):
    xy = records.qpos[:, :2].astype(np.float64)
    frames = np.arange(0, len(xy), 4)
    locations = xy[frames]
    tree = cKDTree(locations)
    rng = np.random.default_rng(config['query_seed'])
    low, high = config['initial_distance_m']
    centers, queries = [], []

    def distinct_rows(candidates, limit, excluded, separation=0.):
        episodes = set(excluded)
        chosen = []
        for row in candidates:
            episode = int(records.episode[row])
            if episode in episodes or any(np.linalg.norm(xy[row] - xy[old]) < separation for old in chosen):
                continue
            chosen.append(int(row))
            episodes.add(episode)
            if len(chosen) == limit:
                break
        return chosen

    for center in frames[rng.permutation(len(frames))]:
        if any(np.linalg.norm(xy[center] - xy[old]) < config['min_region_spacing_m'] for old in centers):
            continue
        near = frames[tree.query_ball_point(xy[center], config['start_radius_m'], return_sorted=True)]
        states = distinct_rows(rng.permutation(near), config['states_per_region'], ())
        if len(states) != config['states_per_region']:
            continue
        nearby = frames[tree.query_ball_point(xy[states[0]], high, return_sorted=True)]
        distances = np.linalg.norm(xy[nearby, None] - xy[states], axis=-1)
        mask = ((distances >= low) & (distances <= high)).all(axis=1)
        nearby, distances = nearby[mask], distances[mask]
        order = rng.permutation(len(nearby))
        bands = np.digitize(distances.mean(axis=1), np.linspace(low, high, 5)[1:-1])
        buckets = [iter(nearby[order[bands[order] == band]]) for band in range(4)]
        interleaved = (row for band in zip_longest(*buckets) for row in band if row is not None)
        goals = distinct_rows(interleaved, config['goals_per_region'], records.episode[states], separation=.25)
        if len(goals) != config['goals_per_region']:
            continue
        region = len(centers)
        centers.append(int(center))
        for state in states:
            for goal in goals:
                queries.append(dict(query=len(queries), region=region, center=int(center), anchor=state, target=goal,
                                    xy_m=float(np.linalg.norm(xy[state] - xy[goal])),
                                    env_seed=int(rng.integers(2**31)), action_seed=int(rng.integers(2**31))))
        if len(centers) == config['regions']:
            return queries
    raise ValueError(f'Found {len(centers)} of {config["regions"]} complete local grids')


def first_hits(queries, traces, scores, radii):
    rows = []
    for query, trace, score in zip(queries, traces, scores, strict=True):
        if trace['query'] != query['query']:
            raise ValueError('Trace and query order differ')
        hits = {}
        for radius in radii:
            crossing = np.flatnonzero(trace['errors'] <= radius)
            hits[f'{radius:g}'] = int(crossing[0]) if len(crossing) else None
        rows.append(dict(query, iqe=float(score), hits=hits, observed_steps=len(trace['errors']) - 1,
                         stop=trace['stop']))
    return rows


def compare(rows, config):
    groups = defaultdict(list)
    for row in rows:
        groups[row['region'], row['anchor']].append(row)
    summaries = []
    for radius in config['radii_m']:
        key = f'{radius:g}'
        credit = {'xy_m': 0., 'iqe': 0.}
        comparable = tied = unknown = 0
        for goals in groups.values():
            for a, b in combinations(goals, 2):
                ta, tb = a['hits'][key], b['hits'][key]
                if ta == tb and ta is not None:
                    tied += 1
                    continue
                if ta is not None and (ta < tb if tb is not None else ta <= b['observed_steps']):
                    earlier, later = a, b
                elif tb is not None and (tb < ta if ta is not None else tb <= a['observed_steps']):
                    earlier, later = b, a
                else:
                    unknown += 1
                    continue
                comparable += 1
                for metric in credit:
                    diff = earlier[metric] - later[metric]
                    credit[metric] += 1 if diff < 0 else .5 if diff == 0 else 0
        reached = [row for row in rows if row['hits'][key] is not None]
        metric_summary = {}
        for metric, correct in credit.items():
            hit_scores = [row[metric] for row in reached]
            hit_steps = [row['hits'][key] for row in reached]
            correlation = (float(spearmanr(hit_scores, hit_steps).statistic)
                           if len(set(hit_scores)) > 1 and len(set(hit_steps)) > 1 else None)
            values = np.array([row[metric] for row in rows])
            cutoffs = np.unique(np.quantile(values, [.25, .5, .75]))
            bins = np.searchsorted(cutoffs, values, side='left')
            distance_bins = []
            for index in np.unique(bins):
                chosen = np.flatnonzero(bins == index)
                times = [rows[i]['hits'][key] for i in chosen if rows[i]['hits'][key] is not None]
                distance_bins.append(dict(min=float(values[chosen].min()), max=float(values[chosen].max()),
                                          queries=len(chosen), reached=len(times),
                                          median_hit_steps=float(np.median(times)) if times else None))
            metric_summary[metric] = dict(order_accuracy=correct / comparable if comparable else None,
                                          spearman_on_hits=correlation, distance_bins=distance_bins)
        bands = []
        low, high = config['initial_distance_m']
        edges = np.linspace(low, high, 5)
        for i, (left, right) in enumerate(zip(edges, edges[1:])):
            band = [row for row in rows if left <= row['xy_m'] and
                    (row['xy_m'] < right or i == 3 and row['xy_m'] <= right)]
            bands.append(dict(min_m=float(left), max_m=float(right), queries=len(band),
                              reached=sum(row['hits'][key] is not None for row in band)))
        summaries.append(dict(radius_m=radius, queries=len(rows), reached=len(reached), comparable=comparable,
                              tied=tied, unknown=unknown, xy_bands=bands, metrics=metric_summary))
    return summaries
