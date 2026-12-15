"""Post-clustering coverage, wall diagnostics, and directed fragment reachability."""
from dataclasses import asdict

import numpy as np

from impls.experiments.pre_test.pileup import quantiles
from impls.experiments.trajectory_audit.preprocess_audit import EPS
from impls.graphs.trajectory_audit.geometry import arc
from impls.runtime.artifacts import write


def official_tasks(body, encode, metric, seed):
    from types import SimpleNamespace
    from unittest.mock import patch

    import gymnasium as gym
    from gymnasium.envs.mujoco import MujocoEnv
    import ogbench.locomaze  # Register official Giant environments.

    tasks, observations = [], []

    def camera_only(env):
        # The state-only maze constructor initializes camera fields after render().
        # Supply those fields without opening a graphics device on a CPU allocation.
        env.mujoco_renderer.viewer = SimpleNamespace(cam=SimpleNamespace(lookat=np.zeros(3)))

    with patch.object(MujocoEnv, 'render', camera_only):
        env = gym.make(f'{body}maze-giant-v0')
    try:
        for task, official in enumerate(env.unwrapped.task_infos, 1):
            start, info = env.reset(seed=seed, options={'task_id': task})
            goal = info['goal']
            observations.extend((start, goal))
            tasks.append(dict(task=task, name=official['task_name'], seed=seed,
                              start_cell=official['init_ij'], goal_cell=official['goal_ij'],
                              reset_start_xy=start[:2], reset_goal_xy=goal[:2]))
    finally:
        env.close()
    if len(tasks) != 5:
        raise ValueError('Expected five official Giant tasks')
    features, _ = encode(np.asarray(observations, dtype=np.float32))
    features = np.ascontiguousarray(features, dtype=np.float32)
    return tasks, features, metric.project(features)


def leak_counts(reasons):
    counts = np.bincount(reasons, minlength=4)
    leak = counts[1] + counts[3]
    return dict(pairs=counts.sum(), wall=counts[1], invalid_endpoint=counts[3],
                corner_only=counts[2], leaks=leak, leak_rate=leak / counts.sum() if counts.sum() else None)


def reachable(graph, starts, goals):
    goal = set(map(int, goals))
    queue = list(map(int, starts))
    seen = set(queue)
    while queue:
        node = queue.pop()
        if node in goal:
            return True
        for target in graph.indices[graph.indptr[node]:graph.indptr[node + 1]]:
            if target not in seen:
                seen.add(target)
                queue.append(int(target))
    return False


def topology(metric, eps, fragments, coords, grid, task_data, path):
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    n = len(fragments)
    heads = np.array([s.first for s in fragments], dtype=np.int32)
    tails = np.array([s.last for s in fragments], dtype=np.int32)
    head_features, head_proj = metric.features[heads], metric.projection[heads]
    tail_features, tail_proj = metric.features[tails], metric.projection[tails]

    def seams(bounds):
        a, b = bounds
        cost = metric.port_costs(tail_features[a:b], tail_proj[a:b], head_features, head_proj, eps)
        src, dst = np.nonzero(cost <= eps)
        return src + a, dst, cost[src, dst]

    batches = list(metric.executor.map(seams, metric.blocks(n, 64)))
    if batches:
        source, target, costs = (np.concatenate(column) for column in zip(*batches))
    else:
        source, target, costs = np.empty(0, int), np.empty(0, int), np.empty(0)
    reasons = metric.kernel.chords(coords[tails[source]], coords[heads[target]], grid)
    fragment_src = 2 * np.arange(n)
    edge_src = np.r_[fragment_src, 2 * source + 1]
    edge_dst = np.r_[fragment_src + 1, 2 * target]
    graph = sparse.csr_matrix((np.ones(len(edge_src), dtype=np.int8), (edge_src, edge_dst)), shape=(2*n, 2*n))
    weak, weak_ids = connected_components(graph, directed=True, connection='weak')
    strong, strong_ids = connected_components(graph, directed=True, connection='strong')

    tasks, task_features, task_proj = task_data
    start_costs = metric.port_costs(task_features[::2].copy(), task_proj[::2].copy(),
                                   head_features, head_proj, np.inf)
    goal_costs = metric.port_costs(task_features[1::2].copy(), task_proj[1::2].copy(),
                                  tail_features, tail_proj, np.inf)
    results = []
    for task, a, b in zip(tasks, start_costs, goal_costs):
        starts, goals = np.flatnonzero(a <= eps), np.flatnonzero(b <= eps)
        closest_start, closest_goal = (int(a.argmin()), int(b.argmin())) if n else (None, None)
        fallback_starts = starts if len(starts) or not n else [closest_start]
        fallback_goals = goals if len(goals) or not n else [closest_goal]
        results.append(dict(**task, start_attachments=starts, goal_attachments=goals,
                            nearest_head=closest_start, nearest_tail=closest_goal,
                            nearest_head_iqe=a[closest_start] if n else None,
                            nearest_tail_iqe=b[closest_goal] if n else None,
                            strict_reachable=reachable(graph, 2 * starts, 2 * goals + 1),
                            fallback_reachable=reachable(graph, 2 * np.asarray(fallback_starts, dtype=int),
                                                         2 * np.asarray(fallback_goals, dtype=int) + 1),
                            start_used_fallback=bool(n and not len(starts)),
                            goal_used_fallback=bool(n and not len(goals))))
    np.savez_compressed(path, fragments=np.array([[s.segment, s.episode, s.first, s.last]
                                                 for s in fragments], dtype=np.int32).reshape(-1, 4),
                        seam_tail_fragment=source, seam_head_fragment=target, seam_iqe=costs,
                        seam_wall_reason=reasons, weak_component=weak_ids, strong_component=strong_ids,
                        task_start_head_costs=start_costs, task_goal_tail_costs=goal_costs)
    return dict(fragments=n, ports=2*n, seams=len(costs), self_seams=np.count_nonzero(source == target),
                wcc_count=weak, scc_count=strong, largest_wcc_ports=np.bincount(weak_ids).max(initial=0),
                largest_scc_ports=np.bincount(strong_ids).max(initial=0),
                seam_leak=leak_counts(reasons), tasks=results,
                strict_reachable_tasks=sum(t['strict_reachable'] for t in results),
                fallback_reachable_tasks=sum(t['fallback_reachable'] for t in results))


def audit(result, metric, rules, coords, row_cells, full_cells, grid, task_data, output):
    output.mkdir(exist_ok=False)
    clusters, rare = result['clusters'], result['rare_spans']
    centers = [group['center'] for group in clusters]
    covered = result['covered']
    support = [len(group['members']) for group in clusters]
    center_mask = np.zeros_like(covered)
    center_frames, center_xy, ratios, seed_ratios = [], [], [], []
    path_counts = np.zeros(4, dtype=np.int64)
    leaking_members = member_pairs = 0
    ledger = []

    def match(center, member):
        if center == member:
            return np.zeros(4, dtype=np.int64)
        distance, pairs = metric.frechet(center, member, rules.eps, trace=True)
        if distance > rules.eps or not len(pairs):
            raise RuntimeError('Center drift detected during independent alignment audit')
        reasons = metric.kernel.chords(coords[pairs[:, 0]], coords[pairs[:, 1]], grid)
        return np.bincount(reasons, minlength=4)

    for group in clusters:
        center, seed, members = group['center'], group['seed'], group['members']
        center_frames.append(len(center))
        center_mask[center.first:center.last + 1] = True
        center_xy.append(arc(coords[center.first:center.last + 1])[-1])
        center_len = metric.length(center.first, center.last)
        seed_len = metric.length(seed.first, seed.last)
        members_audit = []
        counts = metric.executor.map(lambda span: match(center, span), members)
        for member, count in zip(members, counts):
            member_len = metric.length(member.first, member.last)
            ratio = member_len / center_len
            seed_ratio = member_len / seed_len
            if member != seed:
                seed_ratios.append(seed_ratio)
            if member != center:
                ratios.append(ratio)
                path_counts += count
                leaking_members += int(count[1] + count[3] > 0)
                member_pairs += 1
            members_audit.append(dict(**asdict(member), iqe_arc=member_len,
                                      center_arc_ratio=ratio, seed_arc_ratio=seed_ratio,
                                      directed_eta=metric.net(member.first, member.last) / (member_len + EPS),
                                      chord_counts=count))
        record = {k: v for k, v in group.items() if k not in ('members', 'center', 'seed', 'eligible_span')}
        ledger.append(dict(**record, center=asdict(center), seed=asdict(seed), center_length_xy_m=center_xy[-1],
                           eligible_span=asdict(group['eligible_span']), members=members_audit))
    rejected = [dict(span=asdict(item['span']),
                     proposal=asdict(item['proposal']) if item['proposal'] else None,
                     cotravel_support=item['cotravel_support'], p4_support=item['p4_support'])
                for item in result['rejected']]
    write(output / 'clusters.json', dict(clusters=ledger, rejected_seed_spans=rejected,
                                         rare_uncovered=[asdict(span) for span in rare]))
    np.savez_compressed(output / 'coverage.npz', covered=covered, rare_uncovered=result['rare'])
    covered_cells = np.unique(row_cells[covered]).size
    center_cells = np.unique(row_cells[center_mask]).size
    total_pairs = int(path_counts.sum())
    radii = [group['seed_radius'] - group['center_radius'] for group in clusters]
    return dict(
        stats=dict(clusters=len(clusters), stop=result['stop'], seed_trials=result['trials'],
                   rejected_seed_spans=len(rejected), member_intervals=sum(support),
                   support_p10_p50_p90=quantiles(support), center_frames_p10_p50_p90=quantiles(center_frames),
                   center_xy_m_p10_p50_p90=quantiles(center_xy),
                   medoid_replacements=sum(group['medoid_replaced'] for group in clusters),
                   medoid_replacement_rate=np.mean([g['medoid_replaced'] for g in clusters]) if clusters else None,
                   mean_radius_reduction_iqe=np.mean(radii) if radii else None,
                   mean_radius_reduction_replaced_iqe=np.mean([r for r, g in zip(radii, clusters)
                                                              if g['medoid_replaced']])
                   if any(g['medoid_replaced'] for g in clusters) else None),
        coverage=dict(hq_frames=len(covered), covered_frames=covered.sum(), hq_frame_coverage=covered.mean(),
                      full_train_xy_cells=full_cells, covered_xy_cells=covered_cells,
                      xy_grid_coverage=covered_cells / full_cells, center_xy_cells=center_cells,
                      center_xy_grid_coverage=center_cells / full_cells, rare_uncovered_spans=len(rare),
                      rare_uncovered_frames=result['rare'].sum(), rare_uncovered_rate=result['rare'].mean(),
                      other_uncovered_frames=(~(covered | result['rare'])).sum()),
        cleanliness=dict(member_center_matched_pairs=member_pairs, leaking_member_pairs=leaking_members,
                         member_pair_cross_wall_rate=leaking_members / member_pairs if member_pairs else None,
                         alignment_chords=total_pairs, alignment_wall_chords=path_counts[1],
                         alignment_invalid_endpoint_chords=path_counts[3], alignment_corner_chords=path_counts[2],
                         alignment_cross_wall_rate=(path_counts[1] + path_counts[3]) / total_pairs if total_pairs else None,
                         member_center_arc_ratio_p10_p50_p90=quantiles(ratios),
                         p4_member_seed_arc_ratio_p10_p50_p90=quantiles(seed_ratios)),
        topology={name: topology(metric, rules.eps, fragments, coords, grid, task_data, output / f'{name}.npz')
                  for name, fragments in (('clusters_only', centers), ('clusters_plus_rare', centers + rare))},
        cost_counts=dict(cotravel_exact_costs=result['cotravel_exact_costs'],
                         p4_exact_costs=result['p4_exact_costs']))
