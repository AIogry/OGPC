"""Build the overlapping atlas and audit all Phase 3 offline sweep points."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import tempfile
import time

import numpy as np

from impls.data.episodes import load_stitch_observations
from impls.graphs.port_graph import PortGraphQuery
from impls.runtime.artifacts import read, sha, status, write

from .atlas import AtlasQuery, certify_seams, seam_keep, working_graph
from .bridge_completion import build
from .extractor import OperatorScores, actor_error, extract
from .metric_index import MetricIndex
from .phase0_probe import METHODS, SEED, batched_mean, checked, load_hq, load_metric, load_policy, raw_actor, save_npz
from .phase1_audit import branch_events, branch_retention, corridor_metrics, graph_counts, navigation, packed_ports, walls
from .phase1_run import BODIES, NEIGHBORS, arcs, calibration, graph_features, graph_summary, prepare_audit


EXTENSIONS = (0., .5, 1., 1.5)
SEAM_SETTINGS = ((1., 0.), (1.5, .10), (1.5, .25), (2., .10), (2., .25))


def ext_key(extension):
    return f'ext-{extension:g}'


def seam_key(ratio, k):
    return f'asym-{ratio:g}-k-{k:.2f}'


def sweep_extension(args, output, extension, hq, arc, metric, features, metric_id,
                    index, operator, audit, executor, identities):
    completion = output / 'completion.json'
    if completion.exists():
        for name, expected in read(completion).items():
            checked(output / name, expected)
        return
    output.mkdir(parents=True, exist_ok=True)
    _, _, xy, rows, spans, episodes, *_ = hq
    grid, baseline, official, random_pairs, pair_features, events, full_xy = audit
    thresholds = operator.thresholds
    status(output, 'extracting', extension=extension)
    tubes, extraction, parity = extract(metric, features, spans, arc, index, operator,
                                        extension=extension * thresholds.horizon)
    backbones = tubes['backbones']
    if not len(backbones):
        raise RuntimeError('No eligible Phase 3 axis')
    control_parity = None
    if extension == 0:
        path = args.control / args.method / args.body / 'tubes.npz'
        with np.load(path, allow_pickle=False) as prior:
            control_parity = dict(file=path, sha256=sha(path), fields={
                name: bool(np.array_equal(prior[name], value, equal_nan=True))
                for name, value in tubes.items()})
    extension_rows = backbones[:, 2] - backbones[:, 1]
    seeds = tubes.get('seed_intervals', backbones[:, 1:3])
    raw, _, selected, scan = build(backbones, rows, episodes, features, index,
                                    thresholds.epsilon, {}, ())
    certificate = certify_seams(raw, selected, operator, max_ratio=2.)
    raw.save(output / 'graph_raw.npz')
    save_npz(output / 'seams.npz', certificate)
    save_npz(output / 'tubes.npz', dict(**tubes, selected=selected, source_rows=rows, spans=spans,
                                       episodes=episodes, arc=arc))
    frame_features = features[selected]
    graph_features(output, args.graph / args.body, features, rows, metric_id, [raw])
    write(output / 'inputs.json', identities)

    # All geometry reads below audit the already fixed axes and seam decisions.
    keep_by_key = {seam_key(ratio, k): seam_keep(raw, certificate, ratio, k)
                   for ratio, k in SEAM_SETTINGS}
    raw_seams = raw.edges[raw.seam_mask]
    port_rows = packed_ports(raw)
    graph_xy = xy[selected]
    a, b = (graph_xy[port_rows[raw_seams[name]]] for name in ('source', 'target'))
    all_walls, _ = walls(grid, a, b)
    absorbed = np.flatnonzero(tubes['projections'] >= 0)
    blocked_absorption, absorption = walls(grid, xy[absorbed], xy[tubes['projections'][absorbed]])
    corridors = corridor_metrics(raw, full_xy, grid)
    configs, queries, summaries, branches = {}, {}, {}, {}
    for (ratio, k), (key, keep) in zip(SEAM_SETTINGS, keep_by_key.items(), strict=True):
        status(output, 'auditing_branches', ratio=ratio, k=k, seams=int(keep.sum()))
        graph = working_graph(raw, keep, certificate)
        guarded = AtlasQuery(graph, scc_guard=True)
        core = guarded.core
        _, seam_wall = walls(grid, a[keep], b[keep])
        counts = graph_counts(graph)
        branches[key] = branch_retention(graph, frame_features, index.projection[selected], metric,
                                         grid, graph_xy, features, index.projection, events,
                                         all_walls[keep], executor, recurrent_core=core)
        configs[key] = graph
        queries[key + '/unguarded'] = PortGraphQuery(graph)
        queries[key + '/guarded'] = guarded
        detail = output / key
        detail.mkdir(exist_ok=True)
        graph.save(detail / 'graph.npz')
        graph_summary(detail, graph, dict(wall=seam_wall))
        save_npz(detail / 'audit.npz', dict(keep=keep, seam_wall=all_walls[keep],
                                          giant_scc_mask=core.giant_scc_mask,
                                          giant_fragment_mask=core.giant_fragment_mask,
                                          start_mask=core.start_mask, goal_mask=core.goal_mask,
                                          branch_retained=branches[key]))
        summaries[key] = dict(asym_ratio=ratio, k_viable=k if ratio > 1 else None, counts=counts,
                              compression={name: baseline['raw'][name] / counts[name] if counts[name] else None
                                           for name in ('ports', 'mids', 'seams')},
                              wall=seam_wall,
                              asymmetric=int((keep & (raw_seams['c_iqe'] > thresholds.epsilon)).sum()),
                              scc=dict(components=core.components, ports=int(core.giant_scc_mask.sum()),
                                       coverage=float(core.giant_scc_mask.mean()),
                                       fragments=int(core.giant_fragment_mask.sum()),
                                       singletons=core.singleton_sccs, dead_end_singletons=core.dead_end_singletons))
    status(output, 'auditing_queries', queries=len(pair_features), settings=len(queries))
    nav = navigation(configs, metric, frame_features, pair_features, official, random_pairs,
                     baseline['beta'], executor, queries=queries)
    for key, detail in summaries.items():
        for i, name in enumerate(('unguarded', 'guarded')):
            hits = branches[key][:, i]
            detail[name] = dict(**nav[key + '/' + name], branch_count=len(hits), branch_retained=int(hits.sum()),
                                branch_retention=float(hits.mean()) if len(hits) else None)
        write(output / key / 'evaluation.json', detail)
    save_npz(output / 'geometry.npz', dict(absorbed_rows=absorbed, absorption_wall=blocked_absorption,
                                           raw_seam_wall=all_walls, branch_events=events))
    write(output / 'evaluation.json', dict(
        body=args.body, method=args.method, ext_mult=extension, L_ext=extension * thresholds.horizon,
        K=len(backbones), stage_a=int((backbones[:, 3] == 0).sum()), stage_b1=int(backbones[:, 3].sum()),
        stage_b2=0, extended_tubes=int((extension_rows > seeds[:, 1] - seeds[:, 0]).sum()),
        duplicate_chart_frames=int(len(selected) - len(np.unique(selected))), corridors=corridors,
        absorption_wall=absorption, control_parity=control_parity, extraction=extraction,
        cap_parity=parity, scan=scan, baseline=baseline, variants=summaries))
    files = ['evaluation.json', 'graph_raw.npz', 'seams.npz', 'tubes.npz', 'geometry.npz', 'inputs.json',
             'iqe_feature_index.npz', 'iqe_features.npy']
    files += [f'{key}/{name}' for key in configs for name in
              ('evaluation.json', 'graph.npz', 'summary.json', 'audit.npz')]
    write(completion, {name: sha(output / name) for name in files})
    status(output, 'completed', ext_mult=extension, tubes=len(backbones))


def run(args):
    started = time.monotonic()
    body, method = args.body, args.method
    root = args.output / 'sweep' / body / method
    root.mkdir(parents=True, exist_ok=True)
    request = read(args.rollouts / body / 'request.json')
    thresholds, calibrated = calibration(args, body)[method]
    hq = load_hq(args, body, request, np.random.default_rng(SEED))
    locked = read(args.calibration / body / 'inputs.json')['hq']
    if any(hq[-1][key] != locked[key] for key in ('hq_sha256', 'train_sha256', 'hq_spans', 'hq_frames')):
        raise ValueError('HQ ledger differs from the Phase 0b calibration')
    observations, behavior, xy, rows, spans, *_ = hq
    if not np.all(rows[1:] >= rows[:-1]):
        raise ValueError('HQ packed rows must preserve original order')
    full_xy = load_stitch_observations(hq[-1]['train_path'], body)[0][:, :2].copy()
    record = request['actors'][method]
    policy_sha = checked(Path(record['checkpoint']), record['checkpoint_sha256'])
    policy = load_policy(record)
    policy.env.close()
    error = actor_error(partial(batched_mean, raw_actor(policy)), observations, behavior)
    with tempfile.TemporaryDirectory(prefix='ogpc-atlas-') as scratch, \
            ThreadPoolExecutor(max_workers=args.workers) as executor:
        metric, features, _, metric_id = load_metric(args, body, scratch, observations, rows, hq[-1])
        arc = arcs(metric, features, spans)
        valid = np.ones(len(rows), bool)
        valid[spans[:, 1] - 1] = False
        with MetricIndex(scratch, metric, features, np.flatnonzero(valid), executor, args.workers) as index:
            cache = np.full((len(features), NEIGHBORS), -2, np.int32)
            grid, baseline, official, random_pairs, pair_features = prepare_audit(args, body, metric_id, full_xy)
            audit = grid, baseline, official, random_pairs, pair_features, branch_events(grid, xy, spans), full_xy
            historical = args.graph / body
            identities = dict(sha256=read(historical / 'inputs.json')['sha256'], hq=hq[-1], iqe=metric_id,
                              calibration=calibrated, thresholds=vars(thresholds), policy=record,
                              policy_sha256=policy_sha, neighbor_budget=NEIGHBORS,
                              query_bank_sha256=sha(args.historical_probe / body / 'random_pairs.json'))
            for extension in EXTENSIONS:
                operator = OperatorScores(metric, features, thresholds, index, cache, error)
                sweep_extension(args, root / ext_key(extension), extension, hq, arc, metric, features,
                                metric_id, index, operator, audit, executor, identities)
    status(root, 'completed', seconds=time.monotonic() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('datasets', 'rollouts', 'hq', 'graph', 'aqm-networks', 'calibration',
                 'historical-probe', 'control', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--body', choices=BODIES, required=True)
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('--workers', type=int, required=True)
    args = parser.parse_args()
    args.calibration_episodes, args.audit_episodes = 160, 1800
    run(args)


if __name__ == '__main__':
    main()
