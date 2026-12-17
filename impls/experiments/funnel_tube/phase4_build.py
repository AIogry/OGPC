"""Build and audit the nine Phase 4 recurrent atlas graphs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from impls.data.episodes import load_stitch_observations
from impls.runtime.artifacts import read, sha, status, write

from .ergodic_atlas import ASYM_RATIO, CLOSURE_SYMMETRIC_SLACK, K_VIABLE, ErgodicAtlas, action_weights
from .extractor import OperatorScores, actor_error
from .metric_index import MetricIndex
from .phase0_probe import METHODS, SEED, batched_mean, checked, load_hq, load_metric, load_policy, raw_actor, save_npz
from .phase1_audit import branch_events, branch_retention, corridor_metrics, graph_counts, navigation, packed_ports, walls
from .phase1_run import BODIES, NEIGHBORS, arcs, calibration, graph_features, graph_summary, prepare_audit
from .phase3_eval import graph_root
from .phase3_sweep import ext_key, seam_key


EXTENSION = {'point': 1., 'ant': 1.5, 'humanoid': .5}


def build_and_audit(args, atlas, hq, metric, features, audit, executor, ext, prior):
    _, _, xy, rows, spans, *_ = hq
    grid, baseline, official, random_pairs, pair_features, events, full_xy = audit
    suffix = f'r-{atlas.operator.thresholds.radius:g}-{ext_key(ext)}'
    root = args.output / 'offline' / args.body / args.method / suffix
    root.mkdir(parents=True, exist_ok=True)
    source = prior / 'tubes.npz'
    checked(source, read(prior / 'completion.json')[source.name])
    with np.load(source, allow_pickle=False) as tubes_data:
        np.testing.assert_array_equal(tubes_data['source_rows'], rows)
        np.testing.assert_array_equal(tubes_data['spans'], spans)
        np.testing.assert_allclose(tubes_data['arc'], atlas.arc, rtol=1e-12, atol=1e-12)
        initial = tubes_data['backbones']
    extraction = read(prior / 'evaluation.json')['extraction']
    atlas.rebuild(initial)
    original_graph = atlas.graph
    g0 = dict(**atlas.core.summary(), counts=graph_counts(atlas.graph))
    reference = read(prior / seam_key(ASYM_RATIO, K_VIABLE) / 'evaluation.json')
    assert g0['counts'] == reference['counts']
    assert g0['coverage'] == reference['scc']['coverage']
    status(root, 'flux_completion', initial=g0)
    merged, merge_iterations = atlas.fill(detour=False, log=print)
    post_merge = atlas.core.summary()
    turns, detour_iterations = atlas.fill(detour=True, log=print)
    post_detour = atlas.core.summary()
    continued = atlas.extend()
    post_continuation = atlas.core.summary()
    unsupported_contacts = atlas.certify_closure(original_graph)
    pre_prune = atlas.core.summary()
    graph, kappa, selected, kept, final = atlas.close()
    status(root, 'auditing', final=final)
    graph.save(root / 'graph.npz')
    save_npz(root / 'atlas.npz', dict(initial=initial, before_pruning=atlas.backbones,
                                     kept_chart_ids=kept, selected=selected, kappa_pi=kappa))
    port_rows = packed_ports(graph)
    graph_xy = xy[selected]
    seams = graph.edges[graph.seam_mask]
    a, b = (graph_xy[port_rows[seams[name]]] for name in ('source', 'target'))
    blocked, wall = walls(grid, a, b)
    corridors = corridor_metrics(graph, full_xy, grid)
    counts = graph_counts(graph)
    nav = navigation({'working': graph}, metric, features[selected], pair_features, official,
                     random_pairs, baseline['beta'], executor)['working']
    hits = branch_retention(graph, features[selected], atlas.index.projection[selected], metric, grid,
                            graph_xy, features, atlas.index.projection, events, blocked, executor)
    detail = dict(body=args.body, method=args.method, ext_mult=ext, radius=atlas.operator.thresholds.radius,
                  thresholds=vars(atlas.operator.thresholds), asym_ratio=ASYM_RATIO, k_viable=K_VIABLE,
                  charts=dict(stage_a=int((initial[:, 3] == 0).sum()), stage_b1=int((initial[:, 3] == 1).sum()),
                              init=len(initial), scc_merge=len(merged), detour_turn=len(turns),
                              continuation=len(continued), pruned_stubs=len(atlas.backbones) - len(kept),
                              trimmed_charts=sum(f.first != rows[atlas.backbones[i, 1]]
                                                 or f.last != rows[atlas.backbones[i, 2] - 1]
                                                 for i, f in zip(kept, graph.fragments, strict=True)),
                              working=len(graph.fragments)), counts=counts, raw7365=baseline['raw'],
                  scc=dict(initial=g0, post_merge=post_merge, post_detour=post_detour,
                           post_continuation=post_continuation, pre_prune=pre_prune, final=final),
                  closure_symmetric_slack=CLOSURE_SYMMETRIC_SLACK,
                  unsupported_symmetric_contacts=unsupported_contacts, wall=wall, corridors=corridors,
                  navigation=nav, branching=dict(retained=int(hits.sum()), count=len(hits),
                                                  rate=float(hits.mean()) if len(hits) else None),
                  extraction=extraction, merge_iterations=merge_iterations,
                  detour_iterations=detour_iterations, merged=merged, turns=turns, continued=continued)
    write(root / 'evaluation.json', detail)
    status(root, 'completed')
    return root, graph, kappa, detail


def choose(result):
    row = result[-1]
    return (row['wall']['leaks'] == 0 and row['wall']['nonfinite'] == 0,
            row['corridors']['open_cells'], row['navigation']['tasks_reached'],
            row['navigation']['long_reached'], row['scc']['pre_prune']['coverage'],
            row['corridors']['directed_transitions'])


def run(args):
    started = time.monotonic()
    body, method = args.body, args.method
    directory = args.output / 'offline' / body / method
    completion = directory / 'completion.json'
    if completion.exists():
        for name, expected in read(completion).items():
            checked(args.output / name, expected)
        return
    request = read(args.rollouts / body / 'request.json')
    thresholds, calibrated = calibration(args, body)[method]
    hq = load_hq(args, body, request, np.random.default_rng(SEED))
    locked = read(args.calibration / body / 'inputs.json')['hq']
    if any(hq[-1][k] != locked[k] for k in ('hq_sha256', 'train_sha256', 'hq_spans', 'hq_frames')):
        raise ValueError('HQ ledger differs from Phase 0b')
    observations, behavior, xy, rows, spans, episodes, *_ = hq
    full_xy = load_stitch_observations(hq[-1]['train_path'], body)[0][:, :2].copy()
    record = request['actors'][method]
    policy_sha = checked(Path(record['checkpoint']), record['checkpoint_sha256'])
    policy = load_policy(record)
    policy.env.close()
    error = actor_error(partial(batched_mean, raw_actor(policy)), observations, behavior)
    with tempfile.TemporaryDirectory(prefix='ogpc-ergodic-') as scratch, \
            ThreadPoolExecutor(max_workers=args.workers) as executor:
        metric, features, _, metric_id = load_metric(args, body, scratch, observations, rows, hq[-1])
        arc = arcs(metric, features, spans)
        valid = np.ones(len(rows), bool)
        valid[spans[:, 1] - 1] = False
        with MetricIndex(scratch, metric, features, np.flatnonzero(valid), executor, args.workers) as index:
            cache = np.full((len(features), NEIGHBORS), -2, np.int32)
            grid, baseline, official, random_pairs, pair_features = prepare_audit(args, body, metric_id, full_xy)
            audit = grid, baseline, official, random_pairs, pair_features, branch_events(grid, xy, spans), full_xy
            ext = EXTENSION[body]
            prior = args.phase3 / 'sweep' / body / method / ext_key(ext)
            operator = OperatorScores(metric, features, thresholds, index, cache, error)
            atlas = ErgodicAtlas(spans, arc, rows, episodes, features, index, operator, ext)
            initial = build_and_audit(args, atlas, hq, metric, features, audit, executor, ext, prior)
            trials = [initial]
            detail = initial[-1]
            if body == 'ant' and (detail['navigation']['tasks_reached'] < 5
                                  or detail['scc']['post_continuation']['coverage'] < .98):
                alternate_ext = 1.
                alternative = ErgodicAtlas(spans, arc, rows, episodes, features, index, operator, alternate_ext)
                trials.append(build_and_audit(args, alternative, hq, metric, features, audit, executor,
                                              alternate_ext, args.phase3 / 'sweep' / body / method / ext_key(alternate_ext)))
            source, graph, kappa, selected = max(trials, key=choose)
            historical = args.graph / body
            identities = dict(sha256=read(historical / 'inputs.json')['sha256'], hq=hq[-1], iqe=metric_id,
                              calibration=calibrated, thresholds=vars(thresholds), policy=record,
                              policy_sha256=policy_sha, neighbor_budget=NEIGHBORS,
                              query_bank_sha256=sha(args.historical_probe / body / 'random_pairs.json'),
                              initial_atlas=prior, selected=source)
            write(source / 'inputs.json', identities)
            graph_features(source, historical, features, rows, metric_id, [graph])
            artifacts = [source / name for name in ('evaluation.json', 'graph.npz', 'atlas.npz',
                                                     'inputs.json', 'iqe_features.npy', 'iqe_feature_index.npz')]
            for weight in (0., 5.):
                dest = graph_root(args.output, method, weight) / body
                dest.mkdir(parents=True, exist_ok=True)
                runtime = action_weights(graph, kappa, weight) if weight else graph
                runtime.save(dest / 'graph.npz')
                graph_summary(dest, runtime, dict(lambda_act=weight, wall=selected['wall']))
                for name in ('iqe_features.npy', 'iqe_feature_index.npz', 'inputs.json'):
                    link = dest / name
                    if not link.exists():
                        os.link(source / name, link)
                artifacts.extend(dest / name for name in ('graph.npz', 'summary.json', 'iqe_features.npy',
                                                          'iqe_feature_index.npz', 'inputs.json'))
    write(directory / 'selection.json', dict(selected=source, choices=[str(trial[0]) for trial in trials],
                                              seconds=time.monotonic() - started))
    artifacts.append(directory / 'selection.json')
    write(completion, {str(path.relative_to(args.output)): sha(path) for path in artifacts})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('datasets', 'rollouts', 'hq', 'graph', 'aqm-networks', 'calibration',
                 'historical-probe', 'phase3', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--body', choices=BODIES, required=True)
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('--workers', type=int, required=True)
    args = parser.parse_args()
    args.calibration_episodes, args.audit_episodes = 160, 1800
    run(args)


if __name__ == '__main__':
    main()
