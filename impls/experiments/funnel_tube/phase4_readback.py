"""Verify the frozen graphs and paired episode ledgers and replay failure causes."""

import argparse
from itertools import product
from pathlib import Path
import runpy

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from impls.data.episodes import load_stitch_observations
from impls.graphs.port_graph import PortGraph
from impls.graphs.trajectory_audit.geometry import Grid
from impls.runtime.artifacts import read, sha, write

from .phase0_probe import MAZE_SOURCE
from .phase1_audit import corridor_metrics, graph_counts, packed_ports
from .phase3_eval import graph_root
from .phase3_forensics import load_classifier, replay_arm
from .phase3_readback import COMPARE_KEYS, GUIDED, group, wall_mask
from .phase4_eval import BODIES, METHODS, configured_arms


COMBINATIONS = tuple(product(BODIES, METHODS))
PHASE3_BEST = 'atlas-funnel-offpath2'


def audit_graphs(args):
    root = args.root
    grid = Grid.from_source(MAZE_SOURCE)
    result = {}
    for body in BODIES:
        xy = load_stitch_observations(args.datasets / f'{body}maze-giant-stitch-v0.npz', body)[0][:, :2]
        bank = read(args.bank / body / 'random_pairs.json')
        for method in METHODS:
            key = f'{body}/{method}'
            directory = root / 'offline' / key
            for path, digest in read(directory / 'completion.json').items():
                assert sha(root / path) == digest, path
            selection = read(directory / 'selection.json')
            source = Path(selection['selected'])
            counts = read(source / 'evaluation.json')
            graph = PortGraph.load(source / 'graph.npz')
            assert graph_counts(graph) == counts['counts']
            f, g = graph.edges['source'], graph.edges['target']
            adjacency = csr_matrix((np.ones(len(f)), (f, g)), shape=(len(graph.ports),) * 2)
            n, labels = connected_components(adjacency, directed=True, connection='strong')
            cross = labels[f] != labels[g]
            sizes = np.bincount(labels)
            sinks = ((sizes == 1) & (np.bincount(labels[f[cross]], minlength=n) == 0)).sum()
            assert n == 1 and sinks == 0
            seams = graph.edges[graph.seam_mask]
            port_xy = xy[graph.train_rows[packed_ports(graph)]]
            leaks = int(wall_mask(grid, port_xy[seams['source']], port_xy[seams['target']]).sum())
            assert leaks == counts['wall']['leaks']
            geometry = corridor_metrics(graph, xy, grid)
            for name in ('open_cells', 'directed_transitions', 'total_length_m'):
                assert geometry[name] == counts['corridors'][name]
            nav = counts['navigation']
            assert len(nav['tasks']) == 5 and len(nav['long_pairs']) == len(bank) == 100
            for actual, reference in zip(nav['long_pairs'], bank, strict=True):
                assert all(actual[name] == reference[name] for name in ('start_train_row', 'goal_train_row'))
            zero = PortGraph.load(graph_root(root, method, 0.) / body / 'graph.npz')
            biased = PortGraph.load(graph_root(root, method, 5.) / body / 'graph.npz')
            assert zero.fragments == biased.fragments == graph.fragments
            np.testing.assert_array_equal(biased.ports, zero.ports)
            for name in ('source', 'target', 'd_iqe', 'c_iqe', 'step_delta'):
                np.testing.assert_array_equal(zero.edges[name], graph.edges[name])
                np.testing.assert_array_equal(biased.edges[name], graph.edges[name])
            with np.load(source / 'atlas.npz', allow_pickle=False) as data:
                kappa = np.nan_to_num(data['kappa_pi'], nan=0.)
                actual = biased.edges['weight'][biased.seam_mask]
                np.testing.assert_allclose(actual, seams['d_iqe'] - 5. * np.log(np.maximum(kappa, 1e-3)))
                np.testing.assert_array_equal(zero.edges['weight'][zero.seam_mask], seams['d_iqe'])
                assert np.isfinite(actual).all()
                assert len(data['kept_chart_ids']) == len(graph.fragments)
                assert len(data['selected']) == len(graph.arc)
            result[key] = dict(components=n, singleton_sinks=int(sinks), seam_walls=leaks,
                               open_cells=geometry['open_cells'], transitions=geometry['directed_transitions'],
                               trials=[read(Path(p) / 'evaluation.json') for p in selection['choices']])
    write(root / 'independent-offline.json', result)


def audit_loop(args):
    root = args.root
    arms = configured_arms(root)
    prior_audit = read(args.phase3 / 'independent-closed-loop.json')
    historical = prior_audit['results']
    table = {name: {} for name in ('8095', 'phase2', 'phase3', *arms)}
    for body, method in COMBINATIONS:
        key = f'{body}/{method}'
        baseline, previous = args.old / key, args.phase2 / 'funnel_policy' / key
        phase3 = args.phase3 / 'closed-loop' / PHASE3_BEST / key
        history = read(args.phase3 / 'forensics' / PHASE3_BEST / key / 'causes.json')
        historical_keys = {(r['task'], r['episode'], r['env_seed'], r['actor_seed'])
                           for r in history['failures'] if r['bucket'] == 4}
        prior_records = read(phase3 / GUIDED / 'records.json')
        prior_pairs = read(phase3 / 'pairs.json')
        track = [i for i, p in enumerate(prior_pairs)
                 if tuple(p[name] for name in COMPARE_KEYS[:4]) in historical_keys]
        zero = [i for i, p in enumerate(prior_pairs) if not p[GUIDED]['success']
                and p[GUIDED]['strict_plans'] + p[GUIDED]['fallback_plans'] == 0]
        for name, path in (('8095', baseline), ('phase2', previous), ('phase3', phase3)):
            record = group(path, baseline, previous)
            history_arm = PHASE3_BEST if name == 'phase3' else name
            record['counts'] = historical[history_arm][key]['counts']
            table[name][key] = record
        for arm, (weight, _) in arms.items():
            target = root / 'closed-loop' / arm / key
            record = group(target, baseline, previous, verify=True)
            graph = graph_root(root, method, weight) / body / 'graph.npz'
            assert sha(graph) == read(target / 'inputs.json')['sha256']['graph']
            record['counts'] = graph_counts(PortGraph.load(graph))
            guided = read(target / GUIDED / 'records.json')
            pairs = read(target / 'pairs.json')
            assert all(all(a[k] == b[k] for k in COMPARE_KEYS)
                       for a, b in zip(guided, prior_records, strict=True))
            record['phase3_zero_cohort'] = len(zero)
            record['phase3_tracking_cohort'] = len(track)
            record['phase3_zero_cohort_recovered'] = sum(guided[i]['success'] for i in zero)
            record['phase3_zero_cohort_now_planned'] = sum(pairs[i][GUIDED]['strict_plans']
                                                          + pairs[i][GUIDED]['fallback_plans'] > 0 for i in zero)
            record['phase3_tracking_cohort_recovered'] = sum(guided[i]['success'] for i in track)
            record['paired_phase3'] = [sum(a['success'] and not b['success'] for a, b in zip(guided, prior_records)),
                                       sum(not a['success'] and b['success'] for a, b in zip(guided, prior_records))]
            table[arm][key] = record
    for name, expected in (('8095', 409), ('phase2', 319), ('phase3', 358)):
        assert sum(row['successes'] for row in table[name].values()) == expected
    assert all(row['native'] == 0 for rows in table.values() for row in rows.values())
    best = max(arms, key=lambda arm: sum(row['successes'] for row in table[arm].values()))
    assert sum(row['phase3_tracking_cohort'] for row in table[best].values()) == 33
    assert sum(row['phase3_zero_cohort'] for row in table[best].values()) == 44
    write(root / 'independent-closed-loop.json', dict(runs=table, best=best))


def replay(args):
    history = args.history
    classifier = load_classifier(history / 'aggregate.slurm')
    legacy = runpy.run_path(str(history / 'impls/experiments/funnel_tube/phase2_forensics.py'))
    grid, _ = legacy['source_grid']()
    thresholds = read(history / 'aggregate.json')['thresholds'][args.body]
    old = read(args.old / args.body / args.method / GUIDED / 'records.json')
    arms = configured_arms(args.root)
    for arm in args.arms or arms:
        replay_arm(args, arm, history, classifier, thresholds, old, legacy, grid, arms=arms)


def aggregate(root, arms=None):
    closed = read(root / 'independent-closed-loop.json')
    result = {}
    for arm in arms or configured_arms(root):
        result[arm] = {}
        for body, method in COMBINATIONS:
            key = f'{body}/{method}'
            data = read(root / 'forensics' / arm / key / 'causes.json')
            assert data['episodes'] == 50
            assert sum(data['counts'].values()) == 50 - closed['runs'][arm][key]['successes']
            result[arm][key] = data
    write(root / 'forensics-readback.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    operations = {'offline': ('datasets', 'bank'), 'loop': ('old', 'phase2', 'phase3'),
                  'replay': ('history', 'old', 'datasets', 'training', 'aqm-networks'), 'aggregate': ()}
    for name, paths in operations.items():
        command = commands.add_parser(name)
        for path in ('root', *paths):
            command.add_argument(f'--{path}', type=Path, required=True)
        if name == 'replay':
            command.add_argument('--body', choices=BODIES, required=True)
            command.add_argument('--method', choices=METHODS, required=True)
        if name in ('replay', 'aggregate'):
            command.add_argument('--arms', nargs='+')
    args = parser.parse_args()
    if args.operation == 'aggregate':
        aggregate(args.root, args.arms)
    else:
        {'offline': audit_graphs, 'loop': audit_loop, 'replay': replay}[args.operation](args)


if __name__ == '__main__':
    main()
