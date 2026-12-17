"""Read back Phase 3 sweep and 8095-paired rollout ledgers independently."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from impls.data.episodes import load_stitch_observations
from impls.graphs.port_graph import PortGraph
from impls.graphs.trajectory_audit.geometry import Grid
from impls.runtime.artifacts import read, sha, write

from impls.experiments.funnel_tube.phase0_probe import MAZE_SOURCE
from impls.experiments.funnel_tube.phase3_eval import ARMS, graph_root
from impls.experiments.funnel_tube.phase3_sweep import BODIES, EXTENSIONS, METHODS, SEAM_SETTINGS, ext_key, seam_key


KEYS = ('task', 'episode', 'env_seed', 'actor_seed')
COMPARE_KEYS = (*KEYS, 'initial_state', 'goal', 'policy_goal')
GUIDED = 'iqe_port_graph'


def wall_mask(grid, first, last):
    reasons = grid.pair_reasons(first, last)
    assert not (reasons == 'nonfinite').any()
    return reasons == 'wall'


def audit_extension(root, body, method, ext, grid, xy):
    directory = root / 'sweep' / body / method / ext_key(ext)
    for name, digest in read(directory / 'completion.json').items():
        assert sha(directory / name) == digest, directory / name
    data = read(directory / 'evaluation.json')
    raw = PortGraph.load(directory / 'graph_raw.npz')
    with np.load(directory / 'tubes.npz', allow_pickle=False) as tubes:
        selected, rows = tubes['selected'], tubes['source_rows']
        absorbed = np.flatnonzero(tubes['projections'] >= 0)
        absorption = wall_mask(grid, xy[rows[absorbed]], xy[rows[tubes['projections'][absorbed]]])
        np.testing.assert_array_equal(raw.train_rows, rows[selected])
        backbones = tubes['backbones']
        lo, hi = tubes['spans'][backbones[:, 0]].T
        assert len(backbones) == data['K'] and data['stage_b2'] == 0
        assert ((lo <= backbones[:, 1]) & (backbones[:, 2] <= hi)).all()
        if ext:
            seeds, arc = tubes['seed_intervals'], tubes['arc']
            assert ((backbones[:, 1] <= seeds[:, 0]) & (seeds[:, 1] <= backbones[:, 2])).all()
            for distance in (arc[seeds[:, 0]] - arc[backbones[:, 1]],
                             arc[backbones[:, 2] - 1] - arc[seeds[:, 1] - 1]):
                assert (distance <= data['L_ext'] + 1e-10).all()
    assert int(absorption.sum()) == data['absorption_wall']['leaks']
    assert len(absorption) == data['absorption_wall']['pairs']
    ports = raw.frame_offsets[raw.ports[:, 0]] + raw.ports[:, 1]
    seam = raw.edges[raw.seam_mask]
    packed = raw.train_rows[ports]
    a, b = (xy[packed[seam[key]]] for key in ('source', 'target'))
    wall = wall_mask(grid, a, b)
    with np.load(directory / 'seams.npz', allow_pickle=False) as certificate:
        progress, kappa = certificate['A_progress'], certificate['kappa_pi']
    assert np.isfinite(kappa).all() and ((0 <= kappa) & (kappa <= 1)).all()
    compact = {}
    for ratio, minimum in SEAM_SETTINGS:
        key = seam_key(ratio, minimum)
        variant = directory / key
        info = data['variants'][key]
        working = PortGraph.load(variant / 'graph.npz')
        eps = raw.eps_seam
        expected = (seam['d_iqe'] <= eps) & ((seam['c_iqe'] <= eps) | (
            (seam['c_iqe'] <= eps * ratio) & (kappa >= minimum) & (progress > 0)))
        with np.load(variant / 'audit.npz', allow_pickle=False) as audit:
            np.testing.assert_array_equal(audit['keep'], expected)
            np.testing.assert_array_equal(audit['seam_wall'], wall[expected])
            branch = audit['branch_retained']
            core = audit['giant_scc_mask']
        assert info['wall']['leaks'] == int(wall[expected].sum())
        kept_seams = working.edges[working.seam_mask]
        assert info['counts']['seams'] == len(kept_seams) == int(expected.sum())
        np.testing.assert_array_equal(kept_seams['d_iqe'], seam['d_iqe'][expected])
        np.testing.assert_array_equal(kept_seams['weight'], kept_seams['d_iqe'])
        edge = working.edges
        n = len(working.ports)
        adj = csr_matrix((np.ones(len(edge)), (edge['source'], edge['target'])), shape=(n, n))
        _, labels = connected_components(adj, directed=True, connection='strong')
        sizes = np.bincount(labels)
        np.testing.assert_array_equal(core, labels == sizes.argmax())
        source = edge['source'][labels[edge['source']] != labels[edge['target']]]
        sinks = np.setdiff1d(np.flatnonzero(sizes[labels] == 1), source)
        assert len(sinks) == info['scc']['dead_end_singletons'] and int(core.sum()) == info['scc']['ports']
        detail = {k: v for k, v in info.items() if k not in ('unguarded', 'guarded')}
        for i, guard in enumerate(('unguarded', 'guarded')):
            result = info[guard]
            assert len(result['tasks']) == 5 and len(result['long_pairs']) == 100
            assert sum(r['reachable'] for r in result['tasks']) == result['tasks_reached']
            assert sum(r['reachable'] for r in result['long_pairs']) == result['long_reached']
            assert int(branch[:, i].sum()) == result['branch_retained']
            detail[guard] = dict(tasks=[r['reachable'] for r in result['tasks']],
                                 tasks_reached=result['tasks_reached'], long_reached=result['long_reached'],
                                 branch_retained=result['branch_retained'], branch_count=len(branch))
        compact[key] = detail
    return {**{key: data[key] for key in ('body', 'method', 'ext_mult', 'L_ext', 'K', 'corridors',
                                          'stage_a', 'stage_b1', 'stage_b2', 'extended_tubes',
                                          'duplicate_chart_frames', 'absorption_wall', 'control_parity')},
            'variants': compact}


def trajectories(directory, records):
    with np.load(directory / 'trajectories.npz', allow_pickle=False) as data:
        obs, acts = data['observations'], data['actions']
        oo, ao = data['observation_offsets'], data['action_offsets']
        steps = np.array([row['steps'] for row in records])
        np.testing.assert_array_equal(np.diff(ao), steps)
        np.testing.assert_array_equal(np.diff(oo), steps + 1)
        assert oo[0] == ao[0] == 0 and oo[-1] == len(obs) and ao[-1] == len(acts)
        assert np.isfinite(obs).all() and np.isfinite(acts).all()
        np.testing.assert_array_equal(obs[oo[:-1]], np.asarray([row['initial_state'] for row in records],
                                                              dtype=obs.dtype))


def group(directory, old=None, phase2=None, cohort=None, *, verify=False):
    assert read(directory / 'status.json')['status'] == 'completed'
    pairs = read(directory / 'pairs.json')
    native = read(directory / 'native/records.json')
    guided = read(directory / GUIDED / 'records.json')
    assert len(pairs) == len(native) == len(guided) == 50
    if verify:
        trajectories(directory / 'native', native)
        trajectories(directory / GUIDED, guided)
    old_guided = read(old / GUIDED / 'records.json') if old else guided
    previous = read(phase2 / GUIDED / 'records.json') if phase2 else guided
    policy = read(directory / 'policy.json')
    for prior_run in (old, phase2):
        if prior_run is not None:
            prior_policy = read(prior_run / 'policy.json')
            assert prior_policy['eval_seed'] == policy['eval_seed']
            assert all(prior_policy['record'][k] == policy['record'][k]
                       for k in ('checkpoint_sha256', 'flags_sha256', 'seed', 'updates'))
    by_task = {t: [r for r in guided if r['task'] == t] for t in range(1, 6)}
    assert all(len(rows) == 10 for rows in by_task.values())
    guides = [row[GUIDED] for row in pairs]
    for pair, a, b, ref, prior in zip(pairs, native, guided, old_guided, previous, strict=True):
        assert all(a[k] == b[k] == ref[k] == prior[k] for k in COMPARE_KEYS)
        assert all(pair[k] == a[k] for k in KEYS)
        assert all(pair[arm][k] == row[k] for arm, row in (('native', a), (GUIDED, b))
                   for k in ('success', 'steps'))
    native_parity = old is None or all(sha(directory / 'native' / name) == sha(old / 'native' / name)
                                       for name in ('records.json', 'trajectories.npz'))
    assert native_parity
    counts = ('strict_plans', 'fallback_plans', 'failed_plans', 'off_path_replans', 'replans')
    success = [r['success'] for r in guided]
    success_steps = [r['steps'] for r in guided if r['success']]
    truth = read(directory / 'summary.json')
    assert sum(success) == truth['overall'][GUIDED]['successes']
    return dict(successes=sum(success), native=sum(r['success'] for r in native), native_parity=native_parity,
                tasks=[sum(r['success'] for r in rows) for rows in by_task.values()],
                zero_path=sum(not r['success'] and r['strict_plans'] + r['fallback_plans'] == 0 for r in guides),
                offpath_failed=sum(not r['success'] and r['off_path_replans'] > 0 for r in guides),
                phase2_tracking_cohort=len(cohort or ()),
                tracking_cohort_recovered=sum(success[i] for i in cohort or ()),
                tracking_cohort_offpath=sum(not success[i] and guides[i]['off_path_replans'] > 0
                                            for i in cohort or ()),
                paired_8095=[sum(a and not b['success'] for a, b in zip(success, old_guided)),
                             sum(not a and b['success'] for a, b in zip(success, old_guided))],
                paired_phase2=[sum(a and not b['success'] for a, b in zip(success, previous)),
                               sum(not a and b['success'] for a, b in zip(success, previous))],
                guided_seconds=truth['arm_seconds'][GUIDED], guided_steps=sum(r['steps'] for r in guided),
                mean_steps_on_success=float(np.mean(success_steps)) if success_steps else None,
                reverse_attachments=sum(r.get('reverse_attachments', 0) for r in guides),
                **{key: sum(r[key] for r in guides) for key in counts})


def audit_loop(root, old, phase2, forensics):
    old_summary = read(phase2 / 'independent_readback.json')['runs']['8095']
    historical_cohorts = {}
    with forensics.open(newline='') as handle:
        for row in csv.DictReader(handle):
            if row['bucket'] == '4':
                key = row['body'], row['policy']
                historical_cohorts.setdefault(key, []).append((int(row['task']) - 1) * 10 + int(row['episode']))
    assert sum(map(len, historical_cohorts.values())) == 47
    table = {arm: {} for arm in ('8095', 'phase2', *ARMS)}
    for body, method in product(BODIES, METHODS):
        key = f'{body}/{method}'
        ref, previous = old / key, phase2 / 'funnel_policy' / key
        cohort = historical_cohorts.get((body, method), [])
        table['8095'][key] = group(ref, phase2=previous, cohort=cohort)
        table['8095'][key]['counts'] = old_summary[key]['graph']
        table['phase2'][key] = group(previous, ref, cohort=cohort)
        historic = PortGraph.load(read(previous / 'inputs.json')['paths']['graph'])
        lengths = np.diff(historic.frame_offsets)[historic.ports[:, 0]]
        table['phase2'][key]['counts'] = dict(ports=len(historic.ports), seams=int(historic.seam_mask.sum()),
                                             mids=int(((historic.ports[:, 1] > 0) &
                                                       (historic.ports[:, 1] < lengths - 1)).sum()))
        for arm, (weight, _) in ARMS.items():
            target = root / 'closed-loop' / arm / key
            table[arm][key] = group(target, ref, previous, cohort, verify=True)
            graph = graph_root(root, method, weight) / body / 'graph.npz'
            info = read(graph.with_name('summary.json'))
            assert sha(graph) == info['graph_sha256'] == read(target / 'inputs.json')['sha256']['graph']
            table[arm][key]['counts'] = {k: info[k] for k in ('ports', 'mids', 'seams')}
        zero = PortGraph.load(graph_root(root, method, 0.) / body / 'graph.npz')
        pick = read(root / 'selection.json')[body]['best']
        choice = root / 'sweep' / body / method / pick['ext']
        with np.load(choice / pick['seam'] / 'audit.npz', allow_pickle=False) as audit:
            keep = audit['keep']
        with np.load(choice / 'seams.npz', allow_pickle=False) as certificate:
            penalty = -np.log(np.maximum(certificate['kappa_pi'][keep], 1e-3))
        for weight in (2., 5.):
            biased = PortGraph.load(graph_root(root, method, weight) / body / 'graph.npz')
            np.testing.assert_array_equal(biased.ports, zero.ports)
            for field in ('source', 'target', 'd_iqe', 'c_iqe', 'step_delta'):
                np.testing.assert_array_equal(biased.edges[field], zero.edges[field])
            seams = biased.edges[biased.seam_mask]
            assert np.isfinite(seams['weight']).all()
            np.testing.assert_allclose(seams['weight'], seams['d_iqe'] + weight * penalty)
    assert sum(r['successes'] for r in table['8095'].values()) == 409
    assert sum(r['successes'] for r in table['phase2'].values()) == 319
    assert sum(r['zero_path'] for r in table['phase2'].values()) == 64
    assert all(r['native'] == 0 for groups in table.values() for r in groups.values())
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'old', 'phase2', 'forensics', 'datasets'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    grid = Grid.from_source(MAZE_SOURCE)
    sweep = []
    for body in BODIES:
        xy = load_stitch_observations(args.datasets / f'{body}maze-giant-stitch-v0.npz', body)[0][:, :2].copy()
        for method, extension in product(METHODS, EXTENSIONS):
            sweep.append(audit_extension(args.root, body, method, extension, grid, xy))
        print(f'{body}: verified 60 configurations', flush=True)
    write(args.root / 'independent-sweep.json', sweep)
    if (args.root / 'selection.json').exists():
        selection = read(args.root / 'selection.json')
        table = audit_loop(args.root, args.old, args.phase2, args.forensics)
        write(args.root / 'independent-closed-loop.json', dict(selection=selection, results=table))
        print('verified 5 x 450 pairs with exact native parity and finite trajectories', flush=True)


if __name__ == '__main__':
    main()
