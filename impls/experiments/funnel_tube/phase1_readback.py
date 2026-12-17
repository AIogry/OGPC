"""Independently verify Phase 1c graph, ledger, cache, and scorecard artifacts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
from itertools import combinations
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace

import numpy as np

from impls.data.episodes import load_stitch_observations
from impls.experiments.metric_test.scoring import restore
from impls.experiments.navigation.iqe_port_eval import DEFAULT, _controller
from impls.experiments.trajectory_audit.preprocess_run import DEFAULT as P0_CONFIG
from impls.graphs.port_graph import PortGraph, prune_unused_mid_ports
from impls.graphs.port_graph_iqe import IQEPortMetric
from impls.runtime.artifacts import read, sha, write

from .bridge_completion import frame_distances
from .phase1_audit import graph_counts, packed_ports
from .phase1_run import ARMS, BODIES, METHODS


def verify_bridges(graph, ledger, backbones, spans, frames, metric, horizon):
    bridges = ledger['bridges']
    base = ledger['initial']['fragments']
    assert len(bridges) + base == len(backbones)
    assert len(bridges) <= ledger['cap'] == 300
    assert ledger['max_arc'] == 2.5 * horizon and ledger['tau_stretch'] == 2.
    if not bridges:
        return
    endpoints = graph.ports
    seams = {(tuple(endpoints[edge['source']]), tuple(endpoints[edge['target']]))
             for edge in graph.edges[graph.seam_mask]}
    pairs, anchors, batches = set(), [], []
    for i, row in enumerate(bridges, base):
        segment, a, b, f1, f2, u, v = (row[k] for k in ('segment', 'a', 'b', 'f1', 'f2', 'u', 'v'))
        assert row['fragment'] == i and (f1, f2) not in pairs and f1 != f2
        pairs.add((f1, f2))
        assert 0 <= f1 < base and 0 <= f2 < base
        start, stop = spans[segment]
        assert start <= a < b < stop
        np.testing.assert_array_equal(backbones[i], [segment, a, b + 1, 2])
        assert ((f1, u), (i, 0)) in seams and ((i, b - a), (f2, v)) in seams
        offset = graph.frame_offsets
        left = frames[[offset[f1] + u, offset[i + 1] - 1]]
        right = frames[[offset[i], offset[f2] + v]]
        l, r = np.maximum(*metric.paired(left, right))
        length = graph.arc[offset[i + 1] - 1]
        np.testing.assert_allclose([row['left'], row['right'], row['arc'], row['cost']],
                                   [l, r, length, l + r + length], rtol=1e-9, atol=1e-8)
        assert max(l, r) <= graph.eps_seam and length <= ledger['max_arc'] + 1e-8
        assert 0 <= row['self_pass'] <= b - a
        anchors.append((f1, f2, u, v))
        batches.append(row['batch'])
    cuts = np.r_[0, np.flatnonzero(np.diff(batches)) + 1, len(bridges)]
    assert len(cuts) == ledger['batches'] + 1
    for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
        batch = bridges[lo:hi]
        before = frame_distances(graph, np.asarray(anchors[lo:hi]), prefix=base + lo)
        after = frame_distances(graph, np.asarray(anchors[lo:hi]), prefix=base + hi)
        expected = [np.inf if row['prior_distance'] is None else row['prior_distance'] for row in batch]
        cost = [row['cost'] for row in batch]
        np.testing.assert_allclose(before, expected, atol=1e-8, rtol=1e-9)
        assert (before > 2. * np.maximum(cost, graph.eps_seam)).all()
        np.testing.assert_allclose(after, [row['repaired_distance'] for row in batch], atol=1e-8, rtol=1e-9)
        assert (after <= np.asarray(cost) + 1e-8).all()


def verify(output):
    results = {}
    for arm in ARMS:
        for body in BODIES:
            folder = output / arm / body
            if not (folder / 'completion.json').is_file():
                continue
            checks = read(folder / 'completion.json')
            for name, expected in checks.items():
                assert sha(folder / name) == expected, folder / name
            score = read(folder / 'evaluation.json')
            source = read(folder / 'inputs.json')
            ledger = read(folder / 'bridge_completion.json')
            for name, expected in source['phase1_feature_cache_sha256'].items():
                assert sha(folder / name) == expected
            assert sha(folder / 'graph.npz') == read(folder / 'summary.json')['graph_sha256']
            raw = PortGraph.load(folder / 'graph_raw.npz')
            working = PortGraph.load(folder / 'graph.npz')
            eps, horizon, radius, _ = BODIES[body]
            assert (source['thresholds']['epsilon'], source['thresholds']['horizon'],
                    source['thresholds']['radius']) == (eps, horizon, radius)
            assert working.eps_seam == raw.eps_seam == eps
            assert graph_counts(raw) == score['views']['raw']['counts']
            assert graph_counts(working) == score['views']['working']['counts']
            assert len(raw.fragments) == len(working.fragments) == score['tubes']
            with np.load(folder / 'seam_quality.npz', allow_pickle=False) as seams:
                keep = raw.edges[raw.seam_mask]['c_iqe'] <= eps
                np.testing.assert_array_equal(seams['symmetric_keep'], keep)
                assert keep.sum() == working.seam_mask.sum()
                rebuilt = prune_unused_mid_ports(raw, keep)
                for name in ('ports', 'arc', 'frame_offsets', 'train_rows'):
                    np.testing.assert_array_equal(getattr(rebuilt, name), getattr(working, name))
                for name in rebuilt.edges.dtype.names:
                    np.testing.assert_array_equal(rebuilt.edges[name], working.edges[name])
                supported = seams['neighbor_count'] > 0
                assert not supported[~keep].any()
                assert (seams['neighbor_count'] <= source['neighbor_budget']).all()
                top = seams['top_K_pi'][supported]
                assert ((top >= seams['mean_K_pi'][supported] - 1e-15) & (top <= 1)).all()
                if arm == 'iqeonly':
                    np.testing.assert_array_equal(top, np.ones(len(top)))
                stats = score['seam_quality']
                assert (stats['raw'], stats['symmetric'], stats['supported']) == (
                    len(keep), keep.sum(), supported.sum())
                for name in ('A_progress', 'top_K_pi'):
                    values = seams[name]
                    assert np.isfinite(values[supported]).all() and np.isnan(values[~supported]).all()
                    if supported.any():
                        np.testing.assert_allclose(list(stats[name].values()),
                                                   np.percentile(values[supported], [25, 50, 75, 90]))
                endpoints = packed_ports(raw)[raw.edges[raw.seam_mask]['source']]
                seam_sources = seams['source']
            with (np.load(folder / 'tubes.npz', allow_pickle=False) as tubes,
                  np.load(folder / 'geometry_audit.npz', allow_pickle=False) as audit):
                absorbed = np.flatnonzero(tubes['projections'] >= 0)
                np.testing.assert_array_equal(absorbed, audit['absorbed_rows'])
                assert len(absorbed) == score['quality']['absorbed']
                assert audit['absorption_wall'].sum() == score['quality']['cross_wall']['leaks']
                assert audit['raw_seam_wall'].sum() == score['views']['raw']['wall']['leaks']
                assert audit['raw_seam_wall'][keep].sum() == score['views']['working']['wall']['leaks']
                assert tubes['selected_pass'].sum() + sum(b['self_pass'] for b in ledger['bridges']) == score['quality']['self_pass']
                assert (tubes['projection_cost'][absorbed] <= source['thresholds']['radius'] + 1e-5).all()
                assert (tubes['absorbed_progress'][absorbed] > source['thresholds']['gamma'] - 1e-6).all()
                backbones = tubes['backbones']
                graph_backbones = tubes['graph_backbones']
                spans = tubes['spans']
                np.testing.assert_array_equal(backbones, graph_backbones[:len(backbones)])
                selected = np.concatenate([np.arange(lo, hi) for _, lo, hi, _ in graph_backbones])
                np.testing.assert_array_equal(tubes['source_rows'][selected], raw.train_rows)
                np.testing.assert_array_equal(selected[endpoints], seam_sources)
                bridge_rows = tubes['bridge_witness']
                bridge = bridge_rows >= 0
                np.testing.assert_array_equal(bridge, backbones[:, 3])
                assert np.all(bridge[1:] >= bridge[:-1])
                assert (score['stage_a'], score['stage_b1'], score['stage_b2']) == (
                    (~bridge).sum(), bridge.sum(), len(ledger['bridges']))
                assert ((bridge_rows[bridge] >= backbones[bridge, 1]) &
                        (bridge_rows[bridge] < backbones[bridge, 2])).all()
                witnesses = raw.frame_offsets[np.flatnonzero(bridge)] + bridge_rows[bridge] - backbones[bridge, 1]
                np.testing.assert_array_equal(audit['open_cell_overlap'], score['corridors']['cell_overlap'])
                bank = Path(source['historical_7997_queries'])
                assert sha(bank) == source['historical_7997_queries_sha256']
                random_pairs = read(bank)
                pair_keys = ('start_train_row', 'goal_train_row', 'xy_distance_m')
                for name in ('raw', 'working'):
                    view, mask = score['views'][name], audit[f'branch_{name}']
                    assert len(mask) == len(audit['branch_events']) == view['branch_count']
                    assert mask.sum() == view['branch_retained']
                    assert sum(row['reachable'] for row in view['tasks']) == view['tasks_reached']
                    assert sum(row['reachable'] for row in view['long_pairs']) == view['long_reached']
                    for before, after in zip(random_pairs, view['long_pairs'], strict=True):
                        assert all(before[key] == after[key] for key in pair_keys)
            with np.load(folder / 'iqe_feature_index.npz', allow_pickle=False) as cache:
                rows = cache['train_rows']
                required = np.r_[raw.train_rows, cache['pivot_train_rows']]
                np.testing.assert_array_equal(rows[np.searchsorted(rows, required)], required)
                feature_name = source.get('controller_cache', {}).get('construction_features', 'iqe_features.npy')
                cached = np.load(folder / feature_name, mmap_mode='r', allow_pickle=False)
                assert len(rows) == len(cached)
                frames = cached[np.searchsorted(rows, raw.train_rows)]
                pivots = cached[np.searchsorted(rows, cache['pivot_train_rows'])]
                with tempfile.TemporaryDirectory(prefix='funnel-readback-', dir=os.environ.get('SLURM_TMPDIR')) as scratch:
                    metric = IQEPortMetric(scratch, cache['alpha'], pivots)
                    offsets = raw.frame_offsets
                    span = metric.paired(frames[offsets[:-1]], frames[offsets[1:] - 1])[0]
                    base_span = span[:len(bridge)]
                    assert (base_span[~bridge] >= horizon).all()
                    assert ((base_span[bridge] >= eps) & (base_span[bridge] < horizon)).all()
                    for tube_id, frame in zip(np.flatnonzero(bridge), witnesses, strict=True):
                        if offsets[tube_id]:
                            distances = metric.query_costs(frames[frame], frames[:offsets[tube_id]])
                            assert np.maximum(*distances).min() > radius
                    verify_bridges(working, ledger, graph_backbones, spans, frames, metric, horizon)
            results[f'{arm}/{body}'] = dict(verified=True, tubes=score['tubes'], raw=graph_counts(raw),
                                             working=graph_counts(working), stage_b_witnesses=int(bridge.sum()),
                                             stage_b2_witnesses=len(ledger['bridges']),
                                             evaluation_sha256=checks['evaluation.json'])
    return results


def refresh_controller_cache(output, datasets, training, aqm_networks, arm, body):
    """Materialize the controller's 24-row encoder cache and retain graph-build features."""
    folder = output / arm / body
    source = read(folder / 'inputs.json')
    completion = read(folder / 'completion.json')
    graph_path = folder / 'graph.npz'
    assert sha(graph_path) == completion['graph.npz']
    graph = PortGraph.load(graph_path)
    archive = datasets / f'{body}maze-giant-stitch-v0.npz'
    checkpoint = training / body / 'metric/iqe-1000000.msgpack'
    for key, path in (('archive', archive), ('checkpoint', checkpoint), ('official_aqm', aqm_networks)):
        assert sha(path) == source['sha256'][key]
    observations = load_stitch_observations(archive, body)[0]
    frame_rows = graph.train_rows
    witness_rows = frame_rows[np.linspace(0, len(frame_rows) - 1, 24, dtype=int)]
    encode, encoder = restore(checkpoint, aqm_networks, read(P0_CONFIG)['checkpoint'], observations[frame_rows])
    witness_features, witness_alpha = encode(observations[witness_rows])
    witness_features = np.asarray(witness_features)
    with np.load(folder / 'iqe_feature_index.npz', allow_pickle=False) as index:
        train_rows, alpha = index['train_rows'], index['alpha']
    np.testing.assert_array_equal(witness_alpha, alpha)
    witnesses = np.searchsorted(train_rows, witness_rows)
    np.testing.assert_array_equal(train_rows[witnesses], witness_rows)

    runtime = folder / 'iqe_features.npy'
    archived = folder / 'iqe_features_construction.npy'
    hashes = source['phase1_feature_cache_sha256']
    prior_path = archived if archived.exists() else runtime
    prior_hash = hashes.get(archived.name, hashes[runtime.name])
    assert sha(prior_path) == prior_hash
    old = np.load(prior_path, mmap_mode='r', allow_pickle=False)
    bad_before = int((~np.isclose(witness_features, old[witnesses], rtol=1e-4, atol=1e-4)).sum())

    pending = runtime.with_suffix('.controller.tmp.npy')
    new = np.lib.format.open_memmap(pending, mode='w+', dtype=old.dtype, shape=old.shape)
    batch_size = len(witness_rows)
    rows_changed = 0
    max_delta = 0.
    for first in range(0, len(train_rows), batch_size):
        last = min(first + batch_size, len(train_rows))
        batch = observations[train_rows[first:last]]
        encoded, actual_alpha = encode(np.pad(batch, ((0, batch_size - len(batch)), (0, 0))))
        np.testing.assert_array_equal(actual_alpha, alpha)
        next_features = np.asarray(encoded)[:len(batch)]
        assert np.isfinite(next_features).all()
        rows_changed += int(np.any(next_features != old[first:last], axis=(1, 2)).sum())
        max_delta = max(max_delta, float(np.max(np.abs(next_features - old[first:last]))))
        new[first:last] = next_features
    np.testing.assert_allclose(witness_features, new[witnesses], rtol=1e-4, atol=1e-4)
    new.flush()
    del new, old
    if not archived.exists():
        archive_pending = archived.with_suffix('.tmp.npy')
        shutil.copyfile(runtime, archive_pending)
        assert sha(archive_pending) == prior_hash
        archive_pending.replace(archived)
    pending.replace(runtime)
    hashes.update({archived.name: prior_hash, runtime.name: sha(runtime)})
    source['controller_cache'] = dict(construction_features=archived.name, runtime_features=runtime.name,
                                      encoder=encoder, batch_size=batch_size, job=os.environ.get('SLURM_JOB_ID'),
                                      witness_elements_over_tolerance_before=bad_before,
                                      refreshed_rows=len(train_rows), changed_rows=rows_changed, max_abs_delta=max_delta)
    write(folder / 'inputs.json', source)
    completion['inputs.json'] = sha(folder / 'inputs.json')
    write(folder / 'completion.json', completion)
    print(f'Controller cache refreshed for {arm}/{body}: {len(train_rows)} rows, {bad_before} prior witness violations',
          flush=True)


def controller_readback(output, datasets, training, aqm_networks):
    settings = read(DEFAULT)['bodies']

    def verify_arm(arm):
        verified = []
        for body in BODIES:
            args = SimpleNamespace(body=body, graphs=output / arm, datasets=datasets,
                                   aqm_networks=aqm_networks, training=training, workers=4)
            config = {k: settings[body][k] for k in ('beta', 'eps_seam', 'lookahead_iqe', 'replan_interval')}
            config['graph'] = f'{body}/graph.npz'
            with tempfile.TemporaryDirectory(prefix='funnel-controller-', dir=os.environ.get('SLURM_TMPDIR')) as scratch:
                controller = _controller(args, config, scratch, output / 'phase2-controller-check' / arm / body)
                counts = graph_counts(controller.query.graph)
                assert counts == read(output / arm / body / 'evaluation.json')['views']['working']['counts']
                verified.append(dict(arm=arm, body=body, **counts))
                del controller
            gc.collect()
        return verified

    with ThreadPoolExecutor(max_workers=len(METHODS)) as executor:
        results = [result for group in executor.map(verify_arm, METHODS) for result in group]
    write(output / 'phase2_controller_readback.json', dict(verified=len(results), graphs=results))


def cross_policy(output):
    scores = {}
    for body in BODIES:
        overlap = {arm: np.array(read(output / arm / body / 'evaluation.json')['corridors']['cell_overlap'])
                   for arm in METHODS}
        scores[body] = {f'{a}/{b}': float(np.minimum(overlap[a], overlap[b]).sum() /
                                        np.maximum(overlap[a], overlap[b]).sum())
                        for a, b in combinations(METHODS, 2)}
    write(output / 'cross_policy_jaccard.json', scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--allow-incomplete', action='store_true')
    parser.add_argument('--controller-inputs', nargs=3, metavar=('DATASETS', 'ROLLOUTS', 'AQM_NETWORKS'), type=Path)
    parser.add_argument('--refresh-controller-cache', nargs=2, metavar=('ARM', 'BODY'))
    args = parser.parse_args()
    if args.refresh_controller_cache:
        arm, body = args.refresh_controller_cache
        if args.controller_inputs is None or arm not in METHODS or body not in BODIES:
            parser.error('Cache refresh requires controller inputs and a valid Policy arm/body')
        refresh_controller_cache(args.output, *args.controller_inputs, arm, body)
    results = verify(args.output)
    write(args.output / 'independent_readback.json', dict(verified_runs=len(results), runs=results))
    print(f'Independent readback verified {len(results)}/{len(ARMS) * len(BODIES)} runs.')
    if not args.allow_incomplete and len(results) != len(ARMS) * len(BODIES):
        raise SystemExit(1)
    if len(results) == len(ARMS) * len(BODIES):
        cross_policy(args.output)
    if args.controller_inputs:
        controller_readback(args.output, *args.controller_inputs)


if __name__ == '__main__':
    main()

