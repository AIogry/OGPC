"""Re-verify Phase 0b Operator A v2 on signed and extended rollout labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import combinations, product
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.stats import spearmanr

from impls.data.episodes import load_stitch_observations
from impls.evaluation.local_metric.report import first_hit
from impls.experiments.metric_test.scoring import restore
from impls.experiments.trajectory_audit.preprocess_audit import HIGH
from impls.experiments.trajectory_audit.preprocess_run import MAZE_SOURCE
from impls.graphs.port_graph_iqe import IQEPortMetric
from impls.graphs.trajectory_audit.geometry import Grid
from impls.runtime.artifacts import read, sha, status, write
from impls.runtime.sources import local_teacher_source

from .humanoid_rollout_1024 import HORIZON, METHODS, PREFIX
from .lyapunov import (PivotRadius, action_residual, auroc, decision, empirical, lookahead,
                       strict_wall_recall, subsumption, top_mask)
from .topology import BUCKETS, audit_pairs


SCALES = {'point': (4., 8., 15.), 'ant': (8., 16., 20.), 'humanoid': (16., 32., 45.)}
EPS_SAFE = {'point': 4., 'ant': 8., 'humanoid': 12.}
BANDWIDTHS = ('p50', 'p75')
K_THRESHOLDS = {'p10': .10, 'p25': .25}
FUSE_FACTORS = (2., 2.5)
SCORES = ('baseline', 'A_progress', 'mean_K_pi', 'A_v2')
QUANTILES = (.25, .50, .75, .90)
SEED = 20261216
BATCH = 2048


def quantiles(values):
    return (dict(zip(('p25', 'p50', 'p75', 'p90'), np.quantile(values, QUANTILES)))
            if len(values) else {})


def batches(values, size):
    for first in range(0, len(values), size):
        yield values[first:first + size]


def checked(path, expected):
    digest = sha(path)
    if digest != expected:
        raise ValueError(f'Input hash changed: {path}')
    return digest


def episode_sample(records, rng, calibration_count, audit_count):
    episodes, first, last, _ = records.T
    eligible = np.unique(episodes[last - first + 1 >= 40])
    chosen = rng.permutation(eligible)
    if len(chosen) <= calibration_count:
        raise ValueError(f'Only {len(chosen)} eligible HQ episodes')
    calibration = chosen[:calibration_count]
    audit = chosen[calibration_count:calibration_count + audit_count]
    # Keep the reference distribution disjoint from the calibration and audit episodes.
    reference = ~np.isin(episodes, np.r_[calibration, audit])
    return np.isin(episodes, calibration), np.isin(episodes, audit), reference, len(eligible)


def load_hq(args, body, request, rng):
    folder = args.hq / body
    path = args.datasets / f'{body}maze-giant-stitch-v0.npz'
    if read(folder / 'verification.json')['status'] != 'passed':
        raise ValueError(f'HQ ledger verification did not pass: {body}')
    expected = read(folder / 'input.json')['sha256']
    if expected != request['data']['train']:
        raise ValueError('HQ and rollout training archives differ')
    checked(path, expected)
    obs, starts, ends = load_stitch_observations(path, body)
    with np.load(path, allow_pickle=False) as original:
        actions = original['actions']
    # Geometry is recorded in a separate array used exclusively by audit_pairs.
    xy = obs[:, :2].copy()
    ledger = folder / 'iqe_segments.npz'
    with np.load(ledger, allow_pickle=False) as data:
        np.testing.assert_array_equal(data['episode_starts'], starts)
        np.testing.assert_array_equal(data['episode_ends'], ends)
        records = data['records']
    records = records[records[:, 3] == HIGH]
    episode, first, last, _ = records.T
    if (np.any(first < starts[episode]) or np.any(last > ends[episode])
            or np.any(last <= first) or np.any(first[1:] < last[:-1])):
        raise ValueError('Invalid inclusive HQ ledger ranges')
    cal, audit, ref, eligible = episode_sample(records, rng, args.calibration_episodes, args.audit_episodes)
    raw_rows = np.concatenate([np.arange(a, b + 1) for a, b in zip(first, last, strict=True)])
    limits = np.r_[0, np.cumsum(last - first + 1)]
    spans = np.column_stack((limits[:-1], limits[1:]))
    # 'training_states' and 'behavior' retain original row identity.
    training_states, behavior = obs[raw_rows], actions[raw_rows]
    return (training_states, behavior, xy[raw_rows], raw_rows, spans, episode, cal, audit, ref,
            dict(train_path=path, train_sha256=expected, hq_ledger=ledger, hq_sha256=sha(ledger),
                 long_eligible_episodes=eligible, hq_spans=len(spans), hq_frames=len(raw_rows),
                 hq_transitions=len(raw_rows) - len(spans),
                 calibration_episodes=len(np.unique(episode[cal])), audit_episodes=len(np.unique(episode[audit])),
                 reference_episodes=len(np.unique(episode[ref]))))


def load_bank(args, body, folder, request):
    val = args.datasets / f'{body}maze-giant-stitch-v0-val.npz'
    sha_val = checked(val, request['data']['validation'])
    val_states, _, _ = load_stitch_observations(val, body)
    bank_file = folder / 'queries.json'
    bank = read(bank_file)
    if len(bank) != 800 or [r['query'] for r in bank] != list(range(800)) or request['smoke']:
        raise ValueError('Expected the formal 800-row rollout bank')
    starts = val_states[[r['anchor'] for r in bank]]
    goals = val_states[[r['target'] for r in bank]]
    labels = {}
    identity = dict(validation=val, validation_sha256=sha_val, bank=bank_file,
                    bank_sha256=sha(bank_file), policies={})
    radii = request['config']['radii_m']
    budget = request['config']['rollout_steps']
    for method in METHODS:
        directory = folder / method
        receipt = read(directory / 'completion.json')
        expected_files = {'queries.json', 'comparison.json', 'trajectories.npz', 'trajectories.json'}
        if set(receipt) != expected_files:
            raise ValueError(f'Unexpected rollout receipt {directory}')
        for name, digest in receipt.items():
            checked(directory / name, digest)
        rows, meta = read(directory / 'queries.json'), read(directory / 'trajectories.json')
        with np.load(directory / 'trajectories.npz', allow_pickle=False) as traces:
            trace_obs, offsets, errors = traces['observations'], traces['offsets'], traces['errors']
        np.testing.assert_allclose(trace_obs[offsets[:-1]], starts, rtol=2.e-4, atol=2.e-4)
        if offsets[-1] != len(errors) or not np.isfinite(errors).all():
            raise ValueError(f'Invalid trace errors: {directory}')
        flags = {f'{radius:g}': [] for radius in radii}
        flags['native'] = []
        for expected, row, trace, lo, hi in zip(bank, rows, meta, offsets[:-1], offsets[1:], strict=True):
            steps = hi - lo - 1
            invalid = (any(row[k] != v for k, v in expected.items())
                       or row['query'] != trace['query'] or row['stop'] != trace['stop']
                       or row['observed_steps'] != steps or not 0 <= steps <= budget
                       or (row['stop'] == 'budget' and steps != budget))
            if invalid:
                raise ValueError(f'Rollout alignment or budget mismatch: {directory}, query {row["query"]}')
            for radius in radii:
                key = f'{radius:g}'
                hit = first_hit(errors[lo:hi], radius, budget)
                if row['hits'][key] != hit:
                    raise ValueError(f'Recomputed radius first-hit differs: {directory}, query {row["query"]}')
                flags[key].append(hit is not None)
            if any(not 1 <= hit <= steps for hit in trace['native_hits']):
                raise ValueError(f'Native event outside observed trace: {directory}')
            flags['native'].append(bool(trace['native_hits']))
        actor = request['actors'][method]
        if (actor['seed'], actor['updates'], actor['method'], actor['env']) != (
                0, 1_000_000, method, f'{body}maze-giant-stitch-v0'):
            raise ValueError(f'Policy must be the exact 5388 actor: {actor}')
        checked(Path(actor['artifacts']) / 'flags.json', actor['flags_sha256'])
        identity['policies'][method] = dict(checkpoint=actor['checkpoint'], sha256=actor['checkpoint_sha256'],
                                            source_signature=actor['source_signature'], rollout_files=receipt,
                                            early_stops=sum(row['observed_steps'] < budget for row in rows),
                                            initial_max_abs=float(np.max(np.abs(trace_obs[offsets[:-1]] - starts))))
        labels[method] = {f'{key}_5388': np.asarray(value, bool) for key, value in flags.items()}
        if body == 'humanoid':
            extended = args.humanoid_rollouts / method
            receipt = read(extended / 'completion.json')
            for name in ('arrivals.json', 'errors.npz', 'inputs.json'):
                checked(extended / name, receipt[name])
            info = read(extended / 'inputs.json')
            if (info['bank_sha256'] != identity['bank_sha256'] or info['validation_sha256'] != sha_val
                    or info['actor'] != actor or info['method'] != method
                    or (info['prefix'], info['horizon']) != (PREFIX, HORIZON)):
                raise ValueError(f'Extended rollout input identity differs: {method}')
            arrivals = read(extended / 'arrivals.json')
            with np.load(extended / 'errors.npz', allow_pickle=False) as traces:
                errors, offsets = traces['errors'], traces['offsets']
            if offsets[0] != 0 or offsets[-1] != len(errors) or not np.isfinite(errors).all():
                raise ValueError(f'Invalid extended trace errors: {method}')
            for old, row, lo, hi in zip(rows, arrivals, offsets[:-1], offsets[1:], strict=True):
                if (any(row[k] != old[k] for k in bank[0]) or row['observed_steps'] != hi - lo - 1
                        or not 0 <= row['observed_steps'] <= HORIZON):
                    raise ValueError(f'Extended rollout row mismatch: {method}, query {old["query"]}')
                for radius in radii:
                    key = f'{radius:g}'
                    hit = first_hit(errors[lo:hi], radius, HORIZON)
                    if (row[f'steps_{key}m'] != hit or row[f'reached_{key}m_at_1024'] != (hit is not None)
                            or row[f'steps_{key}m_5388'] != old['hits'][key]):
                        raise ValueError(f'Extended rollout first-hit mismatch: {method}, query {old["query"]}')
            labels[method].update({f'{radius:g}_1024': np.asarray(
                [r[f'reached_{radius:g}m_at_1024'] for r in arrivals], bool) for radius in radii})
            identity['policies'][method]['extended_rollout_files'] = receipt
    return starts, goals, bank, labels, identity


def load_metric(args, body, scratch, observations, raw_rows, hq_identity):
    graph = args.graph / body
    identity = read(graph / 'inputs.json')
    checkpoint = args.rollouts / body / 'metric/iqe-1000000.msgpack'
    configuration = read(args.hq / body / 'request.json')['configuration']['checkpoint']
    if (identity['sha256']['archive'] != hq_identity['train_sha256']
            or identity['sha256']['checkpoint'] != checked(checkpoint, read(checkpoint.with_suffix('.json'))['sha256'])
            or identity['sha256']['official_aqm'] != checked(args.aqm_networks, configuration['aqm_network_sha256'])):
        raise ValueError('Graph cache cannot be associated with the Phase 0 IQE checkpoint')
    encode, identity_metric = restore(checkpoint, args.aqm_networks, configuration, observations)
    idx_file = graph / 'iqe_feature_index.npz'
    data_file = graph / 'iqe_features.npy'
    with np.load(idx_file, allow_pickle=False) as index:
        cached_rows, alpha, pivot_rows = (index[key] for key in ('train_rows', 'alpha', 'pivot_train_rows'))
    cached = np.load(data_file, mmap_mode='r', allow_pickle=False)
    if len(cached) != len(cached_rows) or (np.diff(cached_rows) <= 0).any():
        raise ValueError('Malformed graph IQE cache index')
    # Adjacent HQ spans can share an inclusive endpoint.
    positions = np.minimum(np.searchsorted(cached_rows, raw_rows), len(cached_rows) - 1)
    common = np.flatnonzero(cached_rows[positions] == raw_rows)
    cache_ids = positions[common]
    witness = np.linspace(0, len(common) - 1, 48, dtype=int)
    features, witness_alpha = encode(observations[common[witness]])
    np.testing.assert_allclose(features, cached[cache_ids[witness]], rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(witness_alpha, alpha)
    pivots = np.searchsorted(cached_rows, pivot_rows)
    np.testing.assert_array_equal(cached_rows[pivots], pivot_rows)
    metric = IQEPortMetric(scratch, alpha, cached[pivots], workers=args.workers)
    precomputed = np.empty((len(observations), *cached.shape[1:]), dtype=np.float32)
    for ix in batches(np.arange(len(common)), BATCH * 4):
        precomputed[common[ix]] = cached[cache_ids[ix]]
    missing = np.flatnonzero(cached_rows[positions] != raw_rows)

    def encode_rows(rows):
        result = []
        for chunk in batches(rows, BATCH):
            padding = ((0, BATCH - len(chunk)), (0, 0))
            part, actual_alpha = encode(np.pad(chunk, padding))
            np.testing.assert_array_equal(actual_alpha, alpha)
            result.append(np.asarray(part)[:len(chunk)])
        return np.concatenate(result)

    for chunk in batches(missing, BATCH * 4):
        precomputed[chunk] = encode_rows(observations[chunk])
    if not np.isfinite(precomputed).all():
        raise ValueError('Nonfinite encoded HQ features')
    return metric, precomputed, encode_rows, dict(identity_metric, cache_index=idx_file,
                                                   cache_index_sha256=sha(idx_file), cache_features=data_file,
                                                   cache_rows_reused=len(common), rows_encoded=len(missing),
                                                   pivot_rows=pivot_rows, alpha=alpha, cache_parity_pairs=len(witness))


def geometry_and_arcs(args, body, metric, features, xy, spans, episodes, audit, rng):
    scales = SCALES[body]
    targets = {scale: np.full(len(features), -1, np.int64) for scale in scales}
    clamp = {scale: np.full(sum(b - a for a, b in spans[audit]), -1, np.int64) for scale in scales}
    audit_ids, audit_spans = [], []
    offset = 0
    for (lo, hi), is_audit in zip(spans, audit, strict=True):
        f = features[lo:hi]
        step, _ = metric.paired(f[:-1], f[1:])
        arc = np.r_[0., step.cumsum()]
        for scale in scales:
            aim = lookahead(arc, scale)
            targets[scale][lo:hi] = np.where(aim >= 0, aim + lo, -1)
            if is_audit:
                clamp[scale][offset:offset + len(f)] = lookahead(arc, scale, clamp=True) + offset
        if is_audit:
            audit_ids.append(np.arange(lo, hi))
            audit_spans.append((offset, offset + len(f)))
            offset += len(f)
    ids = np.concatenate(audit_ids)
    grid = Grid.from_source(MAZE_SOURCE)
    witnesses, proposals, inspected = audit_pairs(grid, metric, features[ids], xy[ids], audit_spans,
                                                   episodes[audit], clamp, rng, args.bucket_count)
    audit_rows = {}
    for scale, buckets in witnesses.items():
        audit_rows[scale] = [(w.bucket, int(ids[w.query]), int(episodes[audit][w.backbone]),
                              int(ids[w.projection]), int(ids[w.goal]), w.projection_cost)
                             for bucket in BUCKETS for w in buckets[bucket]]
    return targets, audit_rows, dict(proposals=proposals, counts=inspected, map_sha256=sha(MAZE_SOURCE))


def pivot_index(metric, features, rows, executor):
    projection = np.empty((len(rows), 2 * len(metric.pivots)), dtype=np.float64)

    def fill(lo):
        ix = rows[lo:lo + 4096]
        metric.native.port_project(features[ix], len(ix), metric.pivots, len(metric.pivots),
                                   metric.width, metric.alpha, projection[lo:lo + len(ix)])

    list(executor.map(fill, range(0, len(rows), 4096)))
    return PivotRadius(metric, features, rows, projection)


def signed_rank_summary(diff, region):
    """Exact 2^R whole-region sign flips of the query-weighted win margin."""
    diff = np.asarray(diff)
    n = len(diff)
    if not n:
        return dict(n=0, wins=0, ties=0, losses=0, win_credit=None, region_p=None, regions=0)
    signs = np.sign(diff)
    unique = np.unique(region)
    totals = np.asarray([signs[region == i].sum() for i in unique])
    null = np.asarray(list(product((-1, 1), repeat=len(unique)))) @ totals
    w, t, l = (int((signs == value).sum()) for value in (1, 0, -1))
    return dict(n=n, wins=w, ties=t, losses=l, win_credit=(w + .5 * t) / n,
                region_p=float(np.mean(null >= totals.sum())), regions=len(unique))


def score_pairs(metric, features, observations, behavior, source_goals, neighbors, actor,
                bandwidths, executor):
    """For each state/target pair, score every exact radius neighbor in bounded batches."""
    result = {key: np.full((len(source_goals), 4), (np.nan, 0., 0., 0.)) for key in bandwidths}
    for base in range(0, len(source_goals), 24):
        group = source_goals[base:base + 24]
        supports = [neighbors[int(source)] for source, _ in group]
        sizes = np.array([len(s) for s in supports])
        if not sizes.sum():
            continue
        indices = np.concatenate(supports)
        goals = np.repeat(group[:, 1], sizes)
        means = batched_mean(actor, observations[indices], observations[goals])
        residual = action_residual(means, behavior[indices])

        def progress(i):
            ix, goal = supports[i], group[i, 1]
            if not len(ix):
                return np.empty(0)
            current = metric.query_costs(features[goal], features[ix])[1]
            following = metric.query_costs(features[goal], features[ix + 1])[1]
            return current - following

        end = np.cumsum(sizes)
        local = zip(np.r_[0, end[:-1]], end, executor.map(progress, range(len(group))), strict=True)
        for i, (lo, hi, prog) in enumerate(local):
            for key, bandwidth in bandwidths.items():
                candidate = empirical(prog, residual[lo:hi], bandwidth)
                result[key][base + i] = (candidate.progress, candidate.mean_K_pi,
                                         candidate.top_K_pi, candidate.neighbors)
    return result


def batched_mean(actor, observations, goals):
    pieces = []
    for left, right in zip(batches(observations, BATCH), batches(goals, BATCH), strict=True):
        padding = ((0, BATCH - len(left)), (0, 0))
        pieces.append(np.asarray(actor(np.pad(left, padding), np.pad(right, padding)))[:len(left)])
    result = np.concatenate(pieces)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite frozen actor means')
    return result


def raw_actor(policy):
    def mean(states, goals):
        distribution = policy.agent.network.select('actor')(states, goals)
        return policy.jnp.clip(distribution.mode(), -1., 1.)
    return policy.jax.jit(mean)


def classify(raw, gamma, minimum):
    progress, mean_K_pi, _, neighbors = raw.T
    valid = (neighbors >= 1) & np.isfinite(progress)
    composite, keep = decision(progress, mean_K_pi, neighbors, gamma, minimum)
    scores = dict(A_progress=np.where(valid, progress, -np.inf), mean_K_pi=mean_K_pi, A_v2=composite)
    accepted = dict(A_progress=valid & (progress > gamma),
                    mean_K_pi=(neighbors >= 1) & (mean_K_pi >= minimum), A_v2=keep)
    return scores, accepted


def bin_stats(labels, scores, accepted):
    n = int(accepted.sum())
    hits = int(labels[accepted].sum())
    return dict(auroc=auroc(labels, scores), accepted=n, accepted_hits=hits,
                precision=hits / n if n else None, total=len(labels), successes=int(labels.sum()))


def audit_stats(rows, scores, accepted, epsilon, *, flow_eligible=None):
    labels = np.array([row[0] for row in rows])
    wall = labels == BUCKETS[1]
    parallel = labels == BUCKETS[0]
    distances = np.array([row[-1] for row in rows])
    if flow_eligible is None:
        flow_eligible = np.ones(len(rows), bool)
    result = {}
    for r in FUSE_FACTORS:
        fuse = distances <= r * epsilon
        all_scores = np.where(fuse, scores, -np.inf)
        kept = accepted & fuse
        hit, n, cutoff = strict_wall_recall(parallel, wall, scores, fuse & flow_eligible & np.isfinite(scores))
        tightened, _, _ = strict_wall_recall(parallel, wall, scores, kept & np.isfinite(scores))
        marginal = {}
        for name in (*BUCKETS[1:], 'combined'):
            subset = parallel | (labels == name) if name != 'combined' else np.ones(len(rows), bool)
            marginal[name] = dict(raw=auroc(parallel[subset], scores[subset]),
                                  fused=auroc(parallel[subset], all_scores[subset]))
        result[r] = dict(separation=marginal, parallel_recalled_zero_wall=hit, parallel_total=n,
                         wall_total=int(wall.sum()), wall_false_accepted=int((kept & wall).sum()),
                         parallel_accepted=int((kept & parallel).sum()), wall_fused=int((fuse & wall).sum()),
                         wall_fuse_rejected=int((~fuse & wall).sum()),
                         parallel_fused=int((fuse & parallel).sum()), zero_wall_cutoff=cutoff,
                         parallel_recalled_zero_wall_tightened=tightened)
    return result




def run_policy(args, method, policy, metric, observations, features, behavior, targets, cal_ids, neighbors,
               bank_pairs, bank, labels, audit_rows, output, executor, epsilon, policy_record):
    actor = raw_actor(policy)
    parity_rows = cal_ids[:32]
    parity_states = observations[parity_rows]
    parity_goals = np.roll(parity_states, 1, axis=0)
    native = policy.actions(parity_states, parity_goals, np.zeros((len(parity_rows), 2), np.uint32))
    predicted = np.asarray(actor(parity_states, parity_goals))
    np.testing.assert_allclose(predicted, native, atol=1e-5, rtol=1e-5)
    policy.env.close()
    begin = time.monotonic()
    rng = np.random.default_rng(SEED)
    panel_order = rng.permutation(cal_ids)
    baseline = -metric.paired(features[bank_pairs[:, 0]], features[bank_pairs[:, 1]])[0]
    ledger = {'query': np.array([row['query'] for row in bank]),
              'region': np.array([row['region'] for row in bank])}
    ledger.update({f'label_{name}': values for name, values in labels.items()})
    ledger['baseline'] = baseline
    calibration, rollouts, topology, audit_ledger = {}, {}, {}, {}
    for scale, target in targets.items():
        valid = cal_ids[target[cal_ids] >= 0]
        goals = target[valid]
        if not len(valid):
            raise ValueError(f'No valid calibration lookaheads for {scale}')
        means = batched_mean(actor, observations[valid], observations[goals])
        residual = action_residual(means, behavior[valid])
        progress = np.concatenate([
            metric.paired(features[ix], features[target[ix]])[0] -
            metric.paired(features[ix + 1], features[target[ix]])[0] for ix in batches(valid, BATCH)])
        mean_step = float(progress.mean())
        gamma = .3 * mean_step
        residual_quantiles = quantiles(residual)
        if residual_quantiles['p50'] <= 0:
            raise ValueError('Degenerate action-residual calibration median')
        panel = panel_order[target[panel_order] >= 0][:args.calibration_queries]
        calibration[scale] = dict(valid_frames=len(valid), mean_step_progress=mean_step,
                                  gamma=gamma, residual=residual_quantiles, alignment={})
        rows = audit_rows[scale]
        if not rows:
            raise ValueError(f'Empty topology audit at H={scale}')
        pairs = np.array([(row[1], row[4]) for row in rows], dtype=np.int64)
        query, goal = pairs.T
        self_prog = (metric.paired(features[query], features[goal])[0]
                     - metric.paired(features[query + 1], features[goal])[0])
        self_keep = self_prog > gamma
        audit_ledger[f'{scale:g}_self_prog'] = self_prog
        audit_ledger[f'{scale:g}_self_accepted'] = self_keep
        bandwidths = {key: residual_quantiles[key] for key in BANDWIDTHS}
        hq_raw = score_pairs(metric, features, observations, behavior,
                             np.column_stack((panel, target[panel])), neighbors, actor, bandwidths, executor)
        raw = score_pairs(metric, features, observations, behavior, bank_pairs, neighbors, actor,
                          bandwidths, executor)
        audit_raw = score_pairs(metric, features, observations, behavior, pairs, neighbors, actor,
                                bandwidths, executor)
        rollouts[scale], topology[scale] = {}, {}
        for bandwidth in BANDWIDTHS:
            hq_progress, hq_alignment, hq_top, hq_neighbors = hq_raw[bandwidth].T
            supported = hq_neighbors >= 1
            if not supported.any():
                raise ValueError(f'No reference support at H={scale:g}, bandwidth={bandwidth}')
            k_min = {key: float(np.quantile(hq_alignment[supported], q))
                     for key, q in K_THRESHOLDS.items()}
            if min(k_min.values()) <= 0:
                raise ValueError('Degenerate kernel alignment threshold')
            calibration[scale]['alignment'][bandwidth] = dict(
                panel_size=len(panel), supported=int(supported.sum()), k_min=k_min,
                mean_quantiles=quantiles(hq_alignment[supported]), top_quantiles=quantiles(hq_top[supported]),
                positive_drift=int((hq_progress[supported] > gamma).sum()))
            label = f'{scale:g}_{bandwidth}'
            ledger[f'{label}_operator'] = raw[bandwidth]
            audit_ledger[f'{label}_operator'] = audit_raw[bandwidth]
            for threshold, minimum in k_min.items():
                score, keep = classify(raw[bandwidth], gamma, minimum)
                switch, switch_keep = classify(audit_raw[bandwidth], gamma, minimum)
                switch_score, switch_keep = switch['A_v2'], switch_keep['A_v2']
                tube_score, tube_keep = subsumption(switch_score, switch_keep, self_prog, gamma)
                label = f'{scale:g}_{bandwidth}_{threshold}'
                for name in score:
                    ledger[f'{label}_{name}'] = score[name]
                    ledger[f'{label}_{name}_accepted'] = keep[name]
                for name, value, mask in (('switch', switch_score, switch_keep),
                                          ('subsumption', tube_score, tube_keep)):
                    audit_ledger[f'{label}_{name}'] = value
                    audit_ledger[f'{label}_{name}_accepted'] = mask
                arm = f'{bandwidth}_{threshold}'
                baseline_keep = top_mask(baseline, int(keep['A_v2'].sum()))
                rollouts[scale][arm] = {
                    radius: {
                        **{name: bin_stats(binary, score[name], keep[name]) for name in score},
                        'baseline': bin_stats(binary, baseline, baseline_keep),
                        'baseline_at_operator_count': {
                            name: bin_stats(binary, baseline, top_mask(baseline, int(mask.sum())))
                            for name, mask in keep.items()},
                    } for radius, binary in labels.items()
                }
                topology[scale][arm] = dict(
                    switch=audit_stats(rows, switch_score, switch_keep, epsilon),
                    subsumption=audit_stats(rows, tube_score, tube_keep, epsilon, flow_eligible=self_keep))
        print(f'{method} finished H={scale:g} after {time.monotonic() - begin:.1f}s', flush=True)
    save_npz(output / f'{method}_rollout.npz', ledger)
    save_npz(output / f'{method}_topology.npz', audit_ledger)
    outcome = dict(calibration=calibration, rollout=rollouts, topology=topology, policy=policy_record,
                   operator_columns=['progress', 'mean_K_pi', 'top_K_pi', 'neighbor_count'],
                   mean_parity_max_abs=float(np.max(np.abs(native - predicted))))
    write(output / f'{method}.json', outcome)
    return ledger


def save_npz(path, fields):
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **fields)
    temporary.replace(path)


def cross_policy(ledgers, scales):
    result = {}
    region = ledgers[METHODS[0]]['region']
    for left, right in combinations(METHODS, 2):
        a, b = ledgers[left], ledgers[right]
        np.testing.assert_array_equal(a['query'], b['query'])
        np.testing.assert_array_equal(a['baseline'], b['baseline'])
        out = result[f'{left}/{right}'] = {}
        for key in sorted(name for name in a if name.startswith('label_')):
            disagreements = a[key] != b[key]
            policy = a[key][disagreements]
            comparisons = out[key.removeprefix('label_')] = {}
            for scale, bw, threshold in product(scales, BANDWIDTHS, K_THRESHOLDS):
                prefix = f'{scale:g}_{bw}_{threshold}'
                arms = comparisons[prefix] = {}
                for name in SCORES:
                    col = name if name == 'baseline' else f'{prefix}_{name}'
                    x, y = a[col][disagreements], b[col][disagreements]
                    winner, loser = np.where(policy, x, y), np.where(policy, y, x)
                    signs = (winner > loser).astype(np.int8) - (winner < loser).astype(np.int8)
                    arms[name] = dict(signed_rank_summary(signs, region[disagreements]),
                                      left_success=int(policy.sum()), right_success=int((~policy).sum()))
    return result


def load_policy(record):
    from impls.agents.frozen import Policy
    return Policy(record, platform='cpu')


def run(args, body, output):
    start = time.monotonic()
    rng = np.random.default_rng(SEED)
    scales = SCALES[body]
    epsilon = EPS_SAFE[body]
    output.mkdir(parents=True, exist_ok=True)
    folder = args.rollouts / body
    request = read(folder / 'request.json')
    status(output, 'reading_inputs')
    hq = load_hq(args, body, request, rng)
    observations, behavior, xy, source_rows, spans, episodes, cal, audit, ref, hq_id = hq
    starts, goals, bank, labels, bank_id = load_bank(args, body, folder, request)
    grid_positions = sorted(set(row['anchor'] for row in bank) | set(row['target'] for row in bank))
    bank_lookup = {value: len(observations) + i for i, value in enumerate(grid_positions)}
    evaluation = np.empty((len(grid_positions), starts.shape[1]), dtype=np.float32)
    bank_pairs = np.empty((len(bank), 2), dtype=np.int64)
    for i, row in enumerate(bank):
        a, b = bank_lookup[row['anchor']], bank_lookup[row['target']]
        bank_pairs[i] = a, b
        evaluation[a - len(observations)] = starts[i]
        evaluation[b - len(observations)] = goals[i]
    del starts, goals
    with tempfile.TemporaryDirectory(prefix='funnel-tube-iqe-', dir=os.environ.get('SLURM_TMPDIR')) as scratch, \
            ThreadPoolExecutor(max_workers=args.workers) as executor:
        status(output, 'encoding_iqe', **hq_id)
        metric, features, encode, metric_id = load_metric(args, body, scratch, observations, source_rows, hq_id)
        features = np.concatenate((features, encode(evaluation)))
        observations = np.concatenate((observations, evaluation))
        restored_distance = metric.paired(features[bank_pairs[:, 0]], features[bank_pairs[:, 1]])[0]
        published_distance = np.array([row['iqe'] for row in read(folder / 'gcbc/queries.json')])
        delta = np.abs(restored_distance - published_distance)
        metric_id['legacy_5388_score_comparison'] = dict(max_abs=float(delta.max()),
                                                         mean_abs=float(delta.mean()),
                                                         rank_correlation=float(spearmanr(restored_distance,
                                                                                          published_distance).statistic))
        print(f"Restored-vs-5388 IQE: {metric_id['legacy_5388_score_comparison']}", flush=True)
        status(output, 'building_geometry_audit', cache_reused=metric_id['cache_rows_reused'])
        targets, audit_rows, geometry = geometry_and_arcs(args, body, metric, features[:len(source_rows)],
                                                          xy, spans, episodes, audit, rng)
        del xy
        print(f'Topology labeled: {geometry["counts"]}', flush=True)
        for scale, rows in audit_rows.items():
            write(output / f'topology_H{scale:g}.json', [
                dict(bucket=bucket, query=int(source_rows[q]), backbone_episode=episode,
                     projection=int(source_rows[p]), target=int(source_rows[g]), projected_iqe=cost)
                for bucket, q, episode, p, g, cost in rows])
        # Only use genuine within-span transition starts.
        ref_ids = np.concatenate([np.arange(a, b - 1) for a, b in spans[ref]])
        cal_ids = np.concatenate([np.arange(a, b - 1) for a, b in spans[cal] if b - a >= 40])
        if not len(ref_ids) or not len(cal_ids):
            raise ValueError('Empty reference or calibration split')
        if len(cal_ids) > args.calibration_queries:
            order = np.random.default_rng(SEED).permutation(cal_ids)
            cal_query_ids = np.unique(np.concatenate([order[t[order] >= 0][:args.calibration_queries]
                                                       for t in targets.values()]))
        else:
            cal_query_ids = cal_ids
        audit_queries = [q for rows in audit_rows.values() for _, q, *_ in rows]
        query_ids = np.unique(np.r_[bank_pairs[:, 0], cal_query_ids, audit_queries]).astype(np.int64)
        status(output, 'indexing_neighborhoods', reference=len(ref_ids), queries=len(query_ids))
        index = pivot_index(metric, features, ref_ids, executor)
        neighbors, candidate_counts = {}, {}
        for q, (ids, count) in zip(query_ids, executor.map(lambda i: index.query(features[i], epsilon), query_ids)):
            neighbors[int(q)], candidate_counts[int(q)] = ids, count
        del index
        # A brute-force witness checks that the pivot filter preserved all exact neighbors.
        for q in bank_pairs[::200, 0]:
            exact = []
            for chunk in batches(ref_ids, 4096):
                cost = np.maximum(*metric.query_costs(features[q], features[chunk]))
                exact.append(chunk[cost <= epsilon])
            np.testing.assert_array_equal(np.concatenate(exact), neighbors[int(q)])
        stats = {}
        for name, ids in (('5388_pairs', bank_pairs[:, 0]), ('audit_queries', np.unique(audit_queries)),
                          ('calibration_queries', cal_query_ids)):
            sizes = np.array([len(neighbors[int(i)]) for i in ids])
            candidates = np.array([candidate_counts[int(i)] for i in ids])
            stats[name] = dict(queries=len(ids), empty=int((sizes == 0).sum()),
                               minimum=int(sizes.min()) if len(sizes) else None,
                               maximum=int(sizes.max()) if len(sizes) else None,
                               mean=float(sizes.mean()) if len(sizes) else None,
                               quantiles=quantiles(sizes), pivot_candidates=quantiles(candidates))
        hq_id['reference_transitions'] = len(ref_ids)
        write(output / 'inputs.json', dict(hq=hq_id, bank=bank_id, iqe=metric_id, geometry=geometry,
                                          budget=request['config']['rollout_steps'], epsilon=epsilon,
                                          scales=scales, seed=SEED, neighborhood_stats=stats,
                                          options=vars(args)))
        ledgers = {}
        for method in METHODS:
            status(output, 'scoring', method=method, edges=sum(map(len, neighbors.values())))
            record = request['actors'][method]
            # The nine 5388 records currently share a teacher source. Verify on every restore.
            source = local_teacher_source(record)
            with nullcontext(load_policy(record)) as policy:
                if policy.source != source:
                    raise ValueError('Unexpected frozen policy source')
                ledgers[method] = run_policy(args, method, policy, metric, observations, features, behavior,
                                              targets, cal_ids, neighbors, bank_pairs, bank, labels[method],
                                              audit_rows, output, executor, epsilon, bank_id['policies'][method])
        write(output / 'cross_policy.json', cross_policy(ledgers, scales))
        checks = {p.name: sha(p) for p in sorted(output.iterdir()) if p.is_file()
                  and p.name not in ('status.json', 'completion.json') and p.suffix in ('.json', '.npz')}
        write(output / 'completion.json', checks)
    status(output, 'completed', body=body, seconds=time.monotonic() - start, scored_pairs=2400,
           topology_counts=geometry['counts'])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('datasets', 'rollouts', 'humanoid-rollouts', 'hq', 'graph', 'aqm-networks', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--body', choices=SCALES, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--calibration-episodes', type=int, default=160)
    parser.add_argument('--audit-episodes', type=int, default=1000)
    parser.add_argument('--calibration-queries', type=int, default=256)
    parser.add_argument('--bucket-count', type=int, default=500)
    args = parser.parse_args()
    if min(args.workers, args.calibration_episodes, args.audit_episodes,
           args.calibration_queries, args.bucket_count) < 1:
        parser.error('All sampling counts and the worker limit must be positive')
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    run(args, args.body, args.output / args.body)


if __name__ == '__main__':
    main()

