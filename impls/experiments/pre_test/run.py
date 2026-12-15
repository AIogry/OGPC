"""Run the CPU-only Giant-Stitch pileup diagnostic for one body."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import tempfile
import time

import numpy as np

from impls.data.episodes import STITCH_OBSERVATION_DIMS, load_stitch_observations
from impls.experiments.metric_test.scoring import restore
from impls.experiments.trajectory_audit.preprocess_audit import HIGH
from impls.experiments.trajectory_audit.preprocess_run import DEFAULT as P0_CONFIG, MAZE_SOURCE, encode_block
from impls.graphs.trajectory_audit.geometry import Grid
from impls.runtime.artifacts import read, sha, status, write

from .evaluation import CELL_TYPES, cell_labels, sample_profiles, select_queries, summarize
from .pileup import Kernels, LANDMARKS, LEVELS, choose_landmarks, intervals, profiles, score_chunk

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / 'configs/pre_test/giant_stitch_pileup_pre_test.json'


def configuration(path):
    cfg, schema = read(path), read(DEFAULT)
    if cfg.keys() != schema.keys() or cfg['bodies'].keys() != schema['bodies'].keys():
        raise ValueError('Unexpected pre-test configuration fields or bodies')
    if any(type(cfg[k]) is not int or cfg[k] < 1 for k in ('seed', 'queries', 'chunk_frames')):
        raise ValueError('Seed, query count and chunk size must be positive integers')
    for body, arm in cfg['bodies'].items():
        if arm.keys() != schema['bodies'][body].keys():
            raise ValueError(f'Unexpected configuration fields for {body}')
        eps = np.asarray(arm['eps'], dtype=float)
        if eps.shape != (LEVELS,) or min(eps) <= 0 or not np.isfinite(eps).all() or not (np.diff(eps) > 0).all():
            raise ValueError(f'{body} requires four increasing finite IQE thresholds')
        if any(type(arm[k]) is not int or arm[k] < 1 for k in ('min_frames', 'delta', 'window', 'gap')):
            raise ValueError(f'{body} requires positive frame counts')
        if arm['min_frames'] <= arm['delta'] + 2 * arm['window']:
            raise ValueError(f'{body} minimum query has no Jaccard interior')
    return cfg


def inputs(args):
    audit = args.audit / args.body
    source_receipt = read(audit / 'request.json')
    p0_input = read(audit / 'input.json')
    p0_checkpoint = read(audit / 'checkpoint.json')
    checkpoint_cfg = read(P0_CONFIG)['checkpoint']
    if read(audit / 'status.json')['status'] != 'complete':
        raise ValueError('P0 source did not complete')
    archive = args.datasets / f'{args.body}maze-giant-stitch-v0.npz'
    segments = audit / 'iqe_segments.npz'
    receipt = {}
    for line in (args.audit / 'results.sha256').read_text().splitlines():
        digest, rel = line.split(maxsplit=1)
        receipt[rel.lstrip('*').removeprefix('./')] = digest
    actual = dict(archive=sha(archive), segments=sha(segments), checkpoint=sha(args.checkpoint),
                  official_aqm=sha(args.aqm_networks), maze=sha(MAZE_SOURCE))
    expected = dict(archive=p0_input['sha256'], segments=receipt[f'{args.body}/iqe_segments.npz'],
                    checkpoint=p0_checkpoint['sha256'], official_aqm=checkpoint_cfg['aqm_network_sha256'],
                    maze=source_receipt['maze_source_sha256'])
    if actual != expected:
        raise ValueError(f'P0 input identity mismatch: {[k for k in actual if actual[k] != expected[k]]}')
    observations, starts, ends = load_stitch_observations(archive, args.body)
    with np.load(segments, allow_pickle=False) as source:
        np.testing.assert_array_equal(source['episode_starts'], starts)
        np.testing.assert_array_equal(source['episode_ends'], ends)
        records = source['records']
    records = records[records[:, 3] == HIGH, :3]
    ep, first, last = records.T
    if not ((first >= starts[ep]) & (last <= ends[ep]) & (last >= first)).all():
        raise ValueError('Invalid P0 high-quality segment bounds')
    offsets = np.r_[0, np.cumsum(last - first + 1, dtype=np.int32)]
    rows = np.repeat(first - offsets[:-1], np.diff(offsets)) + np.arange(offsets[-1], dtype=np.int32)
    unique, inverse = np.unique(rows, return_inverse=True)
    identity = dict(sha256=actual, paths=dict(archive=archive, segments=segments,
                    checkpoint=args.checkpoint, official_aqm=args.aqm_networks, maze=MAZE_SOURCE),
                    step_seconds=p0_input['model']['step_seconds'])
    return observations[unique], inverse, offsets, records, identity, checkpoint_cfg


def chunks(offsets, frame_budget):
    left = 0
    while left < len(offsets) - 1:
        right = max(left + 1, np.searchsorted(offsets, offsets[left] + frame_budget, side='right') - 1)
        yield left, right
        left = right


def run(args, config, output):
    start = time.monotonic()
    settings = config['bodies'][args.body]
    eps = np.asarray(settings['eps'], dtype=np.float64)
    status(output, 'reading_p0_inputs')
    observations, inverse, offsets, records, identity, checkpoint_cfg = inputs(args)
    if not (np.isclose(settings['delta'] * identity['step_seconds'], .4) and
            np.isclose(settings['window'] * identity['step_seconds'], .5)):
        raise ValueError('Delta and Jaccard window must match P0 physical time')
    grid = Grid.from_source(MAZE_SOURCE)
    xy = np.ascontiguousarray(observations[inverse, :2])
    labels, three_way = cell_labels(grid, xy)
    cells = grid.cells_of(xy).astype(np.int32, order='C')
    queries, eligible = select_queries(offsets, three_way, settings['min_frames'], config['queries'],
                                       config['seed'])
    write(output / 'queries.json', dict(ids=queries, eligible=eligible, records=records[queries],
                                       three_way_frames=[three_way[offsets[q]:offsets[q + 1]].sum() for q in queries]))
    np.savez_compressed(output / 'pool.npz', records=records, offsets=offsets, query_ids=queries)
    write(output / 'inputs.json', identity)
    prep_seconds = time.monotonic() - start
    status(output, 'encoding', unique_rows=len(observations), segment_frames=int(offsets[-1]))
    begin = time.monotonic()
    encode, encoder = restore(args.checkpoint, args.aqm_networks, checkpoint_cfg, observations)
    features, alpha = encode_block(observations, encode, checkpoint_cfg['batch_size'])
    encoding_seconds = time.monotonic() - begin
    # Conservative double-precision roundoff allowance for subtracting two landmark costs.
    margin = 128 * features.shape[-1] * np.finfo(np.float64).eps * max(1., np.max(np.abs(features)))
    status(output, 'projecting', encoding_seconds=encoding_seconds, roundoff_margin=margin)
    begin = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='ogpc-pileup-') as scratch, ThreadPoolExecutor(args.workers) as workers:
        kernel = Kernels(scratch)
        landmarks = choose_landmarks(features, config['seed'], alpha)
        projection = np.empty((len(features), 2 * LANDMARKS), dtype=np.float64)
        batches = list(chunks(np.arange(len(features) + 1), 8192))
        list(workers.map(lambda ab: kernel.project(features[slice(*ab)], landmarks, alpha,
                                                   projection[slice(*ab)]), batches))
        key = int(projection[::53].std(axis=0).argmax())
        groups = []
        for a, b in chunks(offsets, config['chunk_frames']):
            lo, hi = offsets[a], offsets[b]
            ix = inverse[lo:hi]
            groups.append((a, b, lo, hi, score_chunk(features[ix], projection[ix], offsets[a:b + 1] - lo, key)))
        query_data = {q: (features[inverse[offsets[q]:offsets[q + 1]]],
                          projection[inverse[offsets[q]:offsets[q + 1]]]) for q in queries}
        del features, projection
        projection_seconds = time.monotonic() - begin
        status(output, 'scoring', queries=len(queries), target_chunks=len(groups),
               projection_seconds=projection_seconds)

        def score_query(q):
            lo, hi = offsets[q:q + 2]
            features_q, projection_q = query_data[q]
            member = np.empty((hi - lo - settings['delta'], len(records)), dtype=np.uint8)
            chord_counts = np.zeros((LEVELS, 4), dtype=np.int64)
            full_costs = 0
            timings = np.zeros(3)
            for a, b, left, right, chunk in groups:
                t0 = time.monotonic()
                bins, hits, evaluated = kernel.score(features_q, projection_q, chunk,
                                                     q - a if a <= q < b else -1, alpha, eps, margin)
                t1 = time.monotonic()
                member[:, a:b] = kernel.cotravel(bins, hits, chunk['offsets'], settings['delta'])
                t2 = time.monotonic()
                chord_counts += kernel.chord_counts(bins, xy[lo:hi], xy[left:right], cells[left:right], grid)
                timings += [t1 - t0, t2 - t1, time.monotonic() - t2]
                full_costs += evaluated
            support, jaccard, empty = profiles(member, settings['window'])
            np.savez_compressed(output / 'profiles' / f'{q}.npz', membership_bin=member,
                                support=support, jaccard=jaccard, empty_union=empty,
                                cell_type=labels[lo:hi], cell=cells[lo:hi], chord_bin_counts=chord_counts)
            return dict(id=q, record=records[q], labels=labels[lo:hi], cells=cells[lo:hi],
                        support=support, jaccard=jaccard, empty=empty, chords=chord_counts,
                        intervals=list(intervals(member, settings['gap'])), full_costs=full_costs,
                        timings=timings)

        (output / 'profiles').mkdir()
        begin = time.monotonic()
        results = []
        for item in workers.map(score_query, queries):
            results.append(item)
            if len(results) % 5 == 0 or len(results) == len(queries):
                status(output, 'scoring', completed_queries=len(results), scoring_seconds=time.monotonic() - begin)
        scoring_seconds = time.monotonic() - begin
    summary = summarize(eps, results)
    cleanest, examples = sample_profiles(summary, results)
    np.savez_compressed(output / 'intervals.npz', **{
        f'q{r["id"]}_e{i}': value for r in results for i, value in enumerate(r['intervals'])})
    write(output / 'summary.json', dict(
        body=args.body, configuration=config, inputs=identity, encoder=encoder, cell_codes=CELL_TYPES,
        pool_segments=len(records), pool_segment_frames=offsets[-1], unique_encoded_frames=len(observations),
        eligible_queries=eligible, query_count=len(queries), query_frames=sum(len(r['labels']) for r in results),
        query_pair_universe=sum(int((offsets[-1] - len(r['labels'])) * len(r['labels'])) for r in results),
        full_pair_costs=sum(r['full_costs'] for r in results),
        summed_worker_seconds=dict(zip(('scoring', 'cotravel', 'chords'), np.sum([r['timings'] for r in results], axis=0))),
        timing=dict(input_seconds=prep_seconds, encoding_seconds=encoding_seconds, projection_seconds=projection_seconds,
                    scoring_seconds=scoring_seconds, total_seconds=time.monotonic() - start),
        cleanest_eps=cleanest, sweep=summary, sample_profiles=examples))
    status(output, 'complete', elapsed_seconds=time.monotonic() - start)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT)
    parser.add_argument('--body', choices=STITCH_OBSERVATION_DIMS, required=True)
    for name in ('datasets', 'audit', 'checkpoint', 'aqm-networks', 'root'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--workers', type=int, required=True)
    args = parser.parse_args(argv)
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None
    if not 0 < args.workers <= (len(affinity) if affinity is not None else os.cpu_count()):
        parser.error('Workers must fit the CPU affinity')
    config = configuration(args.config)
    os.environ['JAX_PLATFORMS'] = 'cpu'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    output = args.root.resolve() / args.body
    output.mkdir(parents=True, exist_ok=False)
    write(output / 'request.json', dict(configuration=config, config_sha256=sha(args.config), argv=argv,
          source_root=ROOT, workers=args.workers, cpu_affinity=affinity,
          env={k: os.environ.get(k) for k in ('SLURM_JOB_ID', 'SLURM_STEP_ID', 'JAX_PLATFORMS', 'CUDA_VISIBLE_DEVICES')}))
    try:
        run(args, config, output)
    except Exception as exc:
        status(output, 'failed', error=str(exc))
        raise
