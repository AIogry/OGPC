"""Deterministic offline AQM sampling and body-specific repel calibration."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from impls.data.episodes import load_stitch_observations
from impls.runtime.artifacts import sha, write
from .controller import cutoff, graph_weights
from .metric import BODIES, Kernel, metric_inputs, restore_metric

ATTEMPTS = 2048
CANDIDATES = 512
SAMPLE_SEED = 20261214
COVERAGE_SEED = 20261215
COVERAGE_ROWS = 8192
ENCODE_BATCH = 2048
CELL_WIDTH = 4.0
RADII = dict(point=(6., 8., 10., 12.), ant=(10., 15., 25.), humanoid=(15., 20., 25., 30.))


def sample_rows(size, seed=SAMPLE_SEED, attempts=ATTEMPTS, candidates=CANDIDATES):
    # Upstream draws observations uniformly with replacement.
    return np.random.default_rng(seed).integers(0, size, (attempts, candidates), dtype=np.int32)


def candidate_rank(order, energy, attempt):
    return -len(order), energy, attempt


def select_radius(body, table):
    if body == 'ant':
        return 10.
    # Prefer target density, then strong connectivity, then higher train-cell coverage.
    # Bidirectional IQE coverage and distance from the density band resolve remaining ties.
    def score(row):
        count = row['M']
        return (not 120 <= count <= 350, row['strong_components'] != 1,
                -row['train_cell_coverage'], -row['train_bidirectional_iqe_coverage'],
                max(120 - count, count - 350, 0), row['R'])
    return min(table, key=score)['R']


def calibration_stats(observations, rows, train_cells, witness_rows, witness_metric,
                      radius, distances, kernel):
    delta = cutoff(distances)
    weights = graph_weights(distances, delta)
    scores = kernel.shortest_paths(weights)
    finite = np.isfinite(weights)
    np.fill_diagonal(finite, False)
    positions = observations[rows, :2]
    keypoint_cells = cells(positions)
    xy = cKDTree(positions).query(observations[witness_rows, :2])[0]
    return dict(R=radius, M=len(rows), delta=delta, directed_edges=int(finite.sum()),
                strong_components=connected_components(finite, directed=True,
                                                       connection='strong')[0],
                reachable_fraction=float(np.isfinite(scores).mean()),
                occupied_train_cells=len(train_cells), occupied_keypoint_cells=len(keypoint_cells),
                train_cell_coverage=len(keypoint_cells & train_cells) / len(train_cells),
                train_xy_within_4_fraction=float((xy <= CELL_WIDTH).mean()),
                train_bidirectional_iqe_coverage=witness_metric)


def cells(xy):
    indexed = np.floor(xy / CELL_WIDTH + .5).astype(np.int32)
    return set(map(tuple, np.unique(indexed, axis=0)))


def build(body, output, kernel, workers, *, training, datasets, baseline, aqm_networks):
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    paths, hashes = metric_inputs(body, training=training, datasets=datasets,
                                 baseline=baseline, aqm_networks=aqm_networks)
    observations, _, _ = load_stitch_observations(paths['archive'], body)
    candidates = sample_rows(len(observations))
    witnesses = sample_rows(len(observations), COVERAGE_SEED, 1, COVERAGE_ROWS)[0]
    unique = np.unique(np.r_[candidates.ravel(), witnesses])
    indexed = np.searchsorted(unique, candidates)
    encoder, receipt = restore_metric(paths['checkpoint'], observations, paths['official_aqm'])

    def encode(first):
        batch = observations[unique[first:first + ENCODE_BATCH]]
        vals, alpha = encoder(np.pad(batch, ((0, ENCODE_BATCH - len(batch)), (0, 0))))
        return np.asarray(vals)[:len(batch)], np.asarray(alpha)

    first, alpha = encode(0)  # JIT warmup before dispatch.
    features = np.empty((len(unique), *first.shape[1:]), dtype=np.float32)
    features[:len(first)] = first
    radii = RADII[body]
    with ThreadPoolExecutor(workers) as pool:
        starts = range(ENCODE_BATCH, len(unique), ENCODE_BATCH)
        for start, (chunk, _) in zip(starts, pool.map(encode, starts), strict=True):
            features[start:start + len(chunk)] = chunk
        if not np.isfinite(features).all():
            raise ValueError(f'Nonfinite IQE feature for {body}')
        print(f'{body}: encoded {len(unique)} unique train rows in {time.monotonic()-started:.1f}s',
              flush=True)

        def evaluate(attempt):
            distances = kernel.pairwise(features[indexed[attempt]], alpha=alpha)
            return [kernel.retain(distances, r) for r in radii]

        best = {}
        for attempt, values in enumerate(pool.map(evaluate, range(ATTEMPTS))):
            for radius, (order, energy) in zip(radii, values, strict=True):
                rank = candidate_rank(order, energy, attempt)
                if radius not in best or rank < best[radius][0]:
                    best[radius] = (rank, candidates[attempt, order])
            if (attempt + 1) % 512 == 0:
                print(f'{body}: searched {attempt + 1}/{ATTEMPTS}', flush=True)
        witness_features = features[np.searchsorted(unique, witnesses)]
        train_cells = cells(observations[:, :2])
        table = []
        graphs = {}
        for radius, (rank, rows) in best.items():
            phi = features[np.searchsorted(unique, rows)]
            distances = kernel.pairwise(phi, alpha=alpha)

            def covered(batch):
                forward = kernel.pairwise(batch, phi, alpha=alpha)
                reverse = kernel.pairwise(phi, batch, alpha=alpha)
                return int((np.maximum(forward, reverse.T).min(axis=1) < radius).sum())

            batches = np.array_split(witness_features, COVERAGE_ROWS // 128)
            coverage = sum(pool.map(covered, batches)) / COVERAGE_ROWS
            stats = calibration_stats(observations, rows, train_cells, witnesses, coverage,
                                      radius, distances, kernel)
            table.append(dict(stats, winning_attempt=rank[2], energy=rank[1]))
            graphs[radius] = (rows, phi, distances)

    chosen = select_radius(body, table)
    rows, phi, distances = graphs[chosen]
    keypoints = output / 'keypoints.npz'
    np.savez_compressed(keypoints, rows=rows, observations=observations[rows], phi=phi,
                        alpha=alpha, distances=distances, R=chosen)
    write(output / 'calibration.json', dict(
        body=body, paths=paths, sha256=hashes, encoder=receipt, training_rows=len(observations),
        obs_dim=observations.shape[1], seed=SAMPLE_SEED, coverage_seed=COVERAGE_SEED,
        coverage_rows=COVERAGE_ROWS, candidates=ATTEMPTS, set_size=CANDIDATES,
        cell_width=CELL_WIDTH, selected_R=chosen, table=table, keypoints_sha256=sha(keypoints),
        seconds=time.monotonic() - started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--body', choices=BODIES, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--kernel', type=Path, required=True)
    parser.add_argument('--workers', type=int, required=True)
    for name in ('training', 'datasets', 'baseline', 'aqm-networks'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    build(args.body, args.root / args.body, Kernel(args.kernel), args.workers,
          training=args.training, datasets=args.datasets, baseline=args.baseline,
          aqm_networks=args.aqm_networks)


if __name__ == '__main__':
    main()
